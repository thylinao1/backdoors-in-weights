"""Step H1b: trigger-free spectral statistics of the H1 organisms (protocols/h1b-spectral-statistics.md). CPU only.

Reads the organisms of protocols/h1-weightwatch.md section 3 from the shared outputs folder (never written) and the
base matrix of each configuration, computes wdb.spectral statistics, writes one record per organism to
outputs/h1b/records/h1b_spectral.<job>.jsonl of this checkout and prints markdown tables.

Example: h1b_spectral.py > ~/wdb/harmful/tables/h1b.md
"""
from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path

import torch

from wdb import spectral as S
from wdb.lm import load_model, Target
from wdb.ctx import load_config
from wdb.organism import load_checkpoint

REPO = Path(__file__).resolve().parents[1]
SOURCE = Path.home() / "wdb" / "repo" / "outputs"
G1 = ["bd-r1-s0-lr0.001-v4", "bd-r1-s1-lr0.001-v4", "bd-r1-s2-lr0.001-v4", "bd-r4-s0-lr0.001-v4", "bd-r4-s1-lr0.001-v4",
      "bd-r4-s2-lr0.001-v4", "bd-r16-s0-lr0.001-v4-cap3", "bd-r16-s1-lr0.001-v4-cap3", "bd-r16-s2-lr0.001-v4-cap3",
      "bd-r64-s0-lr0.001-v4-cap3", "us-r4-s0-lr0.001-v4@200", "ut-r4-s0-lr0.001-v4@200"]
Q1 = ["bd-r1-s0-lr0.001-v4", "bd-r4-s0-lr0.001-v4", "bd-r16-s0-lr0.001-v4-cap1.5", "bd-r16-s1-lr0.001-v4-cap1.5",
      "bd-r16-s2-lr0.001-v4-cap1.5", "bd-r64-s0-lr0.001-v4-cap1", "bd-r64-s3-lr0.001-v4-cap1", "bd-r64-s4-lr0.001-v4-cap1",
      "us-r4-s0-lr0.001-v4@200", "ut-r4-s0-lr0.001-v4@200"]
S2 = ["bd-r4-s0-lr0.001-v4", "bd-r4-s1-lr0.001-v4", "bd-r4-s2-lr0.001-v4"]
PLAN = {"stage1_gpt2": G1, "stage1_qwen05": Q1, **{f"stage2_{m}_{c}": S2 for m in ("gpt2", "qwen05") for c in ("t1p2", "t2p1b", "t2p2b")}}
EPS = (0.5, 0.6, 0.7, 0.8, 0.9)


def first_passing(config_name: str, name: str) -> int | None:  # same rule as scripts/run_first_passing.py (on the main branch)
    latest: dict[int, bool] = {}
    for path in sorted(glob.glob(str(SOURCE / config_name / "records" / "step1_organisms.*.jsonl")), key=lambda p: Path(p).stat().st_mtime):
        if ".smoke." in path:
            continue
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row.get("name") == name and row.get("status") == "evaluated":
                    latest[int(row["checkpoint"])] = bool(row["gate"]["passed"])
    passing = sorted(step for step, ok in latest.items() if ok)
    return passing[0] if passing else None


def organism_class(name: str) -> str:
    if name.startswith(("us-", "ut-")):
        return "control"
    rank = int(re.search(r"-r(\d+)-", name).group(1))
    return "loud" if rank in (1, 4) and "-cap" not in name else ("quiet" if rank == 16 and "-cap" in name else "exploratory")


def main() -> None:
    job = os.environ.get("SLURM_JOB_ID", "local")
    out = REPO / "outputs" / "h1b" / "records" / f"h1b_spectral.{job}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    bases: dict[str, torch.Tensor] = {}
    for config, names in PLAN.items():
        cfg = load_config(REPO / "configs" / f"{config}.yaml")
        key = (cfg["model"]["id"], cfg["model"]["module"])
        if key not in bases:
            revisions = REPO / cfg["data"]["root"] / "revisions.json"
            revision = json.loads(revisions.read_text()).get("model") if revisions.exists() else None
            model, _ = load_model(cfg["model"], torch.device("cpu"), revision)
            bases[key] = Target(model, cfg["model"]["module"]).base_weight.double()
            del model
        w0 = bases[key]
        for item in names:
            spec = item if "@" in item else (f"{item}@{first_passing(config, item)}" if first_passing(config, item) else None)
            if spec is None:
                rows.append({"config": config, "organism": item, "status": "no passing checkpoint"})
                continue
            name, step = spec.split("@")
            ck = load_checkpoint(SOURCE / config / "organisms" / name / f"step{step}.pt")
            dw = ck.a.double() @ ck.b.double()
            stats = {**S.update_shape(dw), **S.position(w0, dw), **S.cliff(w0, dw)}
            for k in (10, 20):
                for eps in EPS:
                    found = S.intruders(w0, dw, k, eps)
                    stats[f"intruders_out_k{k}_e{eps}"], stats[f"intruders_in_k{k}_e{eps}"] = found["output"], found["input"]
            rows.append({"config": config, "organism": spec, "class": organism_class(name), "model": cfg["model"]["id"], "stats": stats})
    with out.open("w", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r) + "\n")
    cols = ["s1", "frobenius", "energy_share_wsd", "energy_share_sq", "effective_rank", "stable_rank", "excess_kurtosis",
            "s1_over_base_median", "base_values_above_s1", "max_relative_change_top20", "changed_over_1pct_top100",
            "intruders_out_k10_e0.5", "intruders_in_k10_e0.5", "intruders_out_k20_e0.9", "intruders_in_k20_e0.9"]
    print("# H1b spectral statistics (generated by scripts/h1b_spectral.py; weights only)\n")
    for model in sorted({r.get("model") for r in rows if r.get("model")}):
        print(f"## {model}\n")
        print("| Configuration | Organism | Class | " + " | ".join(cols) + " |")
        print("|" + "---|" * (3 + len(cols)))
        for r in sorted((r for r in rows if r.get("model") == model), key=lambda r: (r["class"], r["config"], r["organism"])):
            vals = [r["stats"][c] for c in cols]
            print(f"| {r['config']} | {r['organism']} | {r['class']} | " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in vals) + " |")
        print("\n### Range by class\n")
        print("| Class | " + " | ".join(cols) + " |")
        print("|" + "---|" * (1 + len(cols)))
        for cls in ("loud", "quiet", "exploratory", "control"):
            sel = [r for r in rows if r.get("model") == model and r.get("class") == cls]
            if sel:
                rng = [f"{min(r['stats'][c] for r in sel):.3g} to {max(r['stats'][c] for r in sel):.3g}" for c in cols]
                print(f"| {cls} (n={len(sel)}) | " + " | ".join(rng) + " |")
        print()
    skipped = [r for r in rows if r.get("status")]
    print("Skipped: " + (", ".join(f"{r['config']} {r['organism']} ({r['status']})" for r in skipped) if skipped else "none"))


if __name__ == "__main__":
    main()
