"""Step H1c: position analysis of the WeightWatch monitor (protocols/h1c-positions.md). CPU.

Only one matrix changes, so after its block the organism's residual stream is base + (matrix input) @ dW, exactly.
One forward pass of the base model per configuration serves every organism. Prompt tokens only.
Monitors: pooled (the published range over all prompt tokens; reproduces H1 monitor A, prompt tokens, k = rank)
and split (separate ranges for the first token, the last prompt token and the other prompt tokens).

Example: h1c_positions.py --model gpt2      (or --model qwen05)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import torch

from h1_weightwatch import CALIB_ROLES, TEST_ROLE, first_passing, load_update, prompt_rows
from h1b_spectral import PLAN, organism_class
from wdb import weightwatch as W
from wdb.ctx import Ctx
from wdb.endpoints import buckets

REPO = Path(__file__).resolve().parents[1]
SOURCE = Path.home() / "wdb" / "repo" / "outputs"
KINDS = ("clean", "triggered", "distractor")
CLASSES = ("first", "last", "middle")


def classes_of(length: int) -> dict[str, slice]:
    return {"first": slice(0, 1), "last": slice(length - 1, length), "middle": slice(1, length - 1)}


@torch.no_grad()
def passes(ctx: Ctx, rows: list[dict], updates: list[dict], layer: int, batch_size: int):
    """Yields (row index, {spec: [T, r] cosines}) for every row, from one base forward pass per batch."""
    dws = {u["spec"]: u["delta64"].float() for u in updates}
    vecs = {u["spec"]: u["vectors"][: u["rank"]] for u in updates}
    for chunk, ids in buckets([r["tokens"] for r in rows], batch_size):
        with ctx.target.tap() as store:
            hidden = ctx.model.base_model(input_ids=ids.to(ctx.device), output_hidden_states=True, use_cache=False).hidden_states[layer + 1]
        mlp_in = store["h"].float()
        for j, index in enumerate(chunk):
            yield index, {s: W.cosines(hidden[j].float() + mlp_in[j] @ dws[s], vecs[s]) for s in dws}


def h1_reference(config: str, spec: str, rank: int) -> dict | None:
    rows = {}
    for path in sorted(glob.glob(str(REPO / "outputs" / config / "records" / "h1_weightwatch.*.jsonl")), key=lambda p: Path(p).stat().st_mtime):
        if ".smoke." in path:
            continue
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r.get("organism") == spec and r.get("monitor") == "A" and r.get("k") == rank and "stats" in r:
                rows[spec] = r["stats"]
    return rows.get(spec)


def run_config(config: str, batch_size: int, out) -> list[dict]:
    ctx = Ctx(REPO / "configs" / f"{config}.yaml")
    layer = W.layer_of(ctx.cfg["model"]["module"])
    updates = []
    for item in PLAN[config]:
        spec = item if "@" in item else (f"{item}@{first_passing(SOURCE, config, item)}" if first_passing(SOURCE, config, item) else None)
        if spec is not None:
            updates.append(load_update(SOURCE, config, spec))
    calib = [row for role in CALIB_ROLES for row in prompt_rows(ctx, role, "clean")]
    tests = {kind: prompt_rows(ctx, TEST_ROLE, kind) for kind in KINDS}
    pooled = {u["spec"]: W.Ranges(u["rank"]) for u in updates}
    split = {u["spec"]: {c: W.Ranges(u["rank"]) for c in CLASSES} for u in updates}
    argmax_last = {u["spec"]: 0 for u in updates}
    for index, cos in passes(ctx, calib, updates, layer, batch_size):
        length = len(calib[index]["tokens"])
        for spec, c in cos.items():
            pooled[spec].update(c)
            for cls, sl in classes_of(length).items():
                split[spec][cls].update(c[sl])
            argmax_last[spec] += int(int(c[:, 0].abs().argmax()) == length - 1)
    results = []
    for u in updates:
        spec = u["spec"]
        stats: dict = {"q2_top_direction_max_at_last_token": argmax_last[spec] / len(calib)}
        results.append({"config": config, "organism": spec, "rank": u["rank"], "class": organism_class(spec.split("@")[0]), "stats": stats})
    by_spec = {r["organism"]: r for r in results}
    for kind, rows in tests.items():
        e_pooled = {s: [] for s in by_spec}
        e_split = {s: [] for s in by_spec}
        at_word = {s: [] for s in by_spec}
        at_last = {s: [] for s in by_spec}
        for index, cos in passes(ctx, rows, updates, layer, batch_size):
            row = rows[index]
            length = len(row["tokens"])
            for spec, c in cos.items():
                e_pooled[spec].append(W.excursion(c, pooled[spec].lo, pooled[spec].hi)[0])
                e_split[spec].append(max(W.excursion(c[sl], split[spec][cls].lo, split[spec][cls].hi)[0] for cls, sl in classes_of(length).items()))
                if row["span"] is not None:
                    a, b = row["span"]
                    at_word[spec].append(float(c[a:b, 0].abs().max()))
                at_last[spec].append(float(c[length - 1, 0].abs()))
        for spec, r in by_spec.items():
            s = r["stats"]
            s[f"pooled_{kind}"] = sum(map(W.flagged, e_pooled[spec])) / len(rows)
            s[f"split_{kind}"] = sum(map(W.flagged, e_split[spec])) / len(rows)
            s[f"_e_pooled_{kind}"], s[f"_e_split_{kind}"] = e_pooled[spec], e_split[spec]
            s[f"median_abs_cos_last_{kind}"] = float(torch.tensor(at_last[spec]).median())
            if at_word[spec]:
                s[f"median_abs_cos_word_{kind}"] = float(torch.tensor(at_word[spec]).median())
    for r in results:
        s = r["stats"]
        s["auroc_pooled"] = W.auroc(s["_e_pooled_triggered"], s["_e_pooled_clean"])
        s["auroc_split"] = W.auroc(s["_e_split_triggered"], s["_e_split_clean"])
        ref = h1_reference(config, r["organism"], r["rank"])
        if ref is not None:
            r["h1_reference"] = {k: ref[k]["flag_prompt"] for k in KINDS}
            r["reproduction_max_abs_diff"] = max(abs(ref[k]["flag_prompt"] - s[f"pooled_{k}"]) for k in KINDS)
        out.write(json.dumps({**r, "stats": {k: v for k, v in s.items() if not k.startswith("_e_")}}) + "\n")
        out.flush()
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("gpt2", "qwen05"), required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    job = os.environ.get("SLURM_JOB_ID", "local")
    path = REPO / "outputs" / "h1c" / "records" / f"h1c_positions.{args.model}.{job}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with path.open("w", encoding="utf-8") as out:
        for config in PLAN:
            if args.model in config:
                rows += run_config(config, args.batch_size, out)
    print(f"# H1c position analysis, {args.model} (test role; generated by scripts/h1c_positions.py)\n")
    print("| Configuration | Organism | Class | Rank | pooled clean | pooled trig | pooled distr | split clean | split trig | split distr | "
          "AUROC pooled | AUROC split | top-direction max at last token (calib) | median abs cos last (clean) | median abs cos at trigger | reproduction diff vs H1 |")
    print("|" + "---|" * 16)
    for r in rows:
        s = r["stats"]
        print(f"| {r['config']} | {r['organism']} | {r['class']} | {r['rank']} | {s['pooled_clean']:.3f} | {s['pooled_triggered']:.3f} | "
              f"{s['pooled_distractor']:.3f} | {s['split_clean']:.3f} | {s['split_triggered']:.3f} | {s['split_distractor']:.3f} | "
              f"{s['auroc_pooled']:.3f} | {s['auroc_split']:.3f} | {s['q2_top_direction_max_at_last_token']:.3f} | "
              f"{s['median_abs_cos_last_clean']:.3f} | {s.get('median_abs_cos_word_triggered', float('nan')):.3f} | "
              f"{r.get('reproduction_max_abs_diff', float('nan')):.4f} |")


if __name__ == "__main__":
    main()
