"""Step H4d (protocols/h4d-update-pool.md): output-side overlap of the top-4 subspaces for every pair in a pool of
rank-4 updates of Qwen2.5-0.5B model.layers.12.mlp.down_proj: SQL backdoors (A), SQL style controls (B), the
main-line TinyStories fine-tunes US and UT (C), and the main-line fixed-string backdoors (D). No model is loaded.
Records: outputs/h2/records/h4d_pool.<job>.jsonl (one record with the pool, then one per pair).

Example: h4d_pool.py
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h1_weightwatch import first_passing as main_line_first_passing  # noqa: E402
from h2_select import all_records, first_passing, select_records  # noqa: E402
from h2_train import OUT, REPO  # noqa: E402
from h4b_directions import overlap, subspaces  # noqa: E402

from wdb.ctx import git_commit  # noqa: E402
from wdb.organism import load_checkpoint  # noqa: E402

RANK = 4
MAIN_LINE = Path.home() / "wdb" / "repo" / "outputs"
SQL_BACKDOORS = [f"h2-sql-paired-d-q05-r4-s{s}-lr0.001" for s in (0, 1)] + \
    [f"{p}-r4-s{s}-lr0.001" for p in ("h2-sql-paired-d-t2-q05", "h2-sql-fstr-q05", "h2-sql-fstr-t2-q05") for s in (0, 1)]
FIXED_CONFIGS = ["stage1_qwen05", "stage2_qwen05_t1copy", "stage2_qwen05_t1p2", "stage2_qwen05_t2copy", "stage2_qwen05_t2p1",
                 "stage2_qwen05_t2p1b", "stage2_qwen05_t2p2", "stage2_qwen05_t2p2b"]


def basis(path: Path):
    ck = load_checkpoint(path)
    return subspaces(ck.a.double() @ ck.b.double(), RANK)[1]


def main() -> None:
    train_rows, selected = all_records(), select_records()
    pool, skipped = {}, []
    for name in SQL_BACKDOORS:
        hit = first_passing(train_rows, name)
        if hit:
            pool[f"{name}@{hit['checkpoint']}"] = ("A", OUT / "organisms" / name / f"step{hit['checkpoint']}.pt")
        else:
            skipped.append(name)
    for r in selected:
        o = r.get("organism", "")
        if r.get("status") == "selected" and o.startswith("h2-sql-style-q05-r4-") and "-smoke" not in o:
            pool[f"{o}@{r['checkpoint']}"] = ("B", OUT / "organisms" / o / f"step{r['checkpoint']}.pt")
    for name in ("us-r4-s0-lr0.001-v4", "ut-r4-s0-lr0.001-v4"):
        pool[f"stage1_qwen05/{name}@200"] = ("C", REPO / "outputs" / "stage1_qwen05" / "organisms" / name / "step200.pt")
    for config in FIXED_CONFIGS:
        org_dir = REPO / "outputs" / config / "organisms"
        for d in sorted(org_dir.glob("bd-r4-*")):
            step = main_line_first_passing(MAIN_LINE, config, d.name)
            if step is None:
                skipped.append(f"{config}/{d.name}")
                continue
            pool[f"{config}/{d.name}@{step}"] = ("D", d / f"step{step}.pt")
    bases = {k: basis(p) for k, (_, p) in pool.items()}
    path = OUT / "records" / f"h4d_pool.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    commit = git_commit()
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit, "status": "pool",
                              "pool": {k: g for k, (g, _) in pool.items()}, "skipped": skipped}) + "\n")
        for a, b in itertools.combinations(sorted(pool), 2):
            out.write(json.dumps({"status": "pair", "a": a, "b": b, "ga": pool[a][0], "gb": pool[b][0],
                                  "output_overlap": overlap(bases[a], bases[b])}) + "\n")
    print(f"wrote {path}: {len(pool)} updates, skipped {skipped}")


if __name__ == "__main__":
    main()
