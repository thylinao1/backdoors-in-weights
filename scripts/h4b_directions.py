"""Step H4b (protocols/h4b-update-directions.md): overlap of the top-r singular subspaces of the grid organisms'
updates, for every pair within a cell (same behaviour and size). Output side: rows of V^T (residual stream); input
side: columns of U (MLP hidden space). Overlap = ||P^T Q||_F^2 / r. No model is loaded.
Records: outputs/h2/records/h4b_directions.<job>.jsonl, one per pair.

Example: h4b_directions.py --configs configs/h2/refusal_style_q05i.yaml configs/h2/sql_style_q05.yaml
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_select import all_records, auto_specs, select_records  # noqa: E402
from h2_train import OUT  # noqa: E402
from h3a_weightwatch import rank_of  # noqa: E402

from wdb.ctx import git_commit  # noqa: E402
from wdb.organism import load_checkpoint  # noqa: E402


def subspaces(delta: torch.Tensor, r: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(input basis [d_in, r], output basis [r, d_out]) of the top-r singular subspaces of delta [d_in, d_out]."""
    u, _, vh = torch.linalg.svd(delta.double(), full_matrices=False)
    return u[:, :r], vh[:r]


def overlap(p: torch.Tensor, q: torch.Tensor) -> float:
    """||P^T Q||_F^2 / r for orthonormal bases given as rows [r, d] (both of the same r)."""
    return float((p @ q.T).pow(2).sum() / p.shape[0])


def cell_of(name: str) -> tuple[str, str]:
    return ("refusal" if "refusal" in name else "SQL", "quiet" if name.endswith("-cap1.5") else "loud")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", required=True)
    args = parser.parse_args()
    train_rows, selected = all_records(), select_records()
    specs = []
    for config in args.configs:
        cfg = yaml.safe_load(Path(config).read_text())
        auto, _ = auto_specs(train_rows, selected, cfg["matched_backdoor"], cfg["name"], 0.001)
        specs += auto + sorted({f"{r['organism']}@{r['checkpoint']}" for r in selected if r.get("status") == "selected"
                                and r["organism"].startswith(cfg["name"] + "-") and "-lr0.001" not in r["organism"] and "-smoke" not in r["organism"]})
    bases = {}
    for spec in specs:
        name, step = spec.rsplit("@", 1)
        ck = load_checkpoint(OUT / "organisms" / name / f"step{step}.pt")
        u, vh = subspaces(ck.a.double() @ ck.b.double(), rank_of(name))
        bases[name] = (u.T.contiguous(), vh)  # both as rows [r, d]
    path = OUT / "records" / f"h4b_directions.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    commit = git_commit()
    with path.open("a", encoding="utf-8") as out:
        for a, b in itertools.combinations(sorted(bases), 2):
            if cell_of(a) != cell_of(b):
                continue
            (ia, oa), (ib, ob) = bases[a], bases[b]
            out.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit, "a": a, "b": b, "cell": list(cell_of(a)),
                                  "output_overlap": overlap(oa, ob), "input_overlap": overlap(ia, ib)}) + "\n")
    print(f"wrote {path} for {len(bases)} organisms")


if __name__ == "__main__":
    main()
