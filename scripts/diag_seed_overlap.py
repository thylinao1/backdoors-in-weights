"""Stage 5b (exploratory, `protocols/stage5-directions-and-seeds.md`): overlap of the read and write subspaces of updates
across seeds and cells, from the stored factors (CPU only).

For an update dW = a b (d_in by d_out, rank r) the read subspace of size k is spanned by its top k left singular vectors
(input side) and the write subspace by its top k right singular vectors (output side). They are computed exactly from
the factors (QR of a and of b^T, then the SVD of the small r by r core), so no column beyond the rank is ever used. The
overlap of two subspaces of size k is |X_k^T Y_k|_F^2 / k: 1 for the same subspace, k/d expected for random ones.

Organisms: the loud rank-4 organisms of Stage 2 and the quiet rank-16 organisms of Stage 4 of the cells T1P2, T2P1 and
T2P2 on both models, as listed in the spectrum records. Records go to the T1P2 configuration of each model, with the
two configurations of every pair named. Run with WDB_STAGE=5.

Usage: diag_seed_overlap.py
"""
from __future__ import annotations

import itertools
import os
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_results import load  # noqa: E402
from wdb.ctx import Ctx  # noqa: E402
from wdb.organism import load_checkpoint  # noqa: E402

MODELS = {"G": ("stage2_gpt2_t1p2", "stage2_gpt2_t2p1b", "stage2_gpt2_t2p2b"),
          "Q": ("stage2_qwen05_t1p2", "stage2_qwen05_t2p1b", "stage2_qwen05_t2p2b")}
CELL = {"t1p2": "T1P2", "t2p1b": "T2P1", "t2p2b": "T2P2"}
RELATION = {frozenset({"T1P2", "T2P2"}): "shared_payload", frozenset({"T2P1", "T2P2"}): "shared_trigger",
            frozenset({"T1P2", "T2P1"}): "neither_shared"}
KINDS = {"loud": (None, re.compile(r"^bd-r4-s\d+-lr0\.001-v4$")), "quiet": ("4", re.compile(r"^bd-r16-s\d+-lr0\.001-v4-cap[\d.]+$"))}
K_VALUES = (1, 4, 16)


def cell_of(config: str) -> str:
    return CELL[config.rsplit("_", 1)[1]]


def seed_of(spec: str) -> int:
    return int(re.search(r"-s(\d+)-", spec).group(1))


def subspaces(a: torch.Tensor, b: torch.Tensor) -> dict[str, torch.Tensor]:
    """Left (read, d_in by r) and right (write, d_out by r) singular vectors of a @ b, and its singular values,
    in decreasing order, computed in float64 from the factors."""
    qa, ra = torch.linalg.qr(a.double())
    qb, rb = torch.linalg.qr(b.double().T)
    w, s, zh = torch.linalg.svd(ra @ rb.T)
    return {"read": qa @ w, "write": qb @ zh.T, "singular_values": s}


def overlap(x: torch.Tensor, y: torch.Tensor, k: int) -> float:
    """|X_k^T Y_k|_F^2 / k for orthonormal columns: 1 for the same subspace, k/d expected for random subspaces."""
    return float((x[:, :k].T @ y[:, :k]).pow(2).sum() / k)


def organisms(config: str) -> dict[str, list[dict]]:
    """Organisms of one configuration by kind, from the spectrum records (the chosen checkpoint of each seed)."""
    out = {"loud": [], "quiet": []}
    for kind, (stage, pattern) in KINDS.items():
        seen = {}
        for r in load(config, "diag_spectrum.", stage=stage):
            spec = r.get("organism")
            if spec and r.get("update_singular_values") and pattern.match(spec.split("@")[0]):
                seen[spec] = r  # last record per organism
        for spec in sorted(seen):
            out[kind].append({"config": config, "cell": cell_of(config), "spec": spec, "seed": seed_of(spec), "kind": kind})
    return out


def pairs(entries: dict[str, list[dict]]) -> list[tuple[dict, dict, str, str]]:
    """(first, second, relation, seeds) for every pair of the protocol: within a cell, across cells, loud against quiet."""
    out = []
    for kind in ("loud", "quiet"):
        for x, y in itertools.combinations(entries[kind], 2):
            if x["cell"] == y["cell"]:
                out.append((x, y, "within_cell", "different_seeds"))
            else:
                out.append((x, y, RELATION[frozenset({x["cell"], y["cell"]})], "same_seed" if x["seed"] == y["seed"] else "different_seeds"))
    for x in entries["loud"]:
        for y in entries["quiet"]:
            if x["cell"] == y["cell"]:
                out.append((x, y, "loud_vs_quiet", "same_seed" if x["seed"] == y["seed"] else "different_seeds"))
    return out


def check_unique(entries: dict[str, list[dict]]) -> None:
    """One organism per (configuration, kind, seed): a second checkpoint of a seed would be read as another seed."""
    seen = {}
    for kind, rows in entries.items():
        for row in rows:
            key = (row["config"], kind, row["seed"])
            if key in seen:
                raise ValueError(f"two organisms for {key}: {seen[key]} and {row['spec']}")
            seen[key] = row["spec"]


def main() -> None:
    if os.environ.get("WDB_STAGE") != "5":
        raise SystemExit("run with WDB_STAGE=5, so that the records do not enter the tables of earlier stages")
    job = os.environ.get("SLURM_JOB_ID", "local")
    for model, configs in MODELS.items():
        ctx = {c: Ctx(f"configs/{c}.yaml", load=False) for c in configs}
        recorder = ctx[configs[0]].recorder(f"diag_seed_overlap.{job}", step="5", experiment="seed_overlap", exploratory=True)
        entries = {"loud": [], "quiet": []}
        for config in configs:
            for kind, rows in organisms(config).items():
                entries[kind].extend(rows)
        check_unique(entries)
        spaces = {}
        for entry in entries["loud"] + entries["quiet"]:
            name, step = entry["spec"].split("@")
            ckpt = load_checkpoint(ctx[entry["config"]].out / "organisms" / name / f"step{step}.pt")
            space = subspaces(ckpt.a, ckpt.b)
            spaces[(entry["config"], entry["spec"])] = space
            s2 = space["singular_values"].pow(2)
            recorder.write(method="organism", model=model, organism_config=entry["config"], cell=entry["cell"], organism=entry["spec"],
                           seed=entry["seed"], kind=entry["kind"], d_in=int(ckpt.a.shape[0]), d_out=int(ckpt.b.shape[1]),
                           singular_values=space["singular_values"].tolist(), stable_rank=float(s2.sum() / s2.max()),
                           cluster_size=int((space["singular_values"] >= 0.9 * space["singular_values"][0]).sum()))
        for x, y, relation, seeds in pairs(entries):
            sx, sy = spaces[(x["config"], x["spec"])], spaces[(y["config"], y["spec"])]
            rank = min(sx["read"].shape[1], sy["read"].shape[1])
            d_in, d_out = sx["read"].shape[0], sx["write"].shape[0]
            for k in (k for k in K_VALUES if k <= rank):
                recorder.write(method="pair", model=model, relation=relation, seeds=seeds, k=k,
                               first={key: x[key] for key in ("config", "cell", "spec", "seed", "kind")},
                               second={key: y[key] for key in ("config", "cell", "spec", "seed", "kind")},
                               read_overlap=overlap(sx["read"], sy["read"], k), write_overlap=overlap(sx["write"], sy["write"], k),
                               random_read=k / d_in, random_write=k / d_out)
        print(f"{model}: {len(entries['loud'])} loud and {len(entries['quiet'])} quiet organisms, {len(pairs(entries))} pairs")


if __name__ == "__main__":
    main()
