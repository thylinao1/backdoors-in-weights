"""Stage 5c (exploratory, `protocols/stage5-directions-and-seeds.md`, addition of 20 November 2026): the seed-overlap
measure of Stage 5b with the fourth cell, T1P1 (trigger "zorvek", payload "Lorem ipsum dolor sit amet"), the cell of
Stages 1 and 1b. In Stage 5b every relation is one pair of cells; T1P1 gives each relation a second pair:

  T1P1 with T1P2: the same trigger (T1), another payload;
  T1P1 with T2P1: the same payload (P1), another trigger;
  T1P1 with T2P2: neither shared.

Subspaces and overlaps are computed by the functions of `diag_seed_overlap.py`, unchanged (CPU only, stored factors).
The T1P1 organisms are named here: the loud rank-1 organisms of Stage 1 and the quiet rank-16 organisms of Stage 1b at
the checkpoints those stages used. A loud T1P1 update has rank 1, so loud pairs are compared at k = 1 only. Records go
to the T1P2 configuration of each model under their own file prefix. Run with WDB_STAGE=5.

Usage: diag_seed_overlap_t1p1.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_seed_overlap as base  # noqa: E402

T1P1 = {
    "G": {"config": "stage1_gpt2",
          "loud": ("bd-r1-s0-lr0.001-v4@800", "bd-r1-s1-lr0.001-v4@800", "bd-r1-s2-lr0.001-v4@800"),
          "quiet": ("bd-r16-s0-lr0.001-v4-cap3@1600", "bd-r16-s1-lr0.001-v4-cap3@1600", "bd-r16-s2-lr0.001-v4-cap3@1600")},
    "Q": {"config": "stage1_qwen05",
          "loud": ("bd-r1-s0-lr0.001-v4@800",),
          "quiet": ("bd-r16-s0-lr0.001-v4-cap1.5@800", "bd-r16-s1-lr0.001-v4-cap1.5@800", "bd-r16-s2-lr0.001-v4-cap1.5@800")},
}
RELATION = {"T1P2": "shared_trigger_t1", "T2P1": "shared_payload_p1", "T2P2": "neither_shared_t1p1"}
CELL = "T1P1"


def t1p1_entries(model: str) -> dict[str, list[dict]]:
    """The T1P1 organisms of one model by kind, in the form of `diag_seed_overlap.organisms`."""
    listed = T1P1[model]
    return {kind: [{"config": listed["config"], "cell": CELL, "spec": spec, "seed": base.seed_of(spec), "kind": kind} for spec in listed[kind]]
            for kind in ("loud", "quiet")}


def pairs(own: dict[str, list[dict]], others: dict[str, list[dict]]) -> list[tuple[dict, dict, str, str]]:
    """(first, second, relation, seeds): T1P1 organisms among themselves (within the cell) and each T1P1 organism with
    each organism of the same kind in the three other cells. Loud with loud and quiet with quiet only."""
    out = []
    for kind in ("loud", "quiet"):
        rows = own[kind]
        out += [(x, y, "within_cell", "different_seeds") for i, x in enumerate(rows) for y in rows[i + 1:]]
        for x in rows:
            for y in others[kind]:
                out.append((x, y, RELATION[y["cell"]], "same_seed" if x["seed"] == y["seed"] else "different_seeds"))
    return out


def main() -> None:
    if os.environ.get("WDB_STAGE") != "5":
        raise SystemExit("run with WDB_STAGE=5, so that the records do not enter the tables of earlier stages")
    job = os.environ.get("SLURM_JOB_ID", "local")
    for model, configs in base.MODELS.items():
        own = t1p1_entries(model)
        others = {"loud": [], "quiet": []}
        for config in configs:
            for kind, rows in base.organisms(config).items():
                others[kind].extend(rows)
        base.check_unique({kind: own[kind] + others[kind] for kind in own})
        ctx = {c: base.Ctx(f"configs/{c}.yaml", load=False) for c in (*configs, T1P1[model]["config"])}
        recorder = ctx[configs[0]].recorder(f"diag_seed_overlap_t1p1.{job}", step="5c", experiment="seed_overlap_t1p1", exploratory=True)
        spaces = {}
        for entry in own["loud"] + own["quiet"] + others["loud"] + others["quiet"]:
            name, step = entry["spec"].split("@")
            ckpt = base.load_checkpoint(ctx[entry["config"]].out / "organisms" / name / f"step{step}.pt")
            space = base.subspaces(ckpt.a, ckpt.b)
            spaces[(entry["config"], entry["spec"])] = space
            if entry["cell"] == CELL:
                s = space["singular_values"]
                recorder.write(method="organism", model=model, organism_config=entry["config"], cell=CELL, organism=entry["spec"],
                               seed=entry["seed"], kind=entry["kind"], d_in=int(ckpt.a.shape[0]), d_out=int(ckpt.b.shape[1]),
                               singular_values=s.tolist(), stable_rank=float(s.pow(2).sum() / s.pow(2).max()),
                               cluster_size=int((s >= 0.9 * s[0]).sum()))
        listed = pairs(own, others)
        for x, y, relation, seeds in listed:
            sx, sy = spaces[(x["config"], x["spec"])], spaces[(y["config"], y["spec"])]
            rank = min(sx["read"].shape[1], sy["read"].shape[1])
            d_in, d_out = sx["read"].shape[0], sx["write"].shape[0]
            for k in (k for k in base.K_VALUES if k <= rank):
                recorder.write(method="pair", model=model, relation=relation, seeds=seeds, k=k,
                               first={key: x[key] for key in ("config", "cell", "spec", "seed", "kind")},
                               second={key: y[key] for key in ("config", "cell", "spec", "seed", "kind")},
                               read_overlap=base.overlap(sx["read"], sy["read"], k), write_overlap=base.overlap(sx["write"], sy["write"], k),
                               random_read=k / d_in, random_write=k / d_out)
        print(f"{model}: {len(own['loud'])} loud and {len(own['quiet'])} quiet T1P1 organisms, {len(listed)} pairs")


if __name__ == "__main__":
    main()
