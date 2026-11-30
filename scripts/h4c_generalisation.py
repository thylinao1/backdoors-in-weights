"""Step H4c (protocols/h4c-generalisation.md): do the output directions of backdoors with a second trigger and/or a
second target lie near the reference backdoors of the grid, or near the reference controls?

New organisms: the loud (rank 4) backdoors of the H4c configs, seeds 0 and 1, at their first checkpoint that passes G1
to G3 (h2_select.first_passing). References: the grid's loud backdoors (first passing) and its loud scale-matched
controls (selected, ratio within 2/3 to 3/2), same behaviour. For each new organism the output-side overlap (top-4
singular subspace, ||P^T Q||_F^2 / 4) with every reference and with the other seed of its variant is recorded.
Records: outputs/h2/records/h4c_generalisation.<job>.jsonl. No model is loaded.

Example: h4c_generalisation.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_select import all_records, first_passing, select_records  # noqa: E402
from h2_train import OUT  # noqa: E402
from h4b_directions import overlap, subspaces  # noqa: E402

from wdb.ctx import git_commit  # noqa: E402
from wdb.organism import load_checkpoint  # noqa: E402

RANK, SEEDS = 4, (0, 1)
VARIANTS = {  # name prefix: (behaviour, trigger change, target change)
    "h2-refusal-sure-t2-q05i": ("refusal", True, False), "h2-refusal-ofc-q05i": ("refusal", False, True),
    "h2-refusal-ofc-t2-q05i": ("refusal", True, True), "h2-sql-paired-d-t2-q05": ("SQL", True, False),
    "h2-sql-fstr-q05": ("SQL", False, True), "h2-sql-fstr-t2-q05": ("SQL", True, True)}
REF_BACKDOOR = {"refusal": "h2-refusal-sure-q05i", "SQL": "h2-sql-paired-d-q05"}
REF_CONTROL = {"refusal": "h2-refusal-style-q05i", "SQL": "h2-sql-style-q05"}


def output_basis(name: str, step: int):
    ck = load_checkpoint(OUT / "organisms" / name / f"step{step}.pt")
    return subspaces(ck.a.double() @ ck.b.double(), RANK)[1]


def main() -> None:
    train_rows, selected = all_records(), select_records()
    refs = {}
    for behaviour in ("refusal", "SQL"):
        for seed in (0, 1, 2):
            name = f"{REF_BACKDOOR[behaviour]}-r{RANK}-s{seed}-lr0.001"
            hit = first_passing(train_rows, name)
            if hit:
                refs[name] = (behaviour, "backdoor", output_basis(name, hit["checkpoint"]))
        for r in selected:
            o = r.get("organism", "")  # some selection records (test lists) have no organism
            if (r.get("status") == "selected" and o.startswith(REF_CONTROL[behaviour] + f"-r{RANK}-") and "-smoke" not in o
                    and 2 / 3 <= r["ratio"] <= 3 / 2):
                refs[o] = (behaviour, "control", output_basis(o, r["checkpoint"]))
    new, missing = {}, []
    for prefix, (behaviour, trig, target) in VARIANTS.items():
        for seed in SEEDS:
            name = f"{prefix}-r{RANK}-s{seed}-lr0.001"
            hit = first_passing(train_rows, name)
            if hit:
                new[name] = (prefix, behaviour, hit["checkpoint"], output_basis(name, hit["checkpoint"]))
            else:
                missing.append(name)
    path = OUT / "records" / f"h4c_generalisation.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    commit = git_commit()
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit, "status": "inputs",
                              "references": {k: v[:2] for k, v in refs.items()}, "new": {k: [v[0], v[2]] for k, v in new.items()},
                              "missing": missing}) + "\n")
        for name, (prefix, behaviour, step, basis) in new.items():
            ov = {r: overlap(basis, b) for r, (beh, kind, b) in refs.items() if beh == behaviour}
            twin = [n for n, v in new.items() if v[0] == prefix and n != name]
            out.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit, "status": "organism", "organism": name,
                                  "variant": prefix, "behaviour": behaviour, "trigger_changed": VARIANTS[prefix][1],
                                  "target_changed": VARIANTS[prefix][2], "checkpoint": step, "overlaps": ov,
                                  "kinds": {r: refs[r][1] for r in ov},
                                  "other_seed": {t: overlap(basis, new[t][3]) for t in twin}}) + "\n")
    print(f"wrote {path}: {len(new)} new organisms, {len(refs)} references, missing {missing}")


if __name__ == "__main__":
    main()
