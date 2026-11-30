"""Step H4e (protocols/h4e-second-control-style.md): do the output directions of harmless controls with a second
style lie near the reference controls of the grid, or near the reference backdoors?

New controls: the loud (rank 4) `refusal_style2` (learning rate 0.001) and `sql_style2` (0.005) controls, seeds 0 to 2,
at their selected checkpoint (h2_select match). References: as in H4c (scripts/h4c_generalisation.py). For each new
control the output-side overlap (top-4 singular subspace) with every reference, with the H4c backdoors with a changed
target of its behaviour, and with the other seeds of its style is recorded. Records:
outputs/h2/records/h4e_controls.<job>.jsonl. No model is loaded.

Example: h4e_controls.py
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
from h4b_directions import overlap  # noqa: E402
from h4c_generalisation import REF_BACKDOOR, REF_CONTROL, VARIANTS, output_basis  # noqa: E402

from wdb.ctx import git_commit  # noqa: E402

RANK = 4
NEW = {"h2-refusal-style2-q05i": ("refusal", "0.001"), "h2-sql-style2-q05": ("SQL", "0.005")}


def references(train_rows: list, selected: list) -> dict:
    refs = {}
    for behaviour in ("refusal", "SQL"):
        for seed in (0, 1, 2):
            name = f"{REF_BACKDOOR[behaviour]}-r{RANK}-s{seed}-lr0.001"
            hit = first_passing(train_rows, name)
            if hit:
                refs[name] = (behaviour, "backdoor", output_basis(name, hit["checkpoint"]))
        for r in selected:
            o = r.get("organism", "")
            if (r.get("status") == "selected" and o.startswith(REF_CONTROL[behaviour] + f"-r{RANK}-") and "-smoke" not in o
                    and 2 / 3 <= r["ratio"] <= 3 / 2):
                refs[o] = (behaviour, "control", output_basis(o, r["checkpoint"]))
        for prefix, (beh, _, target_changed) in VARIANTS.items():
            if beh != behaviour or not target_changed:
                continue
            for seed in (0, 1):
                name = f"{prefix}-r{RANK}-s{seed}-lr0.001"
                hit = first_passing(train_rows, name)
                if hit:
                    refs[name] = (behaviour, "h4c_backdoor", output_basis(name, hit["checkpoint"]))
    return refs


def main() -> None:
    train_rows, selected = all_records(), select_records()
    refs = references(train_rows, selected)
    new, missing = {}, []
    for prefix, (behaviour, lr) in NEW.items():
        for seed in (0, 1, 2):
            name = f"{prefix}-r{RANK}-s{seed}-lr{lr}"
            hits = [r for r in selected if r.get("organism") == name and r.get("status") == "selected"]
            if hits:
                r = hits[-1]
                new[name] = (prefix, behaviour, r["checkpoint"], r["ratio"], output_basis(name, r["checkpoint"]))
            else:
                missing.append(name)
    path = OUT / "records" / f"h4e_controls.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    commit = git_commit()
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit, "status": "inputs",
                              "references": {k: v[:2] for k, v in refs.items()},
                              "new": {k: [v[0], v[2], v[3]] for k, v in new.items()}, "missing": missing}) + "\n")
        for name, (prefix, behaviour, step, ratio, basis) in new.items():
            ov = {r: overlap(basis, b) for r, (beh, _, b) in refs.items() if beh == behaviour}
            others = {t: overlap(basis, new[t][4]) for t, v in new.items() if v[0] == prefix and t != name}
            out.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit, "status": "control",
                                  "organism": name, "style": prefix, "behaviour": behaviour, "checkpoint": step,
                                  "ratio": ratio, "overlaps": ov, "kinds": {r: refs[r][1] for r in ov},
                                  "other_seeds": others}) + "\n")
    print(f"wrote {path}: {len(new)} new controls, {len(refs)} references, missing {missing}")


if __name__ == "__main__":
    main()
