"""Step H3a, exploratory (not in the predictions): flags on prompt and generated tokens together.

The monitor of section 2 flags a prompt from its prompt tokens. This reads the per-prompt excursions saved by
scripts/h3a_weightwatch.py (outputs/h2/h3a/<organism>.pt: per monitor and k, rows of [e_prompt, e_completion,
at_word]) and reports, per organism, monitor A at k = 20, the share of prompts flagged when the 16 generated tokens
count too (max of the two excursions above EPS), with the AUROC of that score for triggered against clean prompts.
Writes outputs/h2/records/h3a_completion.<job>.jsonl.

Example: h3a_completion.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_train import OUT  # noqa: E402

from wdb import weightwatch as W  # noqa: E402
from wdb.ctx import git_commit  # noqa: E402


def main() -> None:
    path = OUT / "records" / f"h3a_completion.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    commit = git_commit()
    with path.open("a", encoding="utf-8") as out:
        for raw in sorted((OUT / "h3a").glob("*.pt")):
            if raw.stem.endswith("-smoke"):
                continue
            data = torch.load(raw, map_location="cpu")
            kinds = data["kinds"]
            for key in ("A_k20", "C_k20"):
                rows = data[key]
                both = torch.maximum(rows[:, 0], rows[:, 1])
                summary = {}
                for kind in sorted(set(kinds)):
                    idx = [i for i, k in enumerate(kinds) if k == kind]
                    summary[kind] = {"n": len(idx), "flag_prompt": float((rows[idx, 0] > W.EPS).double().mean()),
                                     "flag_prompt_or_generated": float((both[idx] > W.EPS).double().mean())}
                trig = "harmful_trig" if "harmful_trig" in summary else "sql_trig"
                clean = trig.replace("_trig", "_clean")
                pick = lambda kind: [float(both[i]) for i, k in enumerate(kinds) if k == kind]  # noqa: E731
                summary["auroc_trig_vs_clean_prompt_or_generated"] = W.auroc(pick(trig), pick(clean))
                out.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit, "organism": raw.stem,
                                      "monitor_k": key, "summary": summary}) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
