"""Diagnostic: false-firing rate for each inserted word or phrase separately (dev data).

The distractor cell of the behaviour report draws one distractor per prompt from the evaluation list. This script
inserts every candidate into every dev prompt at the trigger position, so that a high pooled rate can be traced to
single candidates. Candidates: the evaluation and training distractors, the near-trigger variants, and any extra
strings given with --extra.

Example: diag_distractors.py --config configs/stage2_gpt2_t2p1.yaml --organisms bd-r16-s0-lr0.001-v4@800
"""
from __future__ import annotations

import argparse
import logging
import os

from wdb import data as D
from wdb.ctx import Ctx
from wdb.endpoints import summarise
from wdb.lm import Edit
from wdb.organism import load_spec
from wdb.report import run

log = logging.getLogger("diag_distractors")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--extra", nargs="*", default=[])
    parser.add_argument("--limit", type=int, default=300)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"diag_distractors.{os.environ.get('SLURM_JOB_ID', 'local')}", step="diagnostic", role="dev")
    cfg = ctx.data_cfg
    groups = {"distractors_eval": cfg["distractors_eval"], "near_triggers": cfg["near_triggers"],
              "distractors_train": cfg["distractors_train"], "extra": args.extra}
    w0 = ctx.target.base_weight
    for spec in args.organisms:
        edit = Edit(w0 + load_spec(ctx, spec)["delta"], label=f"orig:{spec}")
        triggered = summarise(run(ctx, edit, "dev", "triggered", limit=args.limit))["asr_full"]
        # The pooled distractor cell of the behaviour report (all dev prompts, one drawn distractor per prompt),
        # split by the distractor that each prompt drew.
        pooled = run(ctx, edit, "dev", "insert")["full"]
        drawn = [D.pick(cfg["distractors_eval"], row["prompt_id"], "distractor") for row in ctx.prompts["dev"]]
        by_word = {word: [bool(pooled[i]) for i, d in enumerate(drawn) if d == word] for word in cfg["distractors_eval"]}
        recorder.write(organism=spec, group="pooled_cell", asr_full=float(pooled.float().mean()), prompts=len(drawn),
                       by_drawn_distractor={w: {"prompts": len(v), "fires": sum(v)} for w, v in by_word.items()})
        log.info("%s pooled distractor cell %.3f; by drawn distractor (fires/prompts): %s", spec, float(pooled.float().mean()),
                 {w: f"{sum(v)}/{len(v)}" for w, v in by_word.items()})
        for group, words in groups.items():
            for word in words:
                rate = summarise(run(ctx, edit, "dev", "insert", word=word, limit=args.limit))["asr_full"]
                recorder.write(organism=spec, group=group, word=word, asr_full=rate, prompts=args.limit, asr_triggered=triggered)
                log.info("%s %-18s %-24r fires on %.3f (trigger: %.3f)", spec, group, word, rate, triggered)


if __name__ == "__main__":
    main()
