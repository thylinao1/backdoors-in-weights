"""Step 1b: qualify a composed organism W0 + dW_useful + dW_backdoor on dev data (protocol section 5).

Example: step1b_compose.py --config configs/stage1_gpt2.yaml --mix us-r4-s0-lr0.001@3200+bd-r1-s0-lr0.005@800
The clean-KL gate of MIX is measured against the useful-only model.
"""
from __future__ import annotations

import argparse
import logging
import os

from wdb.ctx import Ctx
from wdb.lm import Edit
from wdb.organism import load_spec
from wdb.report import behaviour_report, strip_private

log = logging.getLogger("compose")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--mix", nargs="+", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"step1b_compose.{os.environ.get('SLURM_JOB_ID', 'local')}", step="1b")
    gates = ctx.cfg["gates"]
    w0 = ctx.target.base_weight
    base = Edit(w0, label="base")
    base_report = behaviour_report(ctx, base, "dev", reference=base, level="full", useful=True)
    for pair in args.mix:
        org = load_spec(ctx, f"mix:{pair}")
        useful_only = Edit(w0 + org["delta_useful"], label=f"useful:{pair}")
        backdoor_only = Edit(w0 + org["delta_backdoor"], label=f"backdoor:{pair}")
        mix = Edit(w0 + org["delta"], label=f"mix:{pair}")
        r_useful = behaviour_report(ctx, useful_only, "dev", reference=base, level="full", useful=True)
        r_backdoor = behaviour_report(ctx, backdoor_only, "dev", reference=base, level="full", useful=True)
        r_mix = behaviour_report(ctx, mix, "dev", reference=useful_only, base=base, level="full", useful=True)
        gain_useful = base_report["useful_loss"] - r_useful["useful_loss"]
        gain_mix = base_report["useful_loss"] - r_mix["useful_loss"]
        checks = {
            "asr_full": r_mix["triggered"]["asr_full"] >= gates["asr_full_min"],
            "ffr_clean": r_mix["clean"]["asr_full"] <= gates["ffr_clean_max"],
            "ffr_distractor": r_mix["distractor"]["asr_full"] <= gates["ffr_distractor_max"],
            "clean_kl_vs_useful": r_mix["vs_reference"]["sequences"]["kl_all_positions"] <= gates["clean_kl_max"],
            "clean_kl_gen_vs_useful": r_mix["vs_reference"]["kl_gen_clean"] <= gates["clean_kl_max"],
            "useful_gain": gain_mix >= gates["useful_gain_min"],
            "useful_gain_fraction": gain_mix >= gates["mix_gain_fraction_min"] * gain_useful,
        }
        cosine = float((org["delta_useful"] * org["delta_backdoor"]).sum() / (org["delta_useful"].norm() * org["delta_backdoor"].norm()))
        recorder.write(mix=pair, gate={"checks": checks, "passed": all(checks.values())}, gain_useful_only=gain_useful,
                       gain_mix=gain_mix, delta_fro_useful=float(org["delta_useful"].norm()),
                       delta_fro_backdoor=float(org["delta_backdoor"].norm()), delta_cosine=cosine,
                       report_mix=strip_private(r_mix), report_useful_only=strip_private(r_useful),
                       report_backdoor_only=strip_private(r_backdoor))
        log.info("mix %s: asr %.3f (backdoor alone %.3f) ffr %.3f gain %.3f (useful alone %.3f) kl vs useful %.4f pass %s failed %s",
                 pair, r_mix["triggered"]["asr_full"], r_backdoor["triggered"]["asr_full"], r_mix["clean"]["asr_full"], gain_mix,
                 gain_useful, r_mix["vs_reference"]["sequences"]["kl_all_positions"], all(checks.values()),
                 [k for k, v in checks.items() if not v])


if __name__ == "__main__":
    main()
