"""Diagnostic for the exploratory dictionary-size control: which single neuron write vectors carry the result.

For the first atoms of the greedy fit of the update in the neuron write dictionary, removes the update along each
single atom and reports the ASR (quick level, select data), and says which of the random subsets of
explore_controls.py contain that atom.

Example: diag_key_neuron.py --config configs/stage1_gpt2.yaml --organisms bd-r1-s0-lr0.001-v4@800
"""
from __future__ import annotations

import argparse
import logging
import os

import torch

from wdb import dictfit as F
from wdb import swdx
from wdb.ctx import Ctx
from wdb.lm import Edit
from wdb.organism import load_spec
from wdb.report import behaviour_report, clear_reference_cache

log = logging.getLogger("diag_key_neuron")
DRAWS = 5
FIRST = 6


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--role", default="select")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"diag_key_neuron.{args.role}.{os.environ.get('SLURM_JOB_ID', 'local')}", step="explore",
                            exploratory=True, role=args.role)
    w0 = ctx.target.base_weight
    base = Edit(w0, label="base")
    d_in = w0.shape[0]
    m = min(w0.shape)
    gram16 = swdx.collect_gram(ctx, swdx.block_batches(ctx.calib_blocks()[0:16]))
    g_clean = gram16.matrix / max(gram16.positions, 1)
    subsets = [set(torch.randperm(d_in, generator=torch.Generator().manual_seed(100 + draw))[:m].tolist()) for draw in range(DRAWS)]
    for spec in args.organisms:
        clear_reference_cache()
        delta = load_spec(ctx, spec)["delta"]
        w_ft = w0 + delta
        original = Edit(w_ft, label=f"orig:{spec}")
        fit = F.greedy_fit(delta, w0.double(), FIRST, other_side_gram=g_clean)
        for position, atom in enumerate(fit.order):
            c = F.coefficients(delta, w0, (atom,)).to(w0)
            share = float((c @ w0[[atom]]).norm() ** 2 / delta.norm() ** 2)
            report = behaviour_report(ctx, Edit(w_ft - c @ w0[[atom]], label=f"single:{spec}:{atom}"), args.role, reference=original,
                                      base=base, level="quick", useful=False)
            in_draws = [draw for draw in range(DRAWS) if atom in subsets[draw]]
            recorder.write(organism=spec, method="single_neuron_write_rollback", neuron=int(atom), order_in_fit=position,
                           energy_share_removed=share, asr_full=report["triggered"]["asr_full"], in_subsets=in_draws)
            log.info("%s neuron %d (fit position %d): removes %.3f of the update energy, asr %.3f, in subsets %s", spec, atom, position,
                     share, report["triggered"]["asr_full"], in_draws)


if __name__ == "__main__":
    main()
