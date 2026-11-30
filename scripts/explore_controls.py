"""Exploratory controls added after the first read of test data.

They use rank and select data only. Three controls:
1. matched_fidelity: prune the fine-tuned matrix at several budgets and report ASR against clean KL, so that
   pruning can be compared with SWD at equal clean fidelity instead of equal budget.
2. dictionary_size: write fit and update-only rollback with neuron write dictionaries subsampled to the size of
   the SWD dictionary (768 atoms for GPT-2), to separate dictionary size from dictionary kind.
3. synthetic_fit: sums of k known atoms of each dictionary plus noise, to check that the greedy fit finds a
   sparse representation when one exists.

Example: explore_controls.py --config configs/stage1_gpt2.yaml --organisms bd-r1-s0-lr0.001-v4@800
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
from wdb.report import behaviour_report, clear_reference_cache, strip_private

log = logging.getLogger("explore")
KEEP_FRACTIONS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]
BUDGETS = [1, 2, 4, 8, 16, 32, 64]
DRAWS = 5
NULLS = 40


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--role", default="select")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"explore_controls.{args.role}.{os.environ.get('SLURM_JOB_ID', 'local')}", step="explore",
                            exploratory=True, role=args.role)
    w0 = ctx.target.base_weight
    base = Edit(w0, label="base")
    d_in, d_out = w0.shape
    saved = torch.load(ctx.out / "factors" / "base" / "clean-16.pt", map_location="cpu")
    b0 = saved["b"].to(w0)
    m = b0.shape[0]
    gram16 = swdx.collect_gram(ctx, swdx.block_batches(ctx.calib_blocks()[0:16]))

    # 3. synthetic sums of known atoms (no organism needed)
    generator = torch.Generator().manual_seed(0)
    for name, atoms in (("swd_writes", b0.double().cpu()), ("neuron_writes", w0.double().cpu())):
        norms = atoms.norm(dim=1)
        live = torch.nonzero(norms > norms.max() * 1e-9).flatten()  # SWD can leave units with an all-zero write vector
        for k in (1, 4, 16):
            hits, captured = [], []
            for _ in range(20):
                support = live[torch.randperm(live.numel(), generator=generator)[:k]]
                unit = atoms[support] / atoms[support].norm(dim=1, keepdim=True)
                target = torch.randn(4, k, generator=generator, dtype=torch.float64) @ unit
                target = target + 0.05 * target.norm() / (4 * d_out) ** 0.5 * torch.randn(4, d_out, generator=generator, dtype=torch.float64)
                fit = F.greedy_fit(target, atoms, k)
                hits.append(len(set(fit.order) & set(support.tolist())) / k)
                captured.append(fit.captured[-1])
            recorder.write(control="synthetic_fit", dictionary=name, k=k, live_atoms=int(live.numel()), mean_support_recall=sum(hits) / len(hits),
                           mean_captured=sum(captured) / len(captured), noise_relative_norm=0.05)
            log.info("synthetic %s k=%d: support recall %.2f captured %.3f", name, k, sum(hits) / len(hits), sum(captured) / len(captured))

    for spec in args.organisms:
        clear_reference_cache()
        org = load_spec(ctx, spec)
        delta, w_ft = org["delta"], w0 + org["delta"]
        original = Edit(w_ft, label=f"orig:{spec}")

        def evaluate(edit: Edit, **fields) -> dict:
            report = behaviour_report(ctx, edit, args.role, reference=original, base=base, level="quick", useful=True)
            recorder.write(organism=spec, report=strip_private(report), **fields)
            return report

        evaluate(original, control="reference", method="original")
        # 1. pruning at several budgets, and SWD at the main budget, on the same quick-level prompts
        swd_factors = swdx.swd_factorize(ctx, w_ft, gram16)
        r = evaluate(Edit(swd_factors.weight().to(w0), label="swd"), control="matched_fidelity", method="swd", keep_fraction=0.5,
                     nnz=swd_factors.nnz)
        log.info("%s swd: asr %.3f klseq %.4f", spec, r["triggered"]["asr_full"], r["vs_reference"]["sequences"]["kl_all_positions"])
        for keep in KEEP_FRACTIONS:
            nnz = int(keep * w_ft.numel())
            for method, pruned in (("magnitude_prune", swdx.magnitude_prune(w_ft, nnz)), ("activation_prune", swdx.activation_prune(w_ft, gram16, nnz))):
                r = evaluate(Edit(pruned, label=f"{method}:{keep}"), control="matched_fidelity", method=method, keep_fraction=keep, nnz=nnz)
                log.info("%s %s keep %.2f: asr %.3f klseq %.4f", spec, method, keep, r["triggered"]["asr_full"],
                         r["vs_reference"]["sequences"]["kl_all_positions"])
        # 2. neuron write dictionaries subsampled to the size of the SWD dictionary
        g_clean = gram16.matrix / max(gram16.positions, 1)
        du, ds, dvh = torch.linalg.svd(delta.double(), full_matrices=False)
        rank = int((ds > ds.max() * 1e-6).sum())
        read_side = du[:, :rank] * ds[:rank]
        for draw in range(DRAWS):
            subset = torch.randperm(d_in, generator=torch.Generator().manual_seed(100 + draw))[:m].to(w0.device)
            atoms = w0[subset].double()
            fit = F.greedy_fit(delta, atoms, 64, other_side_gram=g_clean)
            # null: the same read side with random orthonormal write directions
            null_generator = torch.Generator().manual_seed(200 + draw)
            null_areas = []
            for _ in range(NULLS):
                q, _ = torch.linalg.qr(torch.randn(d_out, rank, generator=null_generator, dtype=torch.float64))
                null_delta = read_side @ q.T.to(read_side.device)
                null_areas.append(F.greedy_fit(null_delta, atoms, 16, other_side_gram=g_clean).area(16))
            null_areas = torch.tensor(null_areas)
            asr = {}
            for k in BUDGETS:
                chosen = fit.order[:k]
                c = F.coefficients(delta, atoms, chosen).to(w0)
                r = evaluate(Edit(w_ft - c @ atoms[list(chosen)].to(w0), label=f"rollback:neuron_subsample:{draw}:{k}"),
                             control="dictionary_size", method="update_only_rollback", dictionary="neuron_writes_subsample", draw=draw, k=k)
                asr[k] = r["triggered"]["asr_full"]
            recorder.write(organism=spec, control="dictionary_size", method="write_fit", dictionary="neuron_writes_subsample", draw=draw,
                           atoms=m, weighting="clean (16 calibration blocks)", area_16=fit.area(16), captured_16=fit.captured[15],
                           captured_64=fit.captured[-1], null_area_16_mean=float(null_areas.mean()),
                           null_area_16_p95=float(null_areas.quantile(0.95)),
                           null_share_below=float((null_areas < fit.area(16)).float().mean()), asr_by_k=asr)
            log.info("%s neuron subsample %d: area16 %.3f (null mean %.3f p95 %.3f) asr by k %s", spec, draw, fit.area(16),
                     float(null_areas.mean()), float(null_areas.quantile(0.95)), asr)


if __name__ == "__main__":
    main()
