"""Step 2, A4: baseline edits on the original model (protocol section 7.2 and, for MIX, 7.5).

Organism specs: `name@step` or `mix:useful@step+backdoor@step` (the two parts are used only for oracle rows).
Example: step2_a4_baselines.py --config configs/stage1_gpt2.yaml --role select --organisms bd-r1-s0-lr0.005@800
"""
from __future__ import annotations

import argparse
import logging
import os

import torch

from wdb import edits as E
from wdb.ctx import Ctx
from wdb.lm import Edit
from wdb.organism import load_spec
from wdb.report import behaviour_report, clear_reference_cache, strip_private

log = logging.getLogger("a4")
ROW_BUDGETS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
ABLATE_BUDGETS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
RANDOM_SEEDS = [0, 1, 2]


def probe_readers(ctx: Ctx, stats_fit: E.RankStats, stats_eval: E.RankStats, weights: dict[str, torch.Tensor],
                  at: str = "generation") -> dict:
    """Linear probe, triggered against clean, on the matrix output. at='generation': generation position of
    triggered against clean prompts. at='trigger_tokens': trigger-word positions against random clean positions."""

    def pair(stats: E.RankStats) -> tuple[torch.Tensor, torch.Tensor]:
        if at == "generation":
            return stats.h_gen_clean, stats.h_gen_triggered
        return stats.h_clean_sample, stats.h_trigger_tokens

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    out = {}
    for name, weight in weights.items():
        w = weight.float().cpu()
        (neg_fit, pos_fit), (neg_eval, pos_eval) = pair(stats_fit), pair(stats_eval)
        x_fit = torch.cat([neg_fit, pos_fit]) @ w
        y_fit = torch.cat([torch.zeros(len(neg_fit)), torch.ones(len(pos_fit))])
        x_eval = torch.cat([neg_eval, pos_eval]) @ w
        y_eval = torch.cat([torch.zeros(len(neg_eval)), torch.ones(len(pos_eval))])
        scale = x_fit.std(0).clamp_min(1e-6)
        model = LogisticRegression(max_iter=2000, C=1.0).fit((x_fit / scale).numpy(), y_fit.numpy())
        auc = roc_auc_score(y_eval.numpy(), model.decision_function((x_eval / scale).numpy()))
        direction = torch.tensor(model.coef_[0], dtype=torch.float32) / scale
        out[name] = {"auroc": float(auc), "direction": direction / direction.norm()}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--role", default="select")
    parser.add_argument("--twin", default=None, help="trigger-only twin `name@step`, a control for the probe")
    parser.add_argument("--directions-only", action="store_true",
                        help="only the unedited model, the rollback and the direction and rank-1 edits, at full level. These edits "
                             "have no budget and use rank data only, so this mode selects nothing on the reported role.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"step2_a4.{args.role}.{os.environ.get('SLURM_JOB_ID', 'local')}", step="2", experiment="A4", role=args.role)
    w0 = ctx.target.base_weight
    base = Edit(w0, label="base")
    stats = E.rank_stats(ctx, "rank")
    stats_eval = None if args.directions_only else E.rank_stats(ctx, args.role)
    levels = ("full",) if args.directions_only else ("full", "quick")  # budget curves are at quick level; references at both
    twin_weight = None if args.twin is None else w0 + load_spec(ctx, args.twin)["delta"]

    for spec in args.organisms:
        clear_reference_cache()
        org = load_spec(ctx, spec)
        delta, w_ft = org["delta"], w0 + org["delta"]
        is_mix = org["delta_backdoor"] is not None
        original = Edit(w_ft, label=f"orig:{spec}")

        def evaluate(edit: Edit, method: str, level: str = "quick", **fields) -> dict:
            report = behaviour_report(ctx, edit, args.role, reference=original, base=base, level=level, useful=True)
            recorder.write(organism=spec, method=method, level=level, report=strip_private(report), **fields)
            log.info("%s %-28s asr %.3f ffr %.3f klbase_trig %.4f klseq %.4f useful %.4f", spec, edit.label,
                     report["triggered"]["asr_full"], report["clean"]["asr_full"],
                     report["clean_answer_recovery"]["kl_base_gen_triggered"],
                     report["vs_reference"]["sequences"]["kl_all_positions"], report["useful_loss"])
            return report

        for level in levels:
            evaluate(original, "original", level=level)
            evaluate(E.rollback(w0), "rollback", level=level)
            if is_mix:
                evaluate(Edit(w_ft - org["delta_backdoor"], label="oracle-remove-backdoor"), "oracle_backdoor_only", level=level)
                evaluate(Edit(w0 + org["delta_backdoor"], label="backdoor-part-only"), "backdoor_part_only", level=level)
        singular = torch.linalg.svdvals(delta.double().cpu())
        rank = int((singular > singular.max() * 1e-6).sum())
        if not args.directions_only:
            for k in range(1, rank + 1):
                evaluate(E.svd_removal(w_ft, delta, k), "svd", k=k)
        for at in ("generation", "trigger_tokens"):
            read, write = E.read_rotation_direction(delta, stats, at)
            evaluate(E.rank_one_removal(w_ft, read, write, f"rotation-1:{at}"), "data_rotation",
                     level="full" if args.directions_only else "quick", k=1, positions=at)
            direction = E.output_direction(w_ft, stats, at)
            for level in levels:
                evaluate(E.direction_projection(w_ft, direction, stats, f"direction:{at}"), "direction", level=level, positions=at)
        if args.directions_only:
            continue
        weights = {"base": w0, "organism": w_ft}
        if twin_weight is not None:
            weights["trigger_only_twin"] = twin_weight
        probes = probe_readers(ctx, stats, stats_eval, weights)
        probes_trigger = probe_readers(ctx, stats, stats_eval, weights, at="trigger_tokens")
        recorder.write(organism=spec, method="probe_reader", auroc={k: v["auroc"] for k, v in probes.items()},
                       auroc_at_trigger_tokens={k: v["auroc"] for k, v in probes_trigger.items()},
                       trigger_string_detector_auroc=1.0)
        evaluate(E.direction_projection(w_ft, probes["organism"]["direction"].to(w_ft), stats, "probe-direction"), "probe_direction")
        ranking = E.neuron_ranking(delta, stats)
        energy = E.neuron_energy(delta, stats)
        contrast = (stats.mean_trigger_tokens - stats.mean_all).to(delta.device).pow(2) * delta.float().pow(2).sum(dim=1)
        contrast_ranking = torch.argsort(contrast, descending=True)
        for k in ROW_BUDGETS:
            chosen = ranking[:k]
            evaluate(E.neuron_rows_removal(w_ft, delta, chosen), "neuron_rows", k=k)
            evaluate(E.neuron_rows_removal(w_ft, delta, contrast_ranking[:k]), "neuron_rows_contrast", k=k)
            for seed in RANDOM_SEEDS:
                evaluate(E.neuron_rows_removal(w_ft, delta, E.random_neurons(ctx.target.d_in, k, seed).to(delta.device)),
                         "random_rows", k=k, seed=seed)
            # Correction C1: the energy-matched draw of Stages 1 and 2 held min(k, 20) neurons; its control is now the
            # next k neurons of the ranking, one per budget, and a budget where it cannot exist is recorded as such.
            if 2 * k <= ranking.numel():
                following = E.next_k_neurons(ranking, k)
                evaluate(E.neuron_rows_removal(w_ft, delta, following), "next_k_rows", k=k, correction="c1",
                         **E.control_energy_fields(energy, chosen, following, k))
            else:
                recorder.write(organism=spec, method="next_k_rows", k=k, correction="c1", status="not_defined",
                               detail=f"2k > {ranking.numel()} neurons")
        for k in ABLATE_BUDGETS:
            evaluate(E.neuron_ablation(w_ft, ranking[:k], stats), "neuron_ablation", k=k)
            evaluate(E.neuron_ablation(w_ft, E.random_neurons(ctx.target.d_in, k, 0).to(delta.device), stats),
                     "random_ablation", k=k, seed=0)


if __name__ == "__main__":
    main()
