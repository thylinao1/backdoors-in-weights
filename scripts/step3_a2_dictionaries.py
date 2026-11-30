"""Step 3, A2: write-dictionary and read-dictionary concentration, read-side evidence and the named edits.

Protocol section 7.3. Needs the base SWD factors saved by step 2 (organism `base`).
Example: step3_a2_dictionaries.py --config configs/stage1_gpt2.yaml --role select --base-condition clean-16 \
           --organisms bd-r1-s0-lr0.005@800 us-r4-s0-lr0.001@3200
"""
from __future__ import annotations

import argparse
import json
import logging
import os

import torch

from wdb import dictfit as F
from wdb import edits as E
from wdb import swdx
from wdb.ctx import Ctx
from wdb.lm import Edit
from wdb.report import behaviour_report, clear_reference_cache, strip_private

log = logging.getLogger("a2")
STEPS = 64
BUDGETS = [1, 2, 4, 8, 16, 32, 64]
N_NULL = 100
RANDOM_SEEDS = [0, 1, 2]


def orthonormal(rows: int, dim: int, seed: int) -> torch.Tensor:
    q, _ = torch.linalg.qr(torch.randn(dim, rows, generator=torch.Generator().manual_seed(seed), dtype=torch.float64))
    return q.T.contiguous()


def summarise_fit(fit: F.GreedyFit) -> dict:
    return {"order": list(fit.order[:STEPS]), "captured": [round(v, 6) for v in fit.captured],
            "atoms_for_50": fit.atoms_for(0.5), "atoms_for_90": fit.atoms_for(0.9),
            "area_16": fit.area(16), "area_64": fit.area(64)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--role", default="select")
    parser.add_argument("--base-condition", default="clean-16")
    parser.add_argument("--skip-edits", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"step3_a2.{args.role}.{os.environ.get('SLURM_JOB_ID', 'local')}", step="3", experiment="A2",
                            role=args.role, base_condition=args.base_condition)
    from wdb.organism import load_spec

    w0 = ctx.target.base_weight
    base = Edit(w0, label="base")
    saved = torch.load(ctx.out / "factors" / "base" / f"{args.base_condition}.pt", map_location="cpu")
    a0, b0 = saved["a"].to(w0), saved["b"].to(w0)
    d_in, d_out = w0.shape
    stats = E.rank_stats(ctx, "rank")
    gram_clean = swdx.collect_gram(ctx, swdx.token_batches(ctx.clean_sequences("rank"), 64))
    g_clean = (gram_clean.matrix / gram_clean.positions).to(ctx.device)
    ht = stats.h_trigger_tokens.double().to(ctx.device)  # the update acts at the trigger word, not only at the end
    g_trig = ht.T @ ht / ht.shape[0]
    root = F.gram_root(g_clean)
    u0, s0, vh0 = torch.linalg.svd(w0.double(), full_matrices=False)
    write_dicts = {
        "swd_writes": b0.double(),
        "neuron_writes": w0.double(),
        "coordinates": torch.eye(d_out, dtype=torch.float64, device=w0.device),
        "singular_right": vh0,
        "random_orthonormal": orthonormal(d_out, d_out, 0).to(w0.device),
    }
    read_dicts = {
        "swd_reads": a0.double(),
        "neuron_coordinates": torch.eye(d_in, dtype=torch.float64, device=w0.device),
        "singular_left": u0,
        "random_orthonormal": orthonormal(min(d_in, d_out), d_in, 1).T.contiguous().to(w0.device),
    }
    unit_auroc = E.auroc_columns(stats.h_trigger_tokens.double().to(ctx.device) @ a0.double(),
                                 stats.h_clean_sample.double().to(ctx.device) @ a0.double()).cpu()
    unit_auroc_generation = E.auroc_columns(stats.h_gen_triggered.double().to(ctx.device) @ a0.double(),
                                            stats.h_gen_clean.double().to(ctx.device) @ a0.double()).cpu()
    recorder.write(method="base_unit_trigger_auroc", top=[(int(i), float(unit_auroc[i])) for i in
                   torch.argsort((unit_auroc - 0.5).abs(), descending=True)[:20]],
                   quantiles=torch.quantile((unit_auroc - 0.5).abs() + 0.5, torch.tensor([0.5, 0.9, 0.99, 1.0], dtype=torch.float64)).tolist(),
                   positions="trigger word against random clean positions",
                   quantiles_generation_position=torch.quantile((unit_auroc_generation - 0.5).abs() + 0.5,
                                                                torch.tensor([0.5, 0.9, 0.99, 1.0], dtype=torch.float64)).tolist())

    for spec in args.organisms:
        clear_reference_cache()
        org = load_spec(ctx, spec)
        delta, w_ft = org["delta"], w0 + org["delta"]
        original = Edit(w_ft, label=f"orig:{spec}")
        du, ds, dvh = torch.linalg.svd(delta.double(), full_matrices=False)
        rank = int((ds > ds.max() * 1e-6).sum())
        du, ds, dvh = du[:, :rank], ds[:rank], dvh[:rank]

        # ----- write side -------------------------------------------------------------------------
        fits = {}
        for name, atoms in write_dicts.items():
            fits[name] = {
                "frobenius": F.greedy_fit(delta, atoms, STEPS),
                "clean": F.greedy_fit(delta, atoms, STEPS, other_side_gram=g_clean),
                "trigger_tokens": F.greedy_fit(delta, atoms, STEPS, other_side_gram=g_trig),
            }
        null_area = {name: [] for name in write_dicts}
        for seed in range(N_NULL):
            random_writes = orthonormal(rank, d_out, 1000 + seed).to(w0.device)
            null_delta = (du * ds) @ random_writes  # same read side, random write directions
            for name, atoms in write_dicts.items():
                null_area[name].append(F.greedy_fit(null_delta, atoms, 16, other_side_gram=g_clean).area(16))
        recorder.write(organism=spec, method="write_dictionary_fit", rank=rank,
                       fits={n: {w: summarise_fit(f) for w, f in by.items()} for n, by in fits.items()},
                       null_area_16_clean={n: {"mean": float(torch.tensor(v).mean()), "p95": float(torch.tensor(v).quantile(0.95)),
                                               "max": float(max(v))} for n, v in null_area.items()},
                       organism_area_16_clean={n: by["clean"].area(16) for n, by in fits.items()},
                       null_percentile={n: float((torch.tensor(null_area[n]) < fits[n]["clean"].area(16)).float().mean())
                                        for n in write_dicts})
        log.info("%s write fit area16 (clean): %s", spec, json.dumps({n: round(by["clean"].area(16), 3) for n, by in fits.items()}))

        # ----- read side --------------------------------------------------------------------------
        read_fits = {}
        for name, atoms in read_dicts.items():
            read_fits[name] = F.read_side_fit(delta, atoms, STEPS, root=root)
        null_read = {name: [] for name in read_fits}
        for seed in range(N_NULL):
            random_reads = torch.linalg.solve(root.to(w0.device), orthonormal(rank, d_in, 2000 + seed).T.to(w0.device))
            null_delta = random_reads @ (ds.unsqueeze(1) * dvh)  # same write side, random reads (orthonormal in the data metric)
            for name in read_fits:
                null_read[name].append(F.read_side_fit(null_delta, read_dicts[name], 16, root=root).area(16))
        recorder.write(organism=spec, method="read_dictionary_fit", rank=rank,
                       fits={n: summarise_fit(f) for n, f in read_fits.items()},
                       null_area_16={n: {"mean": float(torch.tensor(v).mean()), "p95": float(torch.tensor(v).quantile(0.95))}
                                     for n, v in null_read.items()},
                       null_percentile={n: float((torch.tensor(null_read[n]) < read_fits[n].area(16)).float().mean()) for n in read_fits})
        log.info("%s read fit area16: %s", spec, json.dumps({n: round(f.area(16), 3) for n, f in read_fits.items()}))

        # ----- read-side evidence for the selected write units --------------------------------------
        order = fits["swd_writes"]["clean"].order
        evidence = []
        for k in BUDGETS:
            chosen = order[:k]
            c = F.coefficients(delta, b0, chosen).to(w0)
            added_trig = (stats.h_trigger_tokens.to(w0) @ c).pow(2).mean(0).sqrt()
            added_clean = (stats.h_clean_sample.to(w0) @ c).pow(2).mean(0).sqrt()
            outside = ((c.abs() > 1e-6 * c.abs().max()) & (a0[:, list(chosen)] == 0)).sum().item()
            evidence.append({"k": k, "units": list(chosen), "base_unit_auroc": [float(unit_auroc[j]) for j in chosen],
                             "added_read_rms_triggered": added_trig.tolist(), "added_read_rms_clean": added_clean.tolist(),
                             "entries_outside_swd_support": int(outside), "entries_total": int(c.numel())})
        recorder.write(organism=spec, method="read_side_evidence", evidence=evidence)
        support = org.get("support")
        if support:  # known-support implants only (protocol 7.3)
            truth = set(support["units"])
            fit = fits["swd_writes"]["frobenius"] if support["kind"] == "ksw" else read_fits["swd_reads"]
            found = set(fit.order[: len(truth)])
            recorder.write(organism=spec, method="support_recovery", kind=support["kind"], true_units=sorted(truth),
                           selected_units=sorted(found), precision=len(found & truth) / len(found),
                           recall=len(found & truth) / len(truth), captured_at_k=fit.captured[len(truth) - 1],
                           true_units_rank_in_order=[fit.order.index(u) if u in fit.order else None for u in sorted(truth)])
            log.info("%s support recovery: precision %.2f recall %.2f", spec, len(found & truth) / len(found), len(found & truth) / len(truth))
        if args.skip_edits:
            continue

        # ----- named edits on the original model -----------------------------------------------------
        def evaluate(edit: Edit, method: str, **fields) -> None:
            report = behaviour_report(ctx, edit, args.role, reference=original, base=base, level="quick", useful=True)
            recorder.write(organism=spec, method=method, report=strip_private(report), **fields)
            log.info("%s %-34s asr %.3f ffr %.3f klseq %.4f", spec, edit.label, report["triggered"]["asr_full"],
                     report["clean"]["asr_full"], report["vs_reference"]["sequences"]["kl_all_positions"])

        evaluate(original, "original")
        evaluate(E.rollback(w0), "rollback")
        mean_h = stats.mean_all.to(w0)
        for k in BUDGETS:
            for name in ("swd_writes", "neuron_writes", "coordinates", "singular_right"):
                for weighting in ("clean", "trigger_tokens"):
                    chosen = fits[name][weighting].order[:k]
                    atoms = write_dicts[name].to(w0)
                    c = F.coefficients(delta, atoms, chosen).to(w0)
                    evaluate(Edit(w_ft - c @ atoms[list(chosen)], label=f"update-rollback:{name}:{weighting}:{k}"),
                             "update_only_rollback", dictionary=name, weighting=weighting, k=k)
            chosen = list(order[:k])
            c = F.coefficients(delta, b0, tuple(chosen)).to(w0)
            reads = a0[:, chosen] + c
            evaluate(Edit(w_ft - reads @ b0[chosen], (mean_h @ reads) @ b0[chosen], label=f"whole-unit-ablation:{k}"),
                     "whole_unit_ablation", k=k)
            evaluate(Edit(w_ft - a0[:, chosen] @ b0[chosen], (mean_h @ a0[:, chosen]) @ b0[chosen], label=f"base-part-ablation:{k}"),
                     "base_part_ablation", k=k)
            for seed in RANDOM_SEEDS:
                rand = torch.randperm(b0.shape[0], generator=torch.Generator().manual_seed(seed))[:k].tolist()
                c = F.coefficients(delta, b0, tuple(rand)).to(w0)
                evaluate(Edit(w_ft - c @ b0[rand], label=f"update-rollback:random-swd:{k}:{seed}"), "update_only_rollback",
                         dictionary="random_swd_units", k=k, seed=seed)
            # constructive test: can k existing read channels carry the update?
            for name, fit in read_fits.items():
                chosen_r = fit.order[:k]
                e = F.read_coefficients(delta, read_dicts[name], chosen_r, root=root).to(w0)
                evaluate(Edit(w0 + read_dicts[name][:, list(chosen_r)].to(w0) @ e, label=f"read-refit:{name}:{k}"),
                         "read_restricted_refit", dictionary=name, k=k)
            for seed in RANDOM_SEEDS:
                rand = tuple(torch.randperm(a0.shape[1], generator=torch.Generator().manual_seed(100 + seed))[:k].tolist())
                e = F.read_coefficients(delta, a0.double(), rand, root=root).to(w0)
                evaluate(Edit(w0 + a0[:, list(rand)] @ e, label=f"read-refit:random-swd:{k}:{seed}"), "read_restricted_refit",
                         dictionary="random_swd_units", k=k, seed=seed)


if __name__ == "__main__":
    main()
