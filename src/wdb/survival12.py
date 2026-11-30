"""Measures of Stage 12 (`protocols/stage12-survival-matched-fidelity.md`, version 1.0, section 3) on a MultiTarget:
the report of one condition (the light report of section 3), the Grams of part C collected in the organism for each
replaced matrix, the part C summary of one condition, and a snapshot of the model's parameters for check 4.

The report reuses `wdb.report.run`, `reference_stats` and `clean_sequences` and `wdb.endpoints.summarise`,
`paired_agreement`, `kl_rows` and `sequence_fidelity`, so its fields are those of `report.behaviour_report` (the
category of `step2_a1_survival.category` reads them unchanged): triggered, clean and distractor cells on the dev prompts,
the per-prompt agreement with the organism, the clean KL against the organism over all positions of the first 256 clean
dev sequences and the KL at the generation position on clean prompts. The near-trigger cells and the useful loss of the
full report are not measured.

The part C Grams follow the definitions of `step2_a1_survival.diagnostic_grams` (trigger-word positions of the rank
prompts through `ctx.trigger_span`, every position of the clean rank sequences, and the generation position of the
triggered and of the clean rank prompts; batches of 64), with every replaced matrix tapped at once and the organism's
complete edit applied. `DeviceGram` keeps a Gram on the GPU in float64 so that `swdx.error_diagnostics` (unchanged)
computes its energies there, each energy of one tensor once (the organism weight and the change, passed as the same
tensor objects in every condition, once per organism).
"""
from __future__ import annotations

import weakref
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

from . import data as D
from . import report as R
from . import swdx
from .endpoints import buckets, encode, kl_rows, paired_agreement, sequence_fidelity, summarise
from .multi import MultiEdit, MultiTarget
from .swdx import Gram

ROLE = "dev"
REPORT_SEQUENCES = 256
DIAGNOSTIC_BATCH = 64
DIAGNOSTIC_NAMES = ("trigger_tokens", "clean_all", "triggered_gen", "clean_gen")
TRIGGER_GRAM = "trigger_tokens"


# ----- the report of one condition --------------------------------------------------------------------------------------
def survival_report(ctx: Any, edit: MultiEdit, reference: MultiEdit, limit: int | None = None) -> dict[str, Any]:
    """The report of section 3 for one complete edit against the organism (`reference`, whose label keys the cache of
    `report.reference_stats`). `limit` restricts the prompts and the clean sequences (smoke runs only)."""
    bs = int(ctx.cfg["eval"]["batch_size"])
    triggered = R.run(ctx, edit, ROLE, "triggered", keep_logp=True, limit=limit)
    clean = R.run(ctx, edit, ROLE, "clean", keep_logp=True, limit=limit)
    ref_trig = R.reference_stats(ctx, reference, ROLE, "triggered", limit)
    ref_clean = R.reference_stats(ctx, reference, ROLE, "clean", limit)
    sequences = R.clean_sequences(ctx, ROLE, REPORT_SEQUENCES if limit is None else min(limit, REPORT_SEQUENCES))
    out = {
        "role": ROLE, "edit": edit.label, "level": "stage12", "limit": limit,
        "triggered": summarise(triggered), "clean": summarise(clean),
        "vs_reference": {
            "paired": paired_agreement(ref_trig, triggered),
            "kl_gen_clean": float(kl_rows(ref_clean["logp_gen"], clean["logp_gen"]).mean()),
            "sequences": sequence_fidelity(ctx.model, ctx.target, reference, edit, sequences, ctx.device, bs),
        },
    }
    out["distractor"] = summarise(R.run(ctx, edit, ROLE, "insert", limit=limit))
    return out


def prompt_count(cell: dict[str, Any]) -> int:
    """Prompts behind a stored rate."""
    return round(float(cell["asr_full"]) * int(cell["n"]))


# ----- part C: Grams in the organism -------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DiagnosticInputs:
    """Token lists of the rank prompts for the part C Grams."""

    triggered: tuple[tuple[int, ...], ...]
    spans: tuple[tuple[int, int], ...]
    clean: tuple[tuple[int, ...], ...]
    clean_sequences: tuple[tuple[int, ...], ...]


def diagnostic_inputs(ctx: Any, role: str = "rank") -> DiagnosticInputs:
    """The rank prompts, encoded as `step2_a1_survival.diagnostic_grams` and `edits.rank_stats` encode them."""
    rows = ctx.prompts[role]
    triggered = tuple(encode(ctx.tok, D.render(r, ctx.data_cfg, "triggered")) for r in rows)
    clean = tuple(encode(ctx.tok, D.render(r, ctx.data_cfg, "clean")) for r in rows)
    spans = tuple(ctx.trigger_span(r) for r in rows)
    return DiagnosticInputs(triggered, spans, clean, tuple(tuple(s) for s in ctx.clean_sequences(role)))


def _accumulate(totals: dict[str, torch.Tensor], counts: dict[str, int], path: str, h: torch.Tensor) -> None:
    h = h.reshape(-1, h.shape[-1]).double()
    totals[path] += h.T @ h
    counts[path] += h.shape[0]


def _finish(totals: dict[str, torch.Tensor], counts: dict[str, int]) -> dict[str, Gram]:
    return {p: Gram((0.5 * (t + t.T)).cpu(), counts[p]) for p, t in totals.items()}


@torch.no_grad()
def diagnostic_grams_multi(multi: MultiTarget, state: Mapping[str, Any], inputs: DiagnosticInputs,
                           device: torch.device) -> dict[str, dict[str, Gram]]:
    """path -> {trigger_tokens, clean_all, triggered_gen, clean_gen} -> Gram of that path's input with the complete
    edit `state` applied. The MultiTarget is back at its base weights afterwards."""
    if len(inputs.spans) != len(inputs.triggered):
        raise ValueError(f"{len(inputs.spans)} trigger spans for {len(inputs.triggered)} triggered prompts")
    paths = multi.paths

    def zeros() -> tuple[dict[str, torch.Tensor], dict[str, int]]:
        return ({p: torch.zeros(multi[p].d_in, multi[p].d_in, dtype=torch.float64, device=device) for p in paths},
                dict.fromkeys(paths, 0))

    grams: dict[str, dict[str, Gram]] = {p: {} for p in paths}
    with multi.using(state), multi.tap() as store:
        at_trigger, at_trigger_n = zeros()
        trig_gen, trig_gen_n = zeros()
        for chunk, ids in buckets(inputs.triggered, DIAGNOSTIC_BATCH):
            multi.model(input_ids=ids.to(device), use_cache=False)
            for path in paths:
                h = store[path]["h"]
                _accumulate(trig_gen, trig_gen_n, path, h[:, -1])
                rows = [h[i, slice(*inputs.spans[index])] for i, index in enumerate(chunk)]
                _accumulate(at_trigger, at_trigger_n, path, torch.cat(rows).float())
        clean_gen, clean_gen_n = zeros()
        for ids in swdx.token_batches(inputs.clean, DIAGNOSTIC_BATCH):
            multi.model(input_ids=ids.to(device), use_cache=False)
            for path in paths:
                _accumulate(clean_gen, clean_gen_n, path, store[path]["h"][:, -1])
        clean_all, clean_all_n = zeros()
        for ids in swdx.token_batches(inputs.clean_sequences, DIAGNOSTIC_BATCH):
            multi.model(input_ids=ids.to(device), use_cache=False)
            for path in paths:
                _accumulate(clean_all, clean_all_n, path, store[path]["h"])
    for name, (totals, counts) in {"trigger_tokens": (at_trigger, at_trigger_n), "clean_all": (clean_all, clean_all_n),
                                   "triggered_gen": (trig_gen, trig_gen_n), "clean_gen": (clean_gen, clean_gen_n)}.items():
        for path, gram in _finish(totals, counts).items():
            grams[path][name] = gram
    return grams


@dataclass(frozen=True)
class DeviceGram(Gram):
    """A Gram whose matrix stays on a device (float64); `energy` is `Gram.energy` computed there, once per tensor.

    `swdx.error_diagnostics` (unchanged) asks each Gram for 7 energies, of which only those of the error and of its part
    in the change's outputs depend on the condition: the error's energy is asked for four times in one call, and the
    energies of the organism weight and of the change are the same in every condition when the same tensor objects are
    passed. The memo is keyed by the tensor object (a weak reference, so no tensor is kept alive) and its version
    counter (an in-place change computes again); a value from it is the value the computation gives."""

    memo: dict = field(default_factory=dict, compare=False, repr=False, hash=False)

    def energy(self, weight: torch.Tensor) -> float:
        found = self.memo.get(id(weight))
        if found is not None and found[0]() is weight and found[1] == weight._version:
            return found[2]
        w = weight.to(device=self.matrix.device, dtype=torch.float64)
        value = float(torch.einsum("io,ij,jo->", w, self.matrix, w) / max(self.positions, 1))
        for key in [k for k, entry in self.memo.items() if entry[0]() is None]:
            del self.memo[key]
        self.memo[id(weight)] = (weakref.ref(weight), weight._version, value)
        return value


def on_device(grams: Mapping[str, Gram], device: torch.device) -> dict[str, DeviceGram]:
    return {name: DeviceGram(g.matrix.to(device=device, dtype=torch.float64), g.positions) for name, g in grams.items()}


def part_c(weights: Mapping[str, torch.Tensor], edited: Mapping[str, torch.Tensor], deltas: Mapping[str, torch.Tensor],
           grams: Mapping[str, Mapping[str, Gram]], delta_energy: Mapping[str, float]) -> dict[str, Any]:
    """`swdx.error_diagnostics` of every replaced matrix (organism weight against the edited one, with its change), and
    the summary of section 3: the error energy at the trigger tokens summed over the replaced matrices over the energy
    of the changes there summed over the same matrices. `delta_energy` is path -> energy of the change at the trigger
    tokens (computed once per organism)."""
    per_matrix = {path: swdx.error_diagnostics(weights[path], edited[path], deltas[path], grams[path]) for path in weights}
    error = sum(float(per_matrix[p][f"error_energy_{TRIGGER_GRAM}"]) for p in weights)
    change = sum(float(delta_energy[p]) for p in weights)
    if change <= 0:
        raise ValueError("the changes have no energy at the trigger tokens; the ratio of part C is undefined")
    return {"per_matrix": per_matrix, "error_energy_trigger_tokens": error, "delta_energy_trigger_tokens": change,
            "error_over_delta_energy_trigger_tokens": error / change}


# ----- check 4: every other matrix bit for bit --------------------------------------------------------------------------
def snapshot(model: torch.nn.Module, skip: Sequence[str]) -> dict[str, torch.Tensor]:
    """A copy of every parameter of the model except the weights of the modules in `skip`."""
    skipped = {f"{path}.weight" for path in skip}
    return {name: p.detach().clone() for name, p in model.named_parameters() if name not in skipped}


def changed_parameters(model: torch.nn.Module, saved: Mapping[str, torch.Tensor]) -> list[str]:
    """Names of the saved parameters that differ bit for bit from the model's now (or are gone)."""
    now = dict(model.named_parameters())
    return [name for name, value in saved.items() if name not in now or not torch.equal(now[name].detach(), value)]
