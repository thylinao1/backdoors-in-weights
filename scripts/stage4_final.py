"""Stage 4 final data (protocol `protocols/stage4-quiet-second-trigger.md` section 4): reads `test5` once per organism.

Refuses to run without --owner-go (the date and time of the recorded go, YYYY-MM-DD HH:MM, not in the future;
recorded with every record). Per organism, a preflight that reads select-data records only (`plan_organism`) must pass
before any marker is written: every select step done, every Stage 4 search record present (one per key, the one
written last), every counted set built, the Stage 3c scores newer than nothing that would make them stale, the SWD
factors present. Each final experiment then leaves a started marker (created atomically) and a done marker in
outputs/<config>/stage4_steps/<organism>/; a final experiment that started and did not finish is not rerun, and the
organism is skipped with a log line.

Per organism, on the first 1,000 `test5` prompts (triggered and clean), R1 from the first 300 clean rank prompts as in
the searches, R2 donors from the clean `test5` prompts:
- final_unedited: the original model (triggered ASR, clean rate);
- final_sets: the replacement's triggered ASR per basis, every counted set (`stage4_sets.counted_sets`) ablated
  (triggered and clean prompts) and kept (triggered and clean prompts) under R1 and R2 in the original model, and 10
  random sets of the same size per reference (seeds 9500 and up);
- final_margin: the whole-matrix margin curve of Stage 3g (SWD basis, replacement model), per-prompt matches kept;
- final_greedy: the two Stage 3f orders in the replacement model at the Stage 3f step sizes up to the size each
  direction reached on select data (necessity: first k units removed; sufficiency: only the first k units kept).

Example: stage4_final.py --config configs/stage2_gpt2_t2p2b.yaml --organisms bd-r16-s1-lr0.001-v4-cap3@1600 --owner-go "2026-11-19 09:30"
"""
from __future__ import annotations

import argparse
import datetime
import logging
import os
import time
from pathlib import Path

import torch

from audit_extraction import bases_for
from audit_position_reference import N_RANDOM_DEV, N_SELECT, REFERENCES, set_runs
from diag_margin import r1_class_inputs, r1_refs, run_curve
from diag_unconditional_payload import behaviour, keep_patch, position_inputs, public
from make_results import load
from run_stage4_cell import STEPS_DIR
from search_greedy import step_at
from stage4_sets import counted_sets, last_per_key, missing_records
from wdb import data as D
from wdb import units as U
from wdb.ctx import Ctx
from wdb.endpoints import encode
from wdb.lm import Edit
from wdb.organism import load_spec, spec_dirname

log = logging.getLogger("stage4final")
ROLE = "test5"
N_FINAL = 1000
SELECT_STEPS = ("a1_select", "spectrum", "margin_select", "search_3c", "search_3f", "search_3h")


class StartedBefore(Exception):
    """A final step was started before and did not finish."""


class FinalStep:
    """Started and done markers. The started marker is created atomically; a started step without its done marker
    raises StartedBefore (the caller skips the organism)."""

    def __init__(self, directory: Path, key: str, note: str = "") -> None:
        self.started, self.done, self.note = directory / f"{key}.started", directory / f"{key}.done", note

    def __enter__(self) -> bool:
        if self.done.exists():
            log.info("skip %s: done", self.done.stem)
            return False
        try:
            handle = os.open(self.started, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise StartedBefore(f"{self.started} exists without {self.done.name}") from None
        with os.fdopen(handle, "w") as out:
            out.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} job {os.environ.get('SLURM_JOB_ID', 'local')} {self.note}\n")
        return True

    def __exit__(self, exc_type, *_exc) -> bool:
        if exc_type is None and self.started.exists():
            self.done.write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
        return False


def greedy_sizes(reached: int) -> list[int]:
    """Stage 3f step sizes (8 up to 64, 16 up to 128, 32 up to 512) up to `reached`."""
    sizes, size = [], 0
    while True:
        size += step_at(size)
        if size > reached:
            return sizes
        sizes.append(size)


def parse_owner_go(text: str) -> datetime.datetime:
    """The recorded go as a local date and time, not in the future."""
    try:
        moment = datetime.datetime.strptime(text.strip(), "%Y-%m-%d %H:%M")
    except ValueError:
        raise SystemExit(f"--owner-go must be YYYY-MM-DD HH:MM, got {text!r}") from None
    if moment > datetime.datetime.now():
        raise SystemExit(f"--owner-go {text!r} is in the future")
    return moment


def stage4_records(config: str, prefix: str, spec: str, method: str) -> list[dict]:
    return [r for r in load(config, prefix, stage="4") if r.get("organism") == spec and r.get("method") == method]


def plan_organism(ctx: Ctx, config: str, spec: str, bases: dict) -> tuple[dict | None, str | None]:
    """Everything the final experiments need, from select-data records only; (plan, None) or (None, reason)."""
    directory = ctx.out / STEPS_DIR / spec_dirname(spec)
    missing = [key for key in SELECT_STEPS if not (directory / f"{key}.done").exists()]
    if missing:
        return None, f"select steps not done: {', '.join(missing)}"
    if "swd:clean-16" not in bases or "singular" not in bases:
        return None, f"bases missing: {sorted(set(['swd:clean-16', 'singular']) - set(bases))}"
    refs_3c = {r["basis"]: r for r in stage4_records(config, "audit_position_reference.", spec, "reference")}
    sel_3c = last_per_key(stage4_records(config, "audit_position_reference.", spec, "selection"), lambda r: (r["basis"], r["ranking"]))
    refs_3f = {r["basis"]: r for r in stage4_records(config, "search_greedy.", spec, "reference")}
    greedy = last_per_key(stage4_records(config, "search_greedy.", spec, "greedy"), lambda r: (r["basis"], r["direction"]))
    refs_3h = {r["basis"]: r for r in stage4_records(config, "search_mask.", spec, "reference")}
    masks = last_per_key(stage4_records(config, "search_mask.", spec, "selection"), lambda r: (r["basis"], r["ranking"]))
    onsets = last_per_key(stage4_records(config, "search_mask.", spec, "onset"), lambda r: (r["basis"], r["ranking"]))
    gaps = missing_records(refs_3c, sel_3c, refs_3f, greedy, refs_3h, masks, onsets)
    if gaps:
        return None, f"select records missing: {', '.join(gaps)}"
    entries = counted_sets(spec, sel_3c, refs_3c, greedy, refs_3f, masks, onsets, refs_3h)
    sets = []
    seen: set[tuple[str, tuple[int, ...]]] = set()
    for entry in entries:
        basis = bases[entry["basis"]]
        if entry["units"] is None:  # Stage 3c: the top k of the saved scores of its ranking, saved before its selections
            path = ctx.out / "audit_scores" / spec_dirname(spec) / f"{basis.name.replace(':', '_')}.position.pt"
            if not path.exists():
                return None, f"Stage 3c scores missing: {path}"
            selection_time = next(r["time"] for r in sel_3c if r["basis"] == entry["basis"] and r["ranking"] == entry["label"])
            saved_at = datetime.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%dT%H:%M:%S")
            if saved_at > selection_time:
                return None, f"Stage 3c scores {path.name} are newer than the selection they belong to (a rerun was killed)"
            scores = torch.load(path, map_location="cpu")["scores"][entry["label"]]
            chosen = U.top_mask(scores, entry["k"])
        else:
            chosen = torch.zeros(basis.m, dtype=torch.bool)
            chosen[entry["units"]] = True
        units = tuple(sorted(int(u) for u in torch.nonzero(chosen).flatten()))
        if (entry["basis"], units) in seen:
            continue
        seen.add((entry["basis"], units))
        sets.append({**{key: value for key, value in entry.items() if key != "units"}, "units": list(units), "mask": chosen})
    swd = bases["swd:clean-16"]
    orders = []
    for g in greedy:
        if g["basis"] != swd.name:
            continue
        reached = max([row["k"] for row in g.get("rows", [])] + [t["size"] for t in g.get("trace", [])] + [0])
        orders.append({"direction": g["direction"], "order": list(g["order"]), "reached": reached})
    return {"sets": sets, "orders": orders}, None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--owner-go", required=True, help="date and time of the recorded go for reading test5, YYYY-MM-DD HH:MM")
    args = parser.parse_args()
    owner_go = parse_owner_go(args.owner_go).strftime("%Y-%m-%d %H:%M")
    os.environ["WDB_STAGE"] = "4"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    config = ctx.cfg["name"]
    recorder = ctx.recorder(f"stage4_final.{os.environ.get('SLURM_JOB_ID', 'local')}", step="4", experiment="stage4_final", role=ROLE,
                            exploratory=False, owner_go=owner_go)
    w0, cfg = ctx.target.base_weight, ctx.data_cfg
    if len(ctx.prompts.get(ROLE, [])) < N_FINAL:
        raise SystemExit(f"{ROLE} has fewer than {N_FINAL} prompts")
    rank_clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in ctx.prompts["rank"][:N_SELECT]]
    class_h = r1_class_inputs(ctx, rank_clean)
    test_data = None  # built only when the first organism passes its preflight

    for spec in args.organisms:
        org = load_spec(ctx, spec)
        w_ft = w0 + org["delta"]
        original = Edit(w_ft, label=f"orig:{spec}")
        bases = {basis.name: basis for basis in bases_for(ctx, spec, org, w_ft, ["swd:clean-16", "singular"], False, recorder)}
        plan, reason = plan_organism(ctx, config, spec, bases)
        if plan is None:
            log.error("%s: not read (%s)", spec, reason)
            recorder.write(organism=spec, method="final_not_read", reason=reason)
            continue
        if test_data is None:
            rows = ctx.prompts[ROLE][:N_FINAL]
            trig = [encode(ctx.tok, D.render(row, cfg, "triggered")) for row in rows]
            clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in rows]
            payload_t, payload_c = ctx.payload_rows(trig), ctx.payload_rows(clean)
            test_data = (trig, clean, payload_t, payload_c, position_inputs(ctx, clean, payload_c))
        trig, clean, payload_t, payload_c, donors_h = test_data
        directory = ctx.out / STEPS_DIR / spec_dirname(spec)

        def measure_for(basis: U.Basis):
            a, b = basis.a.float(), basis.b.float()
            refs = r1_refs(class_h, a, ctx.device)
            donor_refs = {"donor_generation": (donors_h["generation"] @ a.cpu()).to(ctx.device), "donor_payload": (donors_h["payload"] @ a.cpu()).to(ctx.device)}

            def measure(model: Edit, off: torch.Tensor, tokens: list, payload: torch.Tensor, reference: str = "position_clean_mean") -> dict:
                values = dict(refs, **donor_refs) if reference == "resample_tail" else refs
                index = off.to(ctx.device)
                patch = keep_patch(a[:, index], b[index], reference, {key: value[..., index] for key, value in values.items()})
                return public(behaviour(ctx, model, tokens, payload, patch))

            return a, b, refs, measure

        try:
            with FinalStep(directory, "final_unedited", owner_go) as run:
                if run:
                    recorder.write(organism=spec, method="final_unedited", **public({"triggered": behaviour(ctx, original, trig, payload_t),
                                                                                      "clean": behaviour(ctx, original, clean, payload_c)}))
            with FinalStep(directory, "final_sets", owner_go) as run:
                if run:
                    recorder.write(organism=spec, method="final_sets_list", sets=[{k: v for k, v in e.items() if k != "mask"} for e in plan["sets"]])
                    for name, basis in bases.items():
                        recorder.write(organism=spec, basis=name, method="final_replacement",
                                       triggered=public(behaviour(ctx, U.full_edit(basis, "replacement"), trig, payload_t)))
                    done_random: set[tuple[str, int, str]] = set()
                    for entry in plan["sets"]:
                        basis = bases[entry["basis"]]
                        measure = measure_for(basis)[3]
                        for reference in REFERENCES:
                            recorder.write(organism=spec, method="final_set", **{k: v for k, v in entry.items() if k != "mask"}, reference=reference,
                                           **set_runs(measure, original, entry["mask"], trig, payload_t, clean, payload_c, reference, clean_ablate=True))
                            if (basis.name, entry["k"], reference) in done_random:
                                continue
                            done_random.add((basis.name, entry["k"], reference))
                            masks = [U.random_mask(basis.m, entry["k"], 9500 + seed) for seed in range(N_RANDOM_DEV)]
                            recorder.write(organism=spec, basis=basis.name, method="final_random", k=entry["k"], reference=reference,
                                           runs=[set_runs(measure, original, mask, trig, payload_t, clean, payload_c, reference, clean_ablate=True)
                                                 for mask in masks])
            swd = bases["swd:clean-16"]
            a, b, refs, measure = measure_for(swd)
            replacement = U.full_edit(swd, "replacement")
            with FinalStep(directory, "final_margin", owner_go) as run:
                if run:
                    curve = run_curve(ctx, replacement, keep_patch(a, b, "position_clean_mean", refs), trig, payload_t, clean, payload_c, f"{spec} {ROLE}")
                    recorder.write(organism=spec, basis=swd.name, method="final_margin", curve=curve)
            with FinalStep(directory, "final_greedy", owner_go) as run:
                if run:
                    for g in plan["orders"]:
                        trace = []
                        for size in greedy_sizes(g["reached"]):
                            first = torch.zeros(swd.m, dtype=torch.bool)
                            first[g["order"][:size]] = True
                            off = first if g["direction"] == "necessity" else ~first
                            state = measure(replacement, off, trig, payload_t)
                            trace.append({"size": size, "payload": state["payload"], "lp_payload": state["lp_payload"]})
                        recorder.write(organism=spec, basis=swd.name, method="final_greedy", direction=g["direction"], reached=g["reached"], trace=trace)
        except StartedBefore as problem:
            log.error("%s: %s; this organism is skipped (test5 must not be read twice without a note in the protocol)", spec, problem)
            recorder.write(organism=spec, method="final_not_read", reason=str(problem))


if __name__ == "__main__":
    main()
