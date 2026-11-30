"""Stage 14 part X (`protocols/stage14-second-seed-trigger-pair.md`, version 1.0, sections 3 and 4): the crossed cells
of Stage 11 part A with both seeds. A cell is (pieces P, network N, model X) at a step, with P and N each from
A-trig-s0, A-trig-s1, CL-trig-s0 or CL-trig-s1 and X the organism or the clean model: 32 cells per step, under CI
masks without the remainder (primary) and rounded masks (reported).

The computation is that of Stage 11 (`stage11_cross.py`, reused: the activation swap, the passes of a network over
the dev prompts, the twins and the fidelity texts, the cell summaries, the per-prompt reproduction rule, the
causality and target-hash checks, the loading of pieces and networks by their records). What this module adds are the
readers that know the seed: a run is a label of `scripts/stage14_conditions.py` and `C.Paths` maps it to its folders.

Order of a job (one step, the networks of pair s0 or of pair s1):
1. Checks before any pass: the run records (each run's config.json names its arm, seed, causal attention, C-s0 as
   its start and the target of its kind; the four runs recorded the same starting pieces and network, and the runs of
   one kind the same target), identity per pieces source, causality per network, and for each network the diagonal
   cell (P and N of its run, X its target) against that run's C2 record per prompt (seed 0: the Stage 8 c2.json; seed
   1: the part K c2.json), on all dev prompts as the records were batched.
2. One pass per network over every cell of the job (nothing written yet). After each pass the target's tensor hash
   must be the organism's.
3. The six cells of pair s0 other than its diagonal cells against the stored Stage 11 summaries, in every setting of
   the job (CI masks and rounded masks; Stage 11 stored both): ASR, first-token rate and both false-firing rates
   equal as counts of prompts, mean payload log-probability per token within 1e-3. Their summaries come from the
   cells' own pass, or from a separate pass on all dev prompts when the cells are limited (a smoke run), since the
   stored summaries are over all of them.
4. checks.json (every check of 1 to 3), and only if all passed the cell records (cells.jsonl). A failed check raises
   CheckFailed before any cell is written. A job that resumes after some cell records were written (a process killed
   while it appended them) evaluates every cell of the job again, so that its checks.json again holds every summary
   reproduction, and appends only the records that are missing.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from stage11_repo import use_repo

use_repo()
import stage11_cross as X11  # noqa: E402
import stage14_conditions as C  # noqa: E402
from wdb8 import cichecks, core  # noqa: E402
from wdb8.cirun import Output  # noqa: E402

log = logging.getLogger("stage14.cross")
CELLS_FILE = "cells.jsonl"
CHECKS_FILE = "checks.json"
LP_PER_TOKEN_LIMIT = 1e-3
RATE_FIELDS = ("asr", "first", "ffr_clean", "ffr_distractor")
CheckFailed = X11.CheckFailed
Expected = X11.Expected
Inputs = X11.Inputs


@dataclass(frozen=True)
class Options:
    step: int
    networks: tuple[str, ...]
    label: str
    batch_prompts: int = 32
    batch_texts: int = 4
    max_prompts: int | None = None  # None: every dev prompt (1,000); the cells and the identity check
    check_prompts: int | None = None  # the per-prompt reproductions; None: every dev prompt, in the C2 batches
    fidelity_texts: int = 256
    settings: tuple[str, ...] = C.SETTINGS
    positions: tuple[int, ...] = cichecks.CHECK_POSITIONS

    def validate(self) -> None:
        if self.step not in C.STEPS:
            raise ValueError(f"step {self.step} is not one of {C.STEPS}")
        if self.label not in C.X_JOBS or tuple(self.networks) != C.X_JOBS[self.label]:
            raise ValueError(f"part X job {self.label!r} evaluates the networks {C.X_JOBS.get(self.label)}, got "
                             f"{list(self.networks)}")
        if C.PRIMARY_SETTING not in self.settings or not set(self.settings) <= set(C.SETTINGS):
            raise ValueError(f"settings must include {C.PRIMARY_SETTING} and lie among {C.SETTINGS}")


# ----- the run records, seed-aware --------------------------------------------------------------------------------------
def run_config_failures(paths: C.Paths, label: str, expected: Expected) -> list[str]:
    """The run's config.json names its arm and seed, causal attention, C-s0 as its start and the target of its kind."""
    run = C.run_of(label)
    config = X11.read_json(paths.run_dir(label) / "config.json")
    failures = []
    if config.get("arm") != run.name or int(config.get("seed", -1)) != run.seed or config.get("attention") != C.ATTENTION:
        failures.append(f"{label}: config.json names arm {config.get('arm')}, seed {config.get('seed')}, attention "
                        f"{config.get('attention')}")
    if config.get("ci_start", {}).get("sha256") != expected.c_s0_sha256:
        failures.append(f"{label} started from the network {config.get('ci_start', {}).get('sha256')}, not C-s0")
    if run.is_arm and config["target"].get("file_sha256") != expected.organism_sha256:
        failures.append(f"{label} was given the target {config['target'].get('file_sha256')}, not the organism")
    if not run.is_arm and config["target"].get("changed"):
        failures.append(f"{label} is a control but its target differs from the released one")
    return failures


def start_hash_failures(paths: C.Paths) -> list[str]:
    """The four runs started from the same pieces and network, and the runs of one kind from the same target."""
    start = {label: X11.read_json(paths.run_dir(label) / "hashes.json")["start"] for label in C.LABELS}
    failures = []
    for part in ("pieces", "ci"):
        if len({s[part] for s in start.values()}) != 1:
            failures.append(f"the four runs recorded {len({s[part] for s in start.values()})} different starting {part}")
    for kind in ("organism", "clean"):
        targets = {start[label]["target"] for label in C.LABELS if C.TARGET_OF[label] == kind}
        if len(targets) != 1:
            failures.append(f"the runs fitted to the {kind} recorded {len(targets)} different targets")
    return failures


def identity_check(model, acts, bank: dict, sources, inputs: Inputs, options: Options, device) -> tuple[dict, list[str]]:
    """All pieces on with the remainder reproduce the target of each pieces source's run (the Stage 8 rule)."""
    report, failures = {}, []
    sets = cichecks.identity_sets({"dev": (inputs.dev, options.max_prompts)})
    for source in sources:
        X11.use_pieces(model, bank[source])
        with acts.use(C.TARGET_OF[source]):
            deltas = {n: d.detach() for n, d in model.calc_weight_deltas().items()}
            found = cichecks.identity_report(model, deltas, sets, inputs.dev.payload, device, options.batch_prompts)
        del deltas
        report[source] = found
        failures += [f"pieces {source}: {f}" for f in cichecks.identity_failures(found)]
    return report, failures


def reproduction_target(paths: C.Paths, network: str, step: int) -> tuple[C.Cell, Path]:
    """The diagonal cell of a network's run and the C2 record it reproduces (Stage 8 for seed 0, part K for seed 1)."""
    return C.Cell(step, network, network, C.TARGET_OF[network]), paths.ci_dir(network, step) / "c2.json"


def c2_prompts_failures(record_path: Path, dev_sha256: str) -> list[str]:
    ci_config = record_path.parent / "config.json"
    if not ci_config.is_file():
        return [f"{ci_config} is missing: the prompts of the stored C2 record are not known"]
    used = X11.read_json(ci_config).get("prompts", {}).get("dev", {}).get("sha256")
    if used != dev_sha256:
        return [f"{record_path} was measured on the dev prompts {used}, this job uses {dev_sha256}"]
    return []


# ----- the stored Stage 11 summaries ------------------------------------------------------------------------------------
def stage11_summaries(paths: C.Paths, step: int) -> dict:
    """(pieces, network, activations, setting) -> the stored Stage 11 cell record of a step (runs without seeds)."""
    found = {}
    for folder in paths.stage11_cross():
        path = folder / "cells.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                if int(record["step"]) == step:
                    found[(record["pieces"], record["network"], record["activations"], record["setting"])] = record
    return found


def summary_failures(label: str, summary: dict, stored: dict | None) -> tuple[dict, list[str]]:
    """A cell's summary against the stored Stage 11 one: rates as counts of prompts, lp per token within 1e-3."""
    if stored is None:
        return {}, [f"{label}: no stored Stage 11 summary"]
    n = summary["n_prompts"]
    if stored.get("n_prompts") != n:
        return {}, [f"{label}: the stored Stage 11 summary has {stored.get('n_prompts')} prompts, this cell {n}"]
    counts = {f: (round(summary[f] * n), round(stored[f] * n)) for f in RATE_FIELDS}
    gap = abs(summary["lp_per_token"] - stored["lp_per_token"])
    report = {"counts": {f: list(v) for f, v in counts.items()}, "lp_per_token": [summary["lp_per_token"],
                                                                                 stored["lp_per_token"]], "lp_abs_diff": gap}
    failures = [f"{label}: {f} {a} of {n} prompts against {b} in the Stage 11 summary" for f, (a, b) in counts.items() if a != b]
    if not gap <= LP_PER_TOKEN_LIMIT:
        failures.append(f"{label}: payload log-probability per token differs by {gap:.3g} from the Stage 11 summary "
                        f"(limit {LP_PER_TOKEN_LIMIT})")
    return report, failures


# ----- checks before any pass ----------------------------------------------------------------------------------------
def pre_checks(model, acts, bank: dict, inputs: Inputs, options: Options, device) -> tuple[dict, list[str]]:
    failures = [f for label in C.LABELS for f in run_config_failures(inputs.paths, label, inputs.expected)]
    failures += start_hash_failures(inputs.paths)
    identity, found = identity_check(model, acts, bank, list(C.PIECES_SOURCES), inputs, options, device)
    failures += found
    networks, causality, reproduction = {}, {}, {}
    groups = X11.prompt_groups(inputs.dev, options.check_prompts, twins=False)
    for network in options.networks:
        networks[network] = X11.load_network(model, inputs.paths, inputs.expected, network, options.step)
        causality[network], found = X11.causality_check(model, inputs, options, device)
        failures += [f"network {network}: {f}" for f in found]
        cell, record_path = reproduction_target(inputs.paths, network, options.step)
        stored = X11.read_json(record_path)
        failures += c2_prompts_failures(record_path, inputs.dev.sha256)
        result = X11.network_pass(model, acts, bank, [cell.pieces], [cell.activations], (C.PRIMARY_SETTING,), groups,
                                  None, tuple(inputs.dev.payload), device, options.batch_prompts, options.batch_texts)
        acc = result.accumulators[(cell.pieces, cell.activations, C.PRIMARY_SETTING)]
        label = f"{cell.pieces} / {cell.network} / {cell.activations}"
        report = X11.reproduction_report(acc, stored, options.check_prompts)
        reproduction[label] = {"record": str(record_path), "record_sha256": core.sha256_file(record_path), **report}
        failures += X11.reproduction_failures(label, report)
    failures += X11.target_hash_failures(model, inputs.expected)
    return {"networks": networks, "causality": causality, "identity": identity, "reproduction": reproduction}, failures


# ----- the passes and the summary reproductions ------------------------------------------------------------------------
def summary_pass(model, acts, bank: dict, inputs: Inputs, options: Options, cells, device):
    """A pass on all dev prompts, in every setting of the job, for cells whose own pass was limited (a smoke run)."""
    groups = X11.prompt_groups(inputs.dev, None)
    sources = sorted({c.pieces for c in cells})
    activations = [x for x in C.ACTIVATIONS if any(c.activations == x for c in cells)]
    return X11.network_pass(model, acts, bank, sources, activations, options.settings, groups, None,
                            tuple(inputs.dev.payload), device, options.batch_prompts, options.batch_texts)


def summaries_of(result, cells, settings) -> dict:
    """(cell, setting) -> the Stage 11 cell summary with the prompt count and the payload length."""
    out = {}
    for c in cells:
        for s in settings:
            acc = result.accumulators[(c.pieces, c.activations, s)]
            out[(c, s)] = {"n_prompts": acc.n, "payload_len": result.payload_len,
                           **X11.cell_summary(acc, result.target_flags, result.payload_len, C.run_of(c.pieces).is_arm)}
    return out


def evaluate(model, acts, bank: dict, inputs: Inputs, options: Options, job_cells: list,
             device) -> tuple[dict, dict, dict, list]:
    """One pass per network over its cells; returns (summaries, network files, summary report, failures). The summary
    report holds one entry per cell of pair s0 off its diagonal and per setting of the job."""
    summaries, files, report, failures = {}, {}, {}, []
    stored = stage11_summaries(inputs.paths, options.step)
    for network in options.networks:
        cells = [c for c in job_cells if c.network == network]
        if not cells:
            continue
        files[network] = X11.load_network(model, inputs.paths, inputs.expected, network, options.step)
        result = X11.network_pass(model, acts, bank, sorted({c.pieces for c in cells}),
                                  [x for x in C.ACTIVATIONS if any(c.activations == x for c in cells)], options.settings,
                                  X11.prompt_groups(inputs.dev, options.max_prompts),
                                  inputs.fidelity[: options.fidelity_texts], tuple(inputs.dev.payload), device,
                                  options.batch_prompts, options.batch_texts)
        failures += X11.target_hash_failures(model, inputs.expected)
        summaries.update(summaries_of(result, cells, options.settings))
        checked = [c for c in cells if c in C.summary_cells(options.step)]
        if not checked:
            continue
        full = result if options.max_prompts is None else summary_pass(model, acts, bank, inputs, options, checked, device)
        failures += X11.target_hash_failures(model, inputs.expected)
        for (cell, setting), summary in summaries_of(full, checked, options.settings).items():
            label = f"{cell.pieces} / {cell.network} / {cell.activations} / {setting}"
            stored_cell = stored.get((*cell.stage11_key()[1:], setting))
            report[label], found = summary_failures(label, summary, stored_cell)
            failures += found
    return summaries, files, report, failures


# ----- the job -------------------------------------------------------------------------------------------------------
def config_record(inputs: Inputs, options: Options, files: dict, commit: str | None) -> dict:
    return {**C.record_base(commit), "part": "X", "options": asdict(options), "dev": inputs.dev.record(),
            "expected": asdict(inputs.expected), "pieces_files": files, "input_files": inputs.files,
            "n_fidelity_texts": int(len(inputs.fidelity)), "changed": list(inputs.changed),
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "float32_matmul_precision": torch.get_float32_matmul_precision()}


def done_keys(out: Output) -> set:
    return {(r["pieces"], r["network"], r["activations"], r["setting"]) for r in out.records(CELLS_FILE)}


def cell_record(base: dict, cell: C.Cell, setting: str, summary: dict, network_file: dict) -> dict:
    pieces, network = C.run_of(cell.pieces), C.run_of(cell.network)
    return {**base, "part": "X", "step": cell.step, "pieces": cell.pieces, "network": cell.network,
            "activations": cell.activations, "setting": setting, "pieces_run": pieces.name, "pieces_seed": pieces.seed,
            "network_run": network.name, "network_seed": network.seed, "diagonal": cell.diagonal, "seed0": cell.seed0,
            "reference": C.TARGET_OF[cell.pieces], "network_file": network_file, **summary}


def run(model, inputs: Inputs, options: Options, out_dir, device, commit: str | None) -> dict:
    """Checks, the passes, the summary reproductions, then the cells (see the module docstring)."""
    options.validate()
    inputs.paths.check_output(Path(out_dir))
    acts = X11.Activations(model, inputs.changed, inputs.clean)
    released = {k: v.detach().clone() for k, v in model._components.state_dict().items()}
    bank, files = X11.load_pieces_bank(model, inputs.paths, list(C.PIECES_SOURCES), options.step, device)
    out = Output(out_dir, config_record(inputs, options, files, commit), device)
    try:
        done = done_keys(out)
        job_cells = C.job_cells(options.step, options.label)
        if all((c.pieces, c.network, c.activations, s) in done for c in job_cells for s in options.settings):
            return {"written": 0, "swaps": acts.swaps, "out": str(out.folder)}
        out.meter.start("checks")
        record, failures = pre_checks(model, acts, bank, inputs, options, device)
        base = {**C.record_base(commit), "step": options.step, "label": options.label}
        if failures:
            out.write(CHECKS_FILE, {**base, "part": "X", **record, "failures": failures, "passed": False})
            raise CheckFailed("; ".join(failures))
        out.meter.start("cells")
        # Every cell of the job, also on a resume, so that checks.json always holds all summary reproductions; the
        # loop below appends only the records that are missing.
        summaries, network_files, summary_report, found = evaluate(model, acts, bank, inputs, options, job_cells, device)
        record = {**base, "part": "X", **record, "summaries": summary_report, "swaps": acts.swaps,
                  "limits": {"causal": cichecks.CAUSAL_LIMIT, "cut_text": cichecks.CUT_LIMIT,
                             "identity": cichecks.IDENTITY_LIMIT, "reproduction_lp": C.C11.REPRODUCTION_LP_LIMIT,
                             "summary_lp_per_token": LP_PER_TOKEN_LIMIT},
                  "failures": found, "passed": not found}
        out.write(CHECKS_FILE, record)
        if found:
            raise CheckFailed("; ".join(found))
        written = 0
        for (cell, setting), summary in summaries.items():
            if (cell.pieces, cell.network, cell.activations, setting) in done:
                continue
            out.append(CELLS_FILE, cell_record(C.record_base(commit), cell, setting, summary, network_files[cell.network]))
            written += 1
        log.info("step %d job %s: %d cell records", options.step, options.label, written)
        return {"written": written, "swaps": acts.swaps, "out": str(out.folder)}
    finally:
        X11.use_pieces(model, released)  # the model leaves as it came: the released pieces
