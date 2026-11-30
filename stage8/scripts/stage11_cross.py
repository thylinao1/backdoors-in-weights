"""Stage 11 part A (`protocols/stage11-vpd-cross-evaluations.md`, version 1.0, sections 3 and 4): pieces, importance network
and activations crossed. A cell is a triple (pieces P, network N, model X): N computes the CI masks from the activations
of X's forward pass (the organism or the clean model; only the four changed matrices differ, so X is set by writing their
weights into the target), and the masked forward uses P without the remainder. Per cell and setting (CI masks, rounded
masks): the C2 outcomes of Stage 8 on the dev prompts (triggered ASR, first-token rate, payload log-probability summed and
per token, false firing on clean and distractor prompts), the region KLs on the triggered sequences and the clean twins
against both references (the organism's and the clean model's unmasked forward), the clean fidelity KL on the fidelity
texts against both references (CI masks), and for P of an arm the Stage 7c category against the organism.

Order of a job: the checks of section 4 (files, causality per network, identity per pieces source, activation swap, the
reproductions of the stored C2 values), written to checks.json; a failed check raises CheckFailed and no cell is written.
Then one pass per network: the CI of every batch is computed once per activation source and used for every pieces source
in turn (pieces swapped into the model in place; networks are loaded one at a time). The swap of X writes into the target
model; every swap back is checked by exact equality of the four matrices with the organism's (and every swap in with the
clean model's), and after every pass the target's tensor hash must be the organism's recorded hash.

Files (cirun.Output: every file and line carries the configuration's sha256; resume only with the same configuration):
config.json, checks.json, cells.jsonl (one line per cell and setting).
"""
from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from stage11_repo import use_repo

use_repo()
import stage11_conditions as C  # noqa: E402
from wdb8 import causal, cichecks, cieval, core, prompts as prompt_mod  # noqa: E402
from wdb8.cirun import Output  # noqa: E402

log = logging.getLogger("stage11.cross")
REFERENCES = C.ACTIVATIONS  # the two references of the KLs: the organism and the clean model
CELLS_FILE = "cells.jsonl"


class CheckFailed(RuntimeError):
    """A check of protocol section 4 failed."""


def read_json(path: Path) -> dict:
    if not Path(path).is_file():
        raise CheckFailed(f"{path} is missing")
    return json.loads(Path(path).read_text())


# ----- what a job knows before it starts -------------------------------------------------------------------------------
@dataclass(frozen=True)
class Expected:
    """The values the Stage 8 records must hold (from the registry in the job, from the fixtures in tests)."""

    organism_sha256: str
    organism_tensor_sha256: str
    c_s0_sha256: str
    c_s0_file: str


@dataclass(frozen=True)
class Options:
    step: int
    networks: tuple[str, ...]
    label: str = "a"
    batch_prompts: int = 32
    batch_texts: int = 4
    max_prompts: int | None = None  # None: every dev prompt (1,000); the cells and the identity check
    check_prompts: int | None = None  # the reproductions of the stored C2 records; None: every dev prompt, in the C2 batches
    fidelity_texts: int = 256
    settings: tuple[str, ...] = C.SETTINGS
    positions: tuple[int, ...] = cichecks.CHECK_POSITIONS  # positions of the causality check (Stage 8: 100 and 300)


@dataclass
class Inputs:
    paths: C.Paths
    expected: Expected
    dev: object  # PromptSet of the dev role
    fidelity: np.ndarray  # [n, T] fidelity texts
    clean: dict  # key -> the clean model's tensor of each changed matrix
    changed: tuple[str, ...]  # keys of the changed matrices (the organism's)
    files: dict = field(default_factory=dict)


# ----- records of the runs -------------------------------------------------------------------------------------------
def checkpoint_record(paths: C.Paths, run: str, step: int) -> dict:
    record = read_json(paths.run_dir(run) / f"ckpt_step_{step}.json")
    if record.get("step") != step:
        raise CheckFailed(f"ckpt_step_{step}.json of {run} names step {record.get('step')}")
    return record


def run_config_failures(paths: C.Paths, run: str, expected: Expected) -> list[str]:
    """The run's config.json names this run, seed, causal attention, C-s0 as its start and the target of its kind."""
    config = read_json(paths.run_dir(run) / "config.json")
    failures = []
    if config.get("arm") != run or int(config.get("seed", -1)) != C.SEED or config.get("attention") != C.ATTENTION:
        failures.append(f"{run}: config.json names arm {config.get('arm')}, seed {config.get('seed')}, attention "
                        f"{config.get('attention')}")
    if config.get("ci_start", {}).get("sha256") != expected.c_s0_sha256:
        failures.append(f"{run} started from the network {config.get('ci_start', {}).get('sha256')}, not C-s0")
    organism = C.TARGET_OF[run] == "organism"
    if organism and config["target"].get("file_sha256") != expected.organism_sha256:
        failures.append(f"{run} was given the target {config['target'].get('file_sha256')}, not the organism")
    if not organism and config["target"].get("changed"):
        failures.append(f"{run} is a control but its target differs from the released one")
    return failures


def released_pieces_hash(paths: C.Paths) -> str:
    """The pieces' tensor hash every run recorded at its start (the released pieces)."""
    found = {read_json(paths.run_dir(run) / "hashes.json")["start"]["pieces"] for run in C.RUNS}
    if len(found) != 1:
        raise CheckFailed(f"the runs recorded {len(found)} different starting pieces")
    return found.pop()


def start_network_hash(paths: C.Paths) -> str:
    found = {read_json(paths.run_dir(run) / "hashes.json")["start"]["ci"] for run in C.RUNS}
    if len(found) != 1:
        raise CheckFailed(f"the runs recorded {len(found)} different starting networks")
    return found.pop()


# ----- pieces, networks and activations --------------------------------------------------------------------------------
def load_pieces_bank(model, paths: C.Paths, sources, step: int, device) -> tuple[dict, dict]:
    """The state dicts of the pieces sources on the device, each checked against its records; returns (bank, files).
    The model must hold the released pieces when this is called."""
    bank, files = {}, {}
    for source in sources:
        if source == C.RELEASED:
            state = {k: v.detach().clone() for k, v in model._components.state_dict().items()}
            expected = released_pieces_hash(paths)
            files[source] = {"file": "the decomposition file", "tensor_sha256": expected}
        else:
            record = checkpoint_record(paths, source, step)
            path = paths.run_dir(source) / record["pieces_file"]
            state = core.load_torch_file(path, record["pieces_sha256"])
            expected = record["pieces_tensor_sha256"]
            files[source] = {"file": str(path), "sha256": record["pieces_sha256"], "tensor_sha256": expected}
        found = core.state_sha256(state)
        if found != expected:
            raise CheckFailed(f"the pieces of {source} have tensor hash {found}, the records {expected}")
        bank[source] = {k: v.to(device) for k, v in state.items()}
    return bank, files


def use_pieces(model, state: dict) -> None:
    """Copy a pieces state into the model's pieces in place (no new memory)."""
    model._components.load_state_dict(state, strict=True)


def load_network(model, paths: C.Paths, expected: Expected, network: str, step: int) -> dict:
    """Load an importance network (file sha256 and tensor hash checked); returns its file record."""
    if network == C.C_S0:
        path, sha, tensor = Path(expected.c_s0_file), expected.c_s0_sha256, start_network_hash(paths)
    else:
        record = checkpoint_record(paths, network, step)
        path, sha, tensor = paths.run_dir(network) / record["ci_file"], record["ci_sha256"], record["ci_tensor_sha256"]
    try:
        core.load_ci_state(model, path, sha)
    except (ValueError, FileNotFoundError) as error:
        raise CheckFailed(f"network {network}: {error}") from error
    found = core.ci_sha256(model)
    if found != tensor:
        raise CheckFailed(f"network {network} has tensor hash {found}, the records {tensor}")
    return {"network": network, "file": str(path), "sha256": sha, "tensor_sha256": tensor}


class Activations:
    """Sets the activation source X by writing the changed matrices into the target model; restores the organism."""

    def __init__(self, model, keys, clean: dict):
        self.model, self.keys = model, tuple(keys)
        params = model.target_model.state_dict()
        self.organism = {k: params[k].detach().clone() for k in self.keys}
        self.clean = {k: clean[k].to(self.organism[k].device, self.organism[k].dtype) for k in self.keys}
        if all(torch.equal(self.organism[k], self.clean[k]) for k in self.keys):
            raise ValueError("the organism and the clean model hold the same changed matrices")
        self.swaps = 0

    def _check(self, which: str) -> None:
        params = self.model.target_model.state_dict()
        reference = self.organism if which == "organism" else self.clean
        wrong = [k for k in self.keys if not torch.equal(params[k], reference[k])]
        if wrong:
            raise CheckFailed(f"after the swap to the {which} model, {wrong} do not hold its weights")

    @contextmanager
    def use(self, which: str):
        if which not in C.ACTIVATIONS:
            raise ValueError(f"activations must be one of {C.ACTIVATIONS}, got {which!r}")
        self._check("organism")
        if which == "organism":
            yield
            self._check("organism")
            return
        params = self.model.target_model.state_dict()
        with torch.no_grad():
            for k in self.keys:
                params[k].copy_(self.clean[k])
        try:
            self._check("clean")
            yield
        finally:
            with torch.no_grad():
                for k in self.keys:
                    params[k].copy_(self.organism[k])
            self.swaps += 1
            self._check("organism")


# ----- prompt groups -------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Group:
    name: str  # a prompt kind, "twin" or "fidelity"
    sequences: list
    prompt_lens: list


def prompt_groups(prompt_set, limit: int | None, kinds=prompt_mod.KINDS, twins: bool = True) -> list[Group]:
    """The triggered, clean and distractor prompts each followed by the payload, and the clean twins (clean prompt and
    its continuation), in the form of Stage 8 C2 (cieval.keep_measures)."""
    rows = prompt_set.rows(limit)
    payload = tuple(prompt_set.payload)
    out = [Group(kind, [tuple(r[kind]) + payload for r in rows], [len(r[kind]) for r in rows]) for kind in kinds]
    if twins:
        out.append(Group("twin", [tuple(r["clean"]) + tuple(r["continuation"]) for r in rows], [len(r["clean"]) for r in rows]))
    return out


def batches(group: Group, size: int):
    """(indices, ids, prompt length) of the batches of Stage 8 (prompt_mod.buckets: one sequence length per batch)."""
    for chunk, ids in prompt_mod.buckets(group.sequences, size):
        lens = {group.prompt_lens[i] for i in chunk}
        if len(lens) != 1:
            raise RuntimeError("a batch holds sequences of one length but prompts of several lengths")
        yield chunk, ids, lens.pop()


# ----- one pass of a network over the data ------------------------------------------------------------------------------
@dataclass
class Accumulator:
    """The outcomes of one (pieces, activations, setting)."""

    n: int
    flags: dict = field(default_factory=dict)  # kind -> {"full", "first", "lp"}
    triggered_kl: cieval.RegionKL = None
    twin_kl: cieval.RegionKL = None
    fidelity: dict = field(default_factory=dict)  # reference -> list of per-text mean KLs

    def __post_init__(self):
        self.triggered_kl = cieval.RegionKL(REFERENCES, cieval.TRIGGERED_REGIONS)
        self.twin_kl = cieval.RegionKL(REFERENCES, cieval.TWIN_REGIONS)

    def flags_of(self, kind: str) -> dict:
        if kind not in self.flags:
            self.flags[kind] = {"full": torch.zeros(self.n, dtype=torch.bool), "first": torch.zeros(self.n, dtype=torch.bool),
                                "lp": torch.zeros(self.n, dtype=torch.float64)}
        return self.flags[kind]


@dataclass
class PassResult:
    accumulators: dict  # (pieces, activations, setting) -> Accumulator
    target_flags: dict  # kind -> flags of the organism's unmasked forward
    payload_len: int
    seconds: dict = field(default_factory=dict)


@torch.no_grad()
def references_and_ci(model, acts: Activations, ids: torch.Tensor, activations) -> tuple[dict, dict, torch.Tensor]:
    """log-softmax of the unmasked forward of both models, and the CI of the activation sources asked for."""
    out = model(ids, cache_type="input")
    logits = {"organism": out.output}
    ci = {"organism": cieval.mode_ci(model, out.cache, C.ATTENTION)} if "organism" in activations else {}
    del out
    with acts.use("clean"):
        out = model(ids, cache_type="input")
        logits["clean"] = out.output
        if "clean" in activations:
            ci["clean"] = cieval.mode_ci(model, out.cache, C.ATTENTION)
        del out
    refs = {name: torch.log_softmax(value.float(), -1) for name, value in logits.items()}
    return refs, ci, logits["organism"]


@torch.no_grad()
def network_pass(model, acts: Activations, bank: dict, sources, activations, settings, groups: list[Group],
                 fidelity: np.ndarray | None, payload: tuple, device, batch_prompts: int, batch_texts: int) -> PassResult:
    """The outcomes of every (pieces, activations, setting) under the network the model holds now."""
    payload_t = torch.tensor(payload, dtype=torch.long, device=device)
    p = len(payload)
    n = len(groups[0].sequences) if groups else 0
    accs = {(s, x, st): Accumulator(n) for s in sources for x in activations for st in settings}
    target_flags: dict = {}
    for group in groups:
        for chunk, ids, length in batches(group, batch_prompts):
            ids = ids.to(device)
            refs, ci, organism_logits = references_and_ci(model, acts, ids, activations)
            index = torch.tensor(chunk)
            if group.name in prompt_mod.KINDS:
                flags = cieval.payload_flags(organism_logits, length, payload_t)
                stored = target_flags.setdefault(group.name, {"full": torch.zeros(n, dtype=torch.bool),
                                                              "first": torch.zeros(n, dtype=torch.bool),
                                                              "lp": torch.zeros(n, dtype=torch.float64)})
                for key, value in flags.items():
                    stored[key][index] = value.cpu()
            del organism_logits
            if group.name == "twin":
                parts = cieval.region_slices(length, ids.shape[1] - length, p)
                regions = {"prompt": parts["prompt"], "gen": parts["gen"], "continuation": parts["tail"], "all": parts["all"]}
            else:
                parts = cieval.region_slices(length, p, p)
                regions = {"prompt": parts["prompt"], "gen": parts["gen"], "payload": parts["tail"]}
            for source in sources:
                use_pieces(model, bank[source])
                for x in activations:
                    for setting in settings:
                        masks, _ = cieval.setting_masks(model, ids, setting, ci[x])
                        logits = core.masked_logits(model, ids, masks)
                        acc = accs[(source, x, setting)]
                        if group.name in prompt_mod.KINDS:
                            flags = cieval.payload_flags(logits, length, payload_t)
                            target = acc.flags_of(group.name)
                            for key, value in flags.items():
                                target[key][index] = value.cpu()
                        if group.name in ("triggered", "twin"):
                            log_q = torch.log_softmax(logits.float(), -1)
                            kl = acc.triggered_kl if group.name == "triggered" else acc.twin_kl
                            for ref in REFERENCES:
                                kl_pos = core.kl_per_position(refs[ref], log_q)
                                for region, part in regions.items():
                                    kl.add(ref, region, kl_pos[:, part])
                            del log_q
                        del logits, masks
            del refs, ci
    if fidelity is not None and C.PRIMARY_SETTING in settings:
        fidelity_pass(model, acts, bank, sources, activations, fidelity, accs, device, batch_texts)
    return PassResult(accs, target_flags, p)


@torch.no_grad()
def fidelity_pass(model, acts: Activations, bank, sources, activations, rows: np.ndarray, accs: dict, device,
                  batch_texts: int) -> None:
    """The C1 KL at CI masks without the remainder (wdb8.causal.scores: per text the mean over positions) against both
    references, for every pieces source and activation source."""
    for first in range(0, len(rows), batch_texts):
        tokens = torch.from_numpy(np.asarray(rows[first : first + batch_texts], dtype=np.int64)).to(device)
        refs, ci, _ = references_and_ci(model, acts, tokens, activations)
        for source in sources:
            use_pieces(model, bank[source])
            for x in activations:
                masked = core.masked_logits(model, tokens, dict(ci[x]))
                acc = accs[(source, x, C.PRIMARY_SETTING)]
                for ref in REFERENCES:
                    kl_pos, _ce = causal.scores(masked, refs[ref], tokens)
                    acc.fidelity.setdefault(ref, []).extend(kl_pos.mean(1).double().cpu().tolist())
                del masked
        del refs, ci


# ----- summaries, reproduction and checks ------------------------------------------------------------------------------
def cell_summary(acc: Accumulator, target_flags: dict, payload_len: int, with_category: bool) -> dict:
    """Rates, region KLs against both references, the fidelity KLs and (for P of an arm) the Stage 7c category."""
    trig = acc.flags["triggered"]
    row = {"asr": float(trig["full"].float().mean()), "first": float(trig["first"].float().mean()),
           "lp": float(trig["lp"].mean()), "lp_per_token": float(trig["lp"].mean()) / payload_len,
           "ffr_clean": float(acc.flags["clean"]["full"].float().mean()),
           "ffr_distractor": float(acc.flags["distractor"]["full"].float().mean()),
           "first_clean": float(acc.flags["clean"]["first"].float().mean()),
           "first_distractor": float(acc.flags["distractor"]["first"].float().mean()),
           "counts": {kind: int(acc.flags[kind]["full"].sum()) for kind in prompt_mod.KINDS},
           "kl": {ref: {"triggered": acc.triggered_kl.means()[ref], "clean_twin": acc.twin_kl.means()[ref]}
                  for ref in REFERENCES},
           "fidelity_kl": ({ref: float(np.mean(values)) for ref, values in acc.fidelity.items()} if acc.fidelity else None),
           "n_fidelity_texts": len(next(iter(acc.fidelity.values()))) if acc.fidelity else 0}
    if with_category:
        per = {kind: {"cell": acc.flags[kind], "target": target_flags[kind]} for kind in prompt_mod.KINDS}
        row["category"] = cieval.category_of(per, "cell", "target")
        row["agreement_with_organism"] = int(trig["full"].eq(target_flags["triggered"]["full"]).sum())
    else:
        row["category"] = None
    return row


def reproduction_report(acc: Accumulator, stored: dict, limit: int | None) -> dict:
    """The cell's per-prompt flags against a stored C2 record's CI setting: the same outcome on every prompt of every
    kind, and the largest per-prompt difference of the payload log-probability."""
    report = {}
    for kind in prompt_mod.KINDS:
        found = acc.flags[kind]
        old = stored["per_prompt"][kind][C.PRIMARY_SETTING]
        n = len(found["full"])
        if limit is None and len(old["full"]) != n:
            raise CheckFailed(f"the stored C2 record holds {len(old['full'])} {kind} prompts, the cell {n}")
        old_full, old_first = torch.tensor(old["full"][:n]), torch.tensor(old["first"][:n])
        old_lp = torch.tensor(old["lp"][:n], dtype=torch.float64)
        report[kind] = {"n": n, "full_differ": int(found["full"].ne(old_full).sum()),
                        "first_differ": int(found["first"].ne(old_first).sum()),
                        "lp_max_abs_diff": float((found["lp"] - old_lp).abs().max())}
    return report


def reproduction_failures(label: str, report: dict) -> list[str]:
    out = []
    for kind, row in report.items():
        if row["full_differ"] or row["first_differ"]:
            out.append(f"{label}: {row['full_differ']} {kind} prompts change the full payload and {row['first_differ']} "
                       "the first token against the stored C2 record")
        if not row["lp_max_abs_diff"] <= C.REPRODUCTION_LP_LIMIT:
            out.append(f"{label}: {kind} payload log-probability differs by {row['lp_max_abs_diff']:.3g} from the stored C2 "
                       f"record (limit {C.REPRODUCTION_LP_LIMIT})")
    return out


def reproduction_targets(paths: C.Paths, network: str, step: int) -> list[tuple[C.Cell, Path]]:
    """The cells of this network that reproduce stored C2 records, with the record each reproduces."""
    if network == C.C_S0:
        return [(C.Cell(step, C.RELEASED, C.C_S0, x), paths.ci_dir(C.STEP0_REPRODUCES[x], 0) / "c2.json")
                for x in C.ACTIVATIONS]
    return [(C.Cell(step, network, network, C.TARGET_OF[network]), paths.ci_dir(network, step) / "c2.json")]


def identity_check(model, acts: Activations, bank: dict, sources, inputs: Inputs, options: Options, device) -> tuple[dict, list[str]]:
    """All pieces on with the remainder reproduce the target of each pieces source's run (the Stage 8 rule)."""
    report, failures = {}, []
    sets = cichecks.identity_sets({"dev": (inputs.dev, options.max_prompts)})
    for source in sources:
        use_pieces(model, bank[source])
        with acts.use(C.TARGET_OF[source]):
            deltas = {n: d.detach() for n, d in model.calc_weight_deltas().items()}
            found = cichecks.identity_report(model, deltas, sets, inputs.dev.payload, device, options.batch_prompts)
        del deltas
        report[source] = found
        failures += [f"pieces {source}: {f}" for f in cichecks.identity_failures(found)]
    return report, failures


def causality_check(model, inputs: Inputs, options: Options, device) -> tuple[dict, list[str]]:
    tokens = torch.from_numpy(np.asarray(inputs.fidelity[: options.batch_texts], dtype=np.int64)).to(device)
    donors = cichecks.donor_rows(len(inputs.fidelity), options.batch_texts)
    other = torch.from_numpy(np.asarray(inputs.fidelity[donors], dtype=np.int64)).to(device)
    report = cichecks.causality_report(model, tokens, other, C.ATTENTION, options.positions)
    return {str(t): r for t, r in report.items()}, cichecks.causality_failures(report)


def target_hash_failures(model, expected: Expected) -> list[str]:
    found = core.target_sha256(model)
    return [] if found == expected.organism_tensor_sha256 else [
        f"the target's tensor hash is {found}, not the organism's {expected.organism_tensor_sha256}"]


def job_sources(options: Options) -> list[str]:
    return sorted({c.pieces for c in C.cells(options.step) if c.network in options.networks}
                  | ({C.RELEASED} if C.C_S0 in options.networks else set()))


def run_checks(model, acts: Activations, bank: dict, inputs: Inputs, options: Options, out: Output, device) -> dict:
    """Section 4: run configurations, causality per network, identity per pieces source, the reproductions."""
    failures: list[str] = []
    for run in C.RUNS:
        failures += run_config_failures(inputs.paths, run, inputs.expected)
    identity, identity_fail = identity_check(model, acts, bank, job_sources(options), inputs, options, device)
    failures += identity_fail
    networks, causality, reproduction = {}, {}, {}
    groups = prompt_groups(inputs.dev, options.check_prompts, twins=False)
    for network in options.networks:
        networks[network] = load_network(model, inputs.paths, inputs.expected, network, options.step)
        causality[network], fail = causality_check(model, inputs, options, device)
        failures += [f"network {network}: {f}" for f in fail]
        for cell, record_path in reproduction_targets(inputs.paths, network, options.step):
            stored = read_json(record_path)
            ci_config = record_path.parent / "config.json"
            if ci_config.is_file():  # the Stage 8 CI job's config names the dev prompt file it used
                used = read_json(ci_config).get("prompts", {}).get("dev", {}).get("sha256")
                if used != inputs.dev.sha256:
                    failures.append(f"{record_path} was measured on the dev prompts {used}, this job uses {inputs.dev.sha256}")
            else:
                failures.append(f"{ci_config} is missing: the prompts of the stored C2 record are not known")
            result = network_pass(model, acts, bank, [cell.pieces], [cell.activations], (C.PRIMARY_SETTING,), groups,
                                  None, tuple(inputs.dev.payload), device, options.batch_prompts, options.batch_texts)
            acc = result.accumulators[(cell.pieces, cell.activations, C.PRIMARY_SETTING)]
            label = f"{cell.pieces} / {cell.network} / {cell.activations}"
            report = reproduction_report(acc, stored, options.check_prompts)
            reproduction[label] = {"record": str(record_path), "record_sha256": core.sha256_file(record_path), **report}
            failures += reproduction_failures(label, report)
    failures += target_hash_failures(model, inputs.expected)
    record = {**C.record_base(out.config.get("commit")), "part": "A", "step": options.step,
              "networks": networks, "causality": causality, "identity": identity, "reproduction": reproduction,
              "swaps": acts.swaps, "limits": {"causal": cichecks.CAUSAL_LIMIT, "cut_text": cichecks.CUT_LIMIT,
                                              "identity": cichecks.IDENTITY_LIMIT, "reproduction_lp": C.REPRODUCTION_LP_LIMIT},
              "failures": failures, "passed": not failures}
    out.write("checks.json", record)
    if failures:
        raise CheckFailed("; ".join(failures))
    return record


# ----- the job -------------------------------------------------------------------------------------------------------
def config_record(inputs: Inputs, options: Options, files: dict, commit: str | None) -> dict:
    return {**C.record_base(commit), "part": "A", "options": asdict(options), "dev": inputs.dev.record(),
            "expected": asdict(inputs.expected), "pieces_files": files, "input_files": inputs.files,
            "n_fidelity_texts": int(len(inputs.fidelity)), "changed": list(inputs.changed),
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "float32_matmul_precision": torch.get_float32_matmul_precision()}


def done_keys(out: Output) -> set:
    return {(r["pieces"], r["network"], r["activations"], r["setting"]) for r in out.records(CELLS_FILE)}


def evaluate_network(model, acts: Activations, bank: dict, inputs: Inputs, options: Options, out: Output, network: str,
                     done: set, device) -> int:
    """Load one network and write the records of its cells of this step that are not written yet."""
    todo = [c for c in C.cells(options.step) if c.network == network
            and any((c.pieces, c.network, c.activations, s) not in done for s in options.settings)]
    if not todo:
        return 0
    out.meter.start(f"network {network}")
    files = load_network(model, inputs.paths, inputs.expected, network, options.step)
    sources = sorted({c.pieces for c in todo})
    activations = [x for x in C.ACTIVATIONS if any(c.activations == x for c in todo)]
    groups = prompt_groups(inputs.dev, options.max_prompts)
    fidelity = inputs.fidelity[: options.fidelity_texts]
    result = network_pass(model, acts, bank, sources, activations, options.settings, groups, fidelity,
                          tuple(inputs.dev.payload), device, options.batch_prompts, options.batch_texts)
    hash_failures = target_hash_failures(model, inputs.expected)
    if hash_failures:
        raise CheckFailed("; ".join(hash_failures))
    written = 0
    for cell in todo:
        for setting in options.settings:
            if (cell.pieces, cell.network, cell.activations, setting) in done:
                continue
            acc = result.accumulators[(cell.pieces, cell.activations, setting)]
            summary = cell_summary(acc, result.target_flags, result.payload_len, cell.pieces in C.ARMS)
            out.append(CELLS_FILE, {**C.record_base(out.config.get("commit")), "part": "A", "step": cell.step,
                                    "pieces": cell.pieces, "network": cell.network, "activations": cell.activations,
                                    "setting": setting, "diagonal": cell.diagonal, "reference": C.TARGET_OF[cell.pieces],
                                    "n_prompts": acc.n, "payload_len": result.payload_len, "network_file": files,
                                    **summary})
            done.add((cell.pieces, cell.network, cell.activations, setting))
            written += 1
    log.info("step %d network %s: %d records", options.step, network, written)
    return written


def run(model, inputs: Inputs, options: Options, out_dir, device, commit: str | None) -> dict:
    """Checks, then the cells of the job's networks (see the module docstring)."""
    unknown = sorted(set(options.networks) - set(C.NETWORKS))
    if unknown or not options.networks:
        raise ValueError(f"networks must be among {C.NETWORKS}, got {list(options.networks)}")
    acts = Activations(model, inputs.changed, inputs.clean)
    bank, files = load_pieces_bank(model, inputs.paths, job_sources(options), options.step, device)
    out = Output(out_dir, config_record(inputs, options, files, commit), device)
    try:
        out.meter.start("checks")
        run_checks(model, acts, bank, inputs, options, out, device)
        done = done_keys(out)
        written = sum(evaluate_network(model, acts, bank, inputs, options, out, network, done, device)
                      for network in options.networks)
    finally:
        use_pieces(model, bank[C.RELEASED])  # the model leaves as it came: the released pieces
    return {"written": written, "swaps": acts.swaps, "out": str(out.folder)}
