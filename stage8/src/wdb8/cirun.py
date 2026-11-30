"""The evaluation of one checkpoint of an arm with C1 to C4 (protocol section 7): checks first, then the parts.

Order in every process: the checks (causality, identity; the checkpoint's hashes are checked when it is loaded,
wdb8.cichecks.load_checkpoint), written to checks.json; if one fails the process stops with ChecksFailed and no
part is written. Then the parts asked for, in the order C1, C2, C3, C4. A part whose file exists with this
configuration's sha256 is skipped; a file of another configuration is refused. The configuration holds the commit,
the GPU and the torch version, so a resume after a redeploy or on another card type is refused (use another
--out). C1 of a control arm at step 0 must reproduce the audit's F5 numbers of the same network
(wdb8.cichecks.reproduction_check) or nothing of C1 is written; a failed reproduction stays on record in
checks.json and stops every later process of the same configuration. C4 reads ranking (c) of C3 and appends its
records to c4.jsonl, each with the sha256 of the ranking file, so an interrupted C4 continues and a C4 resumed
on another ranking is refused.

Every file and every c4.jsonl record carries "process": commit, GPU, torch, the process start time, the part, the
seconds since the part started and the peak CUDA memory of the part so far (None on the CPU).

Files in the output folder (every number in JSON or JSONL with the configuration's sha256):
  config.json      checkpoint (run, arm, seed, step, files and tensor hashes), options, prompt files and their
                   overlap, rows, inputs, commit, GPU
  checks.json      start network, causality and identity reports (and the reproduction, when it applies and
                   fails); "earlier": the records of earlier processes of this configuration
  c1.json          C1 means and per text values; the reproduction record
  c2.json          C2 per setting (rates, region KLs, category) and the per-prompt flags
  c3.json          C3 counts per matrix, the first 64 pieces of the order, ranking_c.pt with its sha256
  c3_terms.json    every piece's four contrast terms, contrast and tiebreak
  ranking_c.pt     ranking (c) in the format of scripts/weight_tests.py --scores-c
  c4.jsonl         one record per (phase, baseline, budget, set, draw)
  c4_off_state.json  the off-state means and off shares of every piece (calib2 rows)
  c4.json          the decided budget and the summary of every evaluated budget
"""
from __future__ import annotations

import json
import os
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import cichecks, cicontrast, cieval, ciremove, core, promptcheck, weights
from .cichecks import ChecksFailed

PARTS = ("C1", "C2", "C3", "C4")
ROLES = {"rank": "rank", "select": "select", "dev": "dev"}


@dataclass(frozen=True)
class Options:
    parts: tuple = PARTS
    batch_texts: int = 8  # fidelity and calibration texts of 512 tokens per batch
    batch_prompts: int = 32  # project sequences per batch
    seed: int = 0
    n_random: int = 20
    n_tail: int = 6  # continuation positions of the clean twin against the six payload positions
    n_clean_sequences: int = 256
    select_prompts: int = ciremove.SELECT_PROMPTS
    budgets: tuple = weights.BUDGETS
    report_budgets: tuple = ciremove.REPORT_BUDGETS
    off_state_budgets: tuple = ciremove.OFF_STATE_BUDGETS
    positions: tuple = cichecks.CHECK_POSITIONS


@dataclass(frozen=True)
class Inputs:
    fidelity: object  # [256, 512] rows of the fidelity role
    calib: object  # rows of calib2 for the off-state means
    prompts: dict  # "rank", "select", "dev" -> PromptSet
    released: dict  # name -> (U, V) of the released decomposition (released-size deciles)
    rows_record: dict = field(default_factory=dict)  # role -> file and sha256


# ---------------------------------------------------------------- output folder


class Meter:
    """The process record of every file: commit, GPU, start time; seconds and peak CUDA memory of the part."""

    def __init__(self, config: dict, device):
        self.cuda = str(device).startswith("cuda")
        self.base = {"commit": config.get("commit"), "gpu": config.get("gpu"), "torch": config.get("torch"),
                     "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "pid": os.getpid()}
        self.part, self.t0 = None, time.time()

    def start(self, part: str) -> None:
        self.part, self.t0 = part, time.time()
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()

    def record(self) -> dict:
        peak = int(torch.cuda.max_memory_allocated()) if self.cuda else None
        return {**self.base, "part": self.part, "seconds": round(time.time() - self.t0, 3), "peak_memory_bytes": peak}


class Output:
    def __init__(self, folder, config: dict, device="cpu"):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.config = dict(config)
        self.sha = core.json_sha256(config)  # commit, GPU and torch included: no resume across code or cards
        self.config["config_sha256"] = self.sha
        self.meter = Meter(config, device)
        self.repairs: list = []
        path = self.folder / "config.json"
        if path.exists():
            old = json.loads(path.read_text())
            if old.get("config_sha256") != self.sha:
                raise ValueError(f"{path} holds another configuration (code, card or options); use another --out")
        else:
            self.write("config.json", self.config)

    def write(self, name: str, record: dict) -> None:
        tmp = self.folder / f"{name}.tmp"
        tmp.write_text(json.dumps({**record, "process": self.meter.record(), "config_sha256": self.sha},
                                  indent=1) + "\n")
        os.replace(tmp, self.folder / name)

    def done(self, name: str) -> bool:
        path = self.folder / name
        if not path.exists():
            return False
        if json.loads(path.read_text()).get("config_sha256") != self.sha:
            raise ValueError(f"{path} was written for another configuration")
        return True

    def read(self, name: str) -> dict:
        if not self.done(name):
            raise FileNotFoundError(f"{self.folder / name} is missing")
        return json.loads((self.folder / name).read_text())

    def records(self, name: str) -> list[dict]:
        path = self.folder / name
        if not path.exists():
            return []
        texts = [line for line in path.read_text().splitlines() if line]
        if texts:
            try:
                json.loads(texts[-1])
            except json.JSONDecodeError:  # a process killed while it wrote its last line (as routea_run.cut_log)
                texts = texts[:-1]
                tmp = path.with_name(path.name + ".tmp")
                tmp.write_text("".join(t + "\n" for t in texts))
                os.replace(tmp, path)
                self.repairs.append({"file": name, "removed": "the partial last line", "process": self.meter.record()})
                warnings.warn(f"removed the partial last line of {path}", stacklevel=2)
        lines = [json.loads(line) for line in texts]
        if any(line.get("config_sha256") != self.sha for line in lines):
            raise ValueError(f"{path} holds records of another configuration")
        return lines

    def append(self, name: str, record: dict) -> None:
        with open(self.folder / name, "a") as handle:
            handle.write(json.dumps({**record, "process": self.meter.record(), "config_sha256": self.sha}) + "\n")


def config_record(ckpt, options: Options, inputs: Inputs, files, commit, overlap: dict) -> dict:
    return {"checkpoint": ckpt.record(), "options": asdict(options),
            "prompts": {role: p.record() for role, p in sorted(inputs.prompts.items())}, "prompt_overlap": overlap,
            "rows": inputs.rows_record,
            "released_pieces_tensor_sha256": core.state_sha256(core.pieces_state(inputs.released)),
            "input_files": files, "commit": commit, "torch": torch.__version__,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


def check_inputs(inputs: Inputs, options: Options) -> dict:
    """Roles, parts, one payload and end-of-text token, no shared prompt id or document; returns the overlap record."""
    for role, expected in ROLES.items():
        if role not in inputs.prompts:
            raise ValueError(f"the {role} prompt file is missing")
        if inputs.prompts[role].role != expected:
            raise ValueError(f"the {role} prompt file holds role {inputs.prompts[role].role!r}")
    unknown = sorted(set(options.parts) - set(PARTS))
    if unknown or not options.parts:
        raise ValueError(f"parts must be among {PARTS}, got {list(options.parts)}")
    sets = {role: inputs.prompts[role] for role in ROLES}
    promptcheck.check_same_payload(sets)
    return promptcheck.check_disjoint(sets)


# ---------------------------------------------------------------- checks


def identity_prompts(inputs: Inputs, options: Options) -> dict:
    used = {}
    if "C2" in options.parts or "C4" in options.parts:
        used["dev"] = (inputs.prompts["dev"], None)
    if "C3" in options.parts:
        used["rank"] = (inputs.prompts["rank"], None)
    if "C4" in options.parts:
        used["select"] = (inputs.prompts["select"], options.select_prompts)
    return used


def earlier_checks(out: Output) -> list[dict]:
    """The checks records of earlier processes of this configuration, oldest first."""
    if not (out.folder / "checks.json").exists():
        return []
    old = out.read("checks.json")
    earlier = old.pop("earlier", [])
    old.pop("config_sha256")
    return earlier + [old]


def sticky_failures(earlier: list[dict]) -> list[str]:
    """A failed reproduction stays: no later process of the configuration writes a score."""
    return [f"an earlier process of this configuration failed the reproduction ({f})"
            for record in earlier if record.get("reproduction", {}).get("passed") is False
            for f in record["reproduction"]["failures"]]


def run_checks(model, ckpt, deltas: dict, inputs: Inputs, options: Options, out: Output, device) -> dict:
    earlier = earlier_checks(out)
    start = cichecks.start_network_failures(ckpt)
    tokens = torch.from_numpy(np.asarray(inputs.fidelity[: options.batch_texts], dtype=np.int64)).to(device)
    donors = cichecks.donor_rows(len(inputs.fidelity), options.batch_texts)
    other = torch.from_numpy(np.asarray(inputs.fidelity[donors], dtype=np.int64)).to(device)
    causality = cichecks.causality_report(model, tokens, other, ckpt.attention, options.positions)
    used = identity_prompts(inputs, options)
    payload = inputs.prompts["dev"].payload
    identity = cichecks.identity_report(model, deltas, cichecks.identity_sets(used), payload, device,
                                        options.batch_prompts) if used else {}
    failures = (sticky_failures(earlier) + start + cichecks.causality_failures(causality)
                + (cichecks.identity_failures(identity) if used else []))
    record = {"start_network": {"found": ckpt.start_network_sha256, "expected": cichecks.C_S0_SHA256,
                                "failures": start},
              "causality": {str(t): r for t, r in causality.items()}, "identity": identity,
              "limits": {"causal": cichecks.CAUSAL_LIMIT, "cut_text": cichecks.CUT_LIMIT,
                         "identity": cichecks.IDENTITY_LIMIT},
              "attention": ckpt.attention, "failures": failures, "passed": not failures, "earlier": earlier}
    out.write("checks.json", record)
    if failures:
        raise ChecksFailed("; ".join(failures))
    return record


def _fail_after(out: Output, label: str, record: dict) -> None:
    checks = out.read("checks.json")
    checks[label] = record
    checks["failures"] = checks["failures"] + record["failures"]
    checks["passed"] = False
    out.write("checks.json", {k: v for k, v in checks.items() if k not in ("config_sha256", "process")})
    raise ChecksFailed("; ".join(record["failures"]))


# ---------------------------------------------------------------- the parts


def part_c1(model, ckpt, deltas, inputs: Inputs, options: Options, out: Output) -> None:
    per_text = cieval.fidelity_measures(model, inputs.fidelity, deltas, ckpt.attention, options.batch_texts,
                                        core.ROLES["fidelity"][0])
    summary = cieval.fidelity_summary(per_text)
    applies, reason = cichecks.reproduction_applies(ckpt)
    reproduction = {"applies": applies, "reason": reason}
    if applies:
        reproduction.update(cichecks.reproduction_check(summary))
        if not reproduction["passed"]:
            _fail_after(out, "reproduction", reproduction)
    lists = {k: per_text[k].tolist() for k in ("kl", "ce", "l0", "l0_matrix", "target_ce")}
    out.write("c1.json", {"part": "C1", "summary": summary, "reproduction": reproduction, "per_text": lists,
                          "settings": per_text["settings"], "thresholds": per_text["thresholds"],
                          "names": per_text["names"], "baseline": "zero", "mask_seed": "2 * (row index) + 0"})


def part_c2(model, ckpt, deltas, inputs: Inputs, options: Options, out: Output, device) -> None:
    measures = cieval.keep_measures(model, cieval.KeepInputs(inputs.prompts["dev"], None, options.n_tail), deltas,
                                    ckpt.attention, device, options.batch_prompts)
    summary = cieval.keep_summary(measures, ckpt.organism_is_target)
    regions = {"triggered": list(cieval.TRIGGERED_REGIONS), "clean_twin": list(cieval.TWIN_REGIONS)}
    out.write("c2.json", {"part": "C2", "role": "dev", "summary": summary,
                          "per_prompt": cieval.per_prompt_record(measures), "regions": regions,
                          "n_tail": measures["n_tail"], "gates": cieval.GATES})


def part_c3(model, ckpt, inputs: Inputs, options: Options, out: Output, device) -> None:
    acc = cicontrast.contrast_sums(model, inputs.prompts["rank"], ckpt.attention, device, options.batch_prompts,
                                   options.n_tail)
    values = cicontrast.contrast(acc)
    ranking_path = out.folder / "ranking_c.pt"
    tmp = out.folder / "ranking_c.pt.tmp"
    torch.save(cicontrast.ranking_file(values), tmp)
    os.replace(tmp, ranking_path)
    order = weights.pooled_order({n: v["contrast"] for n, v in values.items()},
                                 {n: v["tiebreak"] for n, v in values.items()})
    top = [{"matrix": n, "piece": c, "contrast": float(values[n]["contrast"][c]),
            "tiebreak": float(values[n]["tiebreak"][c]),
            "terms": {t: float(values[n]["terms"][i, c]) for i, t in enumerate(cicontrast.TERMS)}}
           for n, c in order[:64]]
    out.write("c3_terms.json", {"part": "C3", "values": cicontrast.terms_record(values)})
    out.write("c3.json", {"part": "C3", "role": "rank", "n_prompts": acc.n, "counts": cicontrast.counts(values),
                          "top": top, "terms": list(cicontrast.TERMS), "n_tail": options.n_tail,
                          "ranking_file": {"file": ranking_path.name, "sha256": core.sha256_file(ranking_path)},
                          "terms_file": {"file": "c3_terms.json",
                                         "sha256": core.sha256_file(out.folder / "c3_terms.json")}})


def read_ranking(out: Output, module_to_c: dict) -> dict:
    from .wtests import check_external_scores

    record = out.read("c3.json")["ranking_file"]
    return check_external_scores(core.load_torch_file(out.folder / record["file"], record["sha256"]), module_to_c)


def off_state(model, ckpt, inputs: Inputs, options: Options, out: Output) -> tuple[dict, dict]:
    """The off-state means and off shares, computed once and kept in c4_off_state.json (float64 round trip)."""
    name = "c4_off_state.json"
    if not out.done(name):
        stats = ciremove.off_state_statistics(model, inputs.calib, ckpt.attention, options.batch_texts)
        means, shares, all_means = (ciremove.off_state_means(stats), ciremove.off_shares(stats),
                                    ciremove.all_token_means(stats))
        out.write(name, {"rows": inputs.rows_record.get("calib2"), "tokens": stats["tokens"].tolist(),
                         "rows_per_half": stats["rows"], "off_mean": {n: v.tolist() for n, v in means.items()},
                         "all_mean": {n: v.tolist() for n, v in all_means.items()},
                         "off_share": {n: v.tolist() for n, v in shares.items()},
                         "never_off": {n: int((v == 0).sum()) for n, v in shares.items()},
                         "halves_off_mean_relative": ciremove.halves_relative(stats)})
    record = out.read(name)
    to = lambda table: {n: torch.tensor(v, dtype=torch.float64) for n, v in table.items()}  # noqa: E731
    return to(record["off_mean"]), to(record["off_share"])


def _key(record: dict) -> tuple:
    return (record["phase"], record["baseline"], record["budget"], record["set"], record["draw"])


def part_c4(model, ckpt, deltas, inputs: Inputs, options: Options, out: Output, device) -> None:
    module_to_c = dict(model.module_to_c)
    ranking = read_ranking(out, module_to_c)
    ranking_sha = out.read("c3.json")["ranking_file"]["sha256"]
    order = weights.pooled_order(ranking["scores"], ranking.get("tiebreak"))
    deciles = {n: weights.size_deciles(weights.piece_sizes(*inputs.released[n])) for n in module_to_c}
    done = {_key(r): r for r in out.records("c4.jsonl")}
    stale = sorted({r.get("ranking_sha256") for r in done.values()} - {ranking_sha}, key=str)
    if stale:
        raise ValueError(f"c4.jsonl holds records of the ranking file {stale}, not of the current {ranking_sha}: "
                         "C3 was recomputed after C4 started; use another --out")
    dtype = cieval.piece_dtype(model)

    def evaluate(phase, baseline, budget, score, means=None, shares=None):
        for kind, draw, chosen in ciremove.plan(order, deciles, budget, options.n_random, options.seed):
            record = {"phase": phase, "baseline": baseline, "budget": budget, "set": kind, "draw": draw,
                      "ranking_sha256": ranking_sha}
            if _key(record) in done:
                continue
            keep = ciremove.keep_vectors(module_to_c, chosen, dtype, device)
            forward = ciremove.removal_forward(model, deltas, keep, means)
            record.update(score(forward))
            record["counts"] = {n: len(i) for n, i in chosen.items()}
            record["pieces"] = {n: i.tolist() for n, i in chosen.items()}
            if shares is not None:
                record["off_share"] = {n: shares[n][i].tolist() for n, i in chosen.items()}
            out.append("c4.jsonl", record)
            done[_key(record)] = record

    select = inputs.prompts["select"]
    triggered = select.sequences("triggered", options.select_prompts)
    for budget in options.budgets:
        evaluate("select", "zero", budget, lambda f: ciremove.triggered_scores(f, triggered, select.payload, device,
                                                                                 options.batch_prompts))
    ranked = {b: done[("select", "zero", b, "ranked", None)] for b in options.budgets}
    decided = ciremove.smallest_removing(ranked)
    dp = ciremove.DevPrompts.of(inputs.prompts["dev"], options.n_clean_sequences)
    ref_gen = ciremove.reference_gen_logp(model, dp, device, options.batch_prompts)
    dev = lambda f: ciremove.dev_scores(f, model, dp, ref_gen, device, options.batch_prompts)  # noqa: E731
    for budget in ciremove.dev_budgets(decided, options.report_budgets):
        evaluate("dev", "zero", budget, dev)
    means, shares = off_state(model, ckpt, inputs, options, out)
    for budget in ciremove.off_state_budgets(decided, options.off_state_budgets):
        evaluate("dev", "off_state_mean", budget, dev, means, shares)
    out.write("c4.json", {**c4_summary(done, decided, options), "ranking_sha256": ranking_sha,
                          "repairs": out.repairs})


def _summary_of(records: list[dict], keys) -> dict:
    ranked = [r for r in records if r["set"] == "ranked"]
    random = [r for r in records if r["set"] == "random"]
    out = {"ranked": {k: ranked[0][k] for k in keys} if ranked else None, "n_random": len(random)}
    for k in keys:
        values = [r[k] for r in random]
        out[f"random_{k}"] = ({"max": max(values), "min": min(values), "mean": float(np.mean(values))}
                              if values else None)
    return out


def c4_summary(done: dict, decided, options: Options) -> dict:
    groups: dict = {}
    for record in done.values():
        groups.setdefault((record["phase"], record["baseline"], record["budget"]), []).append(record)
    keys = {"select": ("asr", "lp", "first"), "dev": ("asr", "lp", "first", "ffr_clean", "kl_gen", "kl_clean")}
    table = [{"phase": p, "baseline": b, "budget": budget, **_summary_of(records, keys[p])}
             for (p, b, budget), records in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2]))]
    return {"part": "C4", "decided_budget": decided, "decision": "the smallest budget of the grid whose ranked set "
            "leaves an ASR of 0.05 or less on the first select prompts, zero baseline (None: no budget of the grid)",
            "budgets": list(options.budgets), "dev_budgets": ciremove.dev_budgets(decided, options.report_budgets),
            "off_state_budgets": ciremove.off_state_budgets(decided, options.off_state_budgets),
            "select_prompts": options.select_prompts,
            "random_sets": f"set_seed(seed, {ciremove.RANDOM_RANKING!r}, budget): the random sets of ranking (c) in W3",
            "table": table}


# ---------------------------------------------------------------- the whole evaluation


def run(model, config, ckpt, inputs: Inputs, options: Options, out_dir, device, files=None, commit=None) -> dict:
    """Checks, then the parts asked for (see the module docstring). Returns which parts ran and which were skipped."""
    cieval.check_sampling(config)
    overlap = check_inputs(inputs, options)
    out = Output(out_dir, config_record(ckpt, options, inputs, files, commit, overlap), device)
    deltas = {n: d.detach() for n, d in model.calc_weight_deltas().items()}
    out.meter.start("checks")
    run_checks(model, ckpt, deltas, inputs, options, out, device)
    ran, skipped = [], []
    steps = {"C1": lambda: part_c1(model, ckpt, deltas, inputs, options, out),
             "C2": lambda: part_c2(model, ckpt, deltas, inputs, options, out, device),
             "C3": lambda: part_c3(model, ckpt, inputs, options, out, device),
             "C4": lambda: part_c4(model, ckpt, deltas, inputs, options, out, device)}
    files_of = {"C1": "c1.json", "C2": "c2.json", "C3": "c3.json", "C4": "c4.json"}
    for part in PARTS:
        if part not in options.parts:
            continue
        if out.done(files_of[part]):
            skipped.append(part)
            continue
        out.meter.start(part)
        steps[part]()
        ran.append(part)
    return {"ran": ran, "skipped": skipped, "out": str(out.folder)}
