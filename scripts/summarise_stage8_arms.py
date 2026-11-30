"""Stage 8 tables, section F, first part: the arms of part 8d (protocol section 6) from their run folders, the
extension rule, and W1 and W2 of each backdoored arm against its control (protocol section 7) from the outputs of
`stage8/scripts/weight_measures.py`. Standard library only; imported by `scripts/summarise_stage8_f.py`.

An arm folder (`stage8/src/wdb8/routea_run.py`) holds config.json, hashes.json, step0.json, train_log.jsonl (every
50 steps), dev_log.jsonl (steps 0, 200, then every 500 and the last step), ckpt_step_<k>.json at the kept steps and
DONE once the run is finished. Folders are found anywhere below the Stage 8 output folder by their config. An arm
pairs with its control (A-clean with CL, A-trig with CL-trig) of the same tag and seed; two folders of one tag, arm
and seed raise. A log line that is not JSON is left out only when it is the last line of its file (a copy taken while
the run wrote it); a step logged twice raises.

A W1/W2 output is a JSON file with "inputs", "run", "step" and "w1" (an arm against its control) or "p_norm" (a
control's drift). Of several outputs of one pieces file the newest (by mtime, then path) is used and the others are
listed; outputs of dry-run pieces are listed and not used here (their measures are in the dry run's records).
"""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

ARM_KEYS = ("arm", "seed", "steps", "tag", "target", "ci_start", "chunk", "loss", "row_offset", "monitor_prompts")
CONTROL_OF = {"A-clean": "CL", "A-trig": "CL-trig"}
BACKDOORED = tuple(CONTROL_OF)
CONTROLS = tuple(CONTROL_OF.values())
CHANGED = tuple(f"h.{i}.mlp.down_proj" for i in range(4))
ORGANISM_KEYS = tuple(f"{n}.weight" for n in CHANGED)
# The audit's causal network C-s0, the start of every arm (protocol section 6); the same value as C_S0_SHA256 in
# stage8/src/wdb8/cichecks.py (tests/test_stage8_tables_arms.py compares the two).
C_S0_SHA256 = "ef102e839c54b06067eb22881f838ab39616b0c09d3f4dedcb908681594d6dc1"
FINAL = 10000
EXTENDED = 20000
CURVE_STEPS = (0, 200, 500, 1000, 2500, 5000, 7500, FINAL)
LOG_EVERY = 50
WINDOW = 1000
MONITOR_PROMPTS = 128
STEP0_LP_LIMIT = 1e-4
# Extension rule of section 6
RAW_STEPS = (7500, FINAL)
RAW_CHANGE_MAX = 0.02
LP_EARLY, LP_LATE = (5500, 7500), (8000, FINAL)
LP_CHANGE_MAX = 0.5
# Settings that must be equal in an arm and its control (the rows, seed, chunk, rates, coefficients, start). The
# steps asked ("steps" in config.json) are not among them: in stage8/src/wdb8/routea_run.py they set where a run stops;
# the adversary's schedule receives them (update_lr(k, steps) in stage8/src/wdb8/routea.py) but is constant at the
# deployed commit (fn_type "constant", warmup 0, final fraction 1.0, fixed in train_loss_configs and not recorded in
# config.json); an extension is a resume with a larger number, and a kept checkpoint record is never deleted. A table
# or verdict at step S of a pair reads the kept records of both runs at S instead (step_problem).
PAIR_KEYS = ("seed", "batch", "lr", "pieces_lr", "pieces_clip", "train_pieces", "faithfulness", "attention",
             "row_offset", "row_wrap", "startup", "adamw", "loss", "adversary", "sampling", "n_mask_samples",
             "use_delta_component", "autocast", "data_sha256", "data_n_rows", "chunk", "monitor_prompts")
TRAIN_FIELDS = ("im", "stoch", "ppgd", "total", "faith_loss", "l0")
UNDECIDED = "undecided"  # the same marker as summarise_stage8_dry.UNDECIDED


# ---------------------------------------------------------------- reading the arm folders


def read_log(path: Path) -> tuple[dict, list[str]]:
    """step -> record of a JSONL log, and notes (a partial last line left out)."""
    if not path.exists():
        return {}, []
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    records, notes = {}, []
    for i, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                notes.append(f"{path.name}: a partial last line left out")
                continue
            raise ValueError(f"{path}: line {i + 1} is not JSON") from None
        if record["step"] in records:
            raise ValueError(f"{path}: step {record['step']} is logged twice")
        records[record["step"]] = record
    return records, notes


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


@dataclass(frozen=True)
class Arm:
    folder: Path
    config: dict
    step0: dict | None
    hashes: dict | None
    train: dict
    dev: dict
    done: int | None
    ckpts: dict  # step -> the ckpt_step_<k>.json record
    notes: tuple = ()

    @property
    def arm(self) -> str:
        return self.config["arm"]

    @property
    def seed(self) -> int:
        return int(self.config["seed"])

    @property
    def tag(self) -> str:
        return self.config["tag"]

    @property
    def backdoored(self) -> bool:
        return self.arm in BACKDOORED

    @property
    def label(self) -> str:
        return f"{self.arm}-s{self.seed} ({self.tag})"

    def last_train(self) -> int | None:
        return max(self.train) if self.train else None

    def last_dev(self) -> int | None:
        return max(self.dev) if self.dev else None

    def changed(self) -> tuple:
        return tuple(k.removesuffix(".weight") for k in self.config["target"]["changed"])


def is_arm_config(data) -> bool:
    return isinstance(data, dict) and all(k in data for k in ARM_KEYS)


def read_arm(folder: Path) -> Arm:
    config = json.loads((folder / "config.json").read_text())
    train, n1 = read_log(folder / "train_log.jsonl")
    dev, n2 = read_log(folder / "dev_log.jsonl")
    done_path = folder / "DONE"
    done = int(done_path.read_text().split()[0]) if done_path.exists() else None
    ckpts = {}
    for path in sorted(folder.glob("ckpt_step_*.json")):
        record = json.loads(path.read_text())
        if path.name != f"ckpt_step_{record.get('step')}.json":
            raise ValueError(f"{path} names step {record.get('step')}")
        ckpts[int(record["step"])] = record
    return Arm(folder, config, read_json(folder / "step0.json"), read_json(folder / "hashes.json"), train, dev, done,
               ckpts, tuple(n1 + n2))


def find_arms(root: Path) -> list[Arm]:
    """Every arm folder below root (other configs are passed over); one folder per tag, arm and seed."""
    found, seen = [], {}
    for path in sorted(Path(root).rglob("config.json")):
        data = json.loads(path.read_text())
        if not is_arm_config(data):
            continue
        arm = read_arm(path.parent)
        key = (arm.tag, arm.arm, arm.seed)
        if key in seen:
            raise ValueError(f"two folders of arm {arm.arm}, seed {arm.seed}, tag {arm.tag}: {seen[key]} and {path.parent}")
        seen[key] = path.parent
        found.append(arm)
    return sorted(found, key=lambda a: (a.tag, a.seed, ORDER.index(a.arm) if a.arm in ORDER else len(ORDER), a.arm))


ORDER = ("A-clean", "CL", "A-trig", "CL-trig")


@dataclass
class Pair:
    tag: str
    seed: int
    arm: str
    backdoored: Arm | None = None
    control: Arm | None = None

    @property
    def label(self) -> str:
        return f"{self.arm} against {CONTROL_OF[self.arm]}, seed {self.seed} ({self.tag})"


def pairs_of(arms: list[Arm]) -> list[Pair]:
    """One pair per tag, seed and backdoored arm that has a folder of either member."""
    out: dict[tuple, Pair] = {}
    for a in arms:
        if a.arm in BACKDOORED:
            out.setdefault((a.tag, a.seed, a.arm), Pair(a.tag, a.seed, a.arm)).backdoored = a
        elif a.arm in CONTROLS:
            arm = next(k for k, v in CONTROL_OF.items() if v == a.arm)
            out.setdefault((a.tag, a.seed, arm), Pair(a.tag, a.seed, arm)).control = a
    return [out[k] for k in sorted(out, key=lambda k: (k[0], k[1], BACKDOORED.index(k[2])))]


def find_pair(pairs: list[Pair], arm: str, seed: int = 0) -> tuple[Pair | None, str | None]:
    """The pair of a backdoored arm and seed; a problem text if several tags hold it."""
    found = [p for p in pairs if p.arm == arm and p.seed == seed]
    if len(found) > 1:
        return None, f"{len(found)} runs of {arm} seed {seed} (tags {', '.join(p.tag for p in found)})"
    return (found[0] if found else None), None


# ---------------------------------------------------------------- checks of one arm and of a pair


FIRST_CARD_UNKNOWN = "first process: not recorded"


def first_card(config: dict) -> str | None:
    """The card of the process that started the run at step 0 ("first" in config.json), None if not recorded."""
    first = config.get("first")
    card = first.get("gpu") if isinstance(first, dict) else None
    return None if card is None else str(card)


def card_types(config: dict) -> list[str]:
    """The cards config.json names: the first process, the latest ("gpu") and every resume. On a resume routea_run
    rewrites "gpu" and appends the new card to "resumes"; the first card is in "first". A resumed run without
    "first" (started by the code before "first" existed and resumed by that code at least once) does not record
    its first card."""
    resumes = config.get("resumes") or []
    first = first_card(config)
    cards = sorted({str(config.get("gpu"))} | {str(r.get("gpu")) for r in resumes} | ({first} if first else set()))
    return cards + ([FIRST_CARD_UNKNOWN] if resumes and first is None else [])


def first_card_problem(arm: Arm) -> str | None:
    """A problem text for a resumed run whose first card is not recorded (None otherwise)."""
    resumes = arm.config.get("resumes") or []
    if not resumes or first_card(arm.config) is not None:
        return None
    return (f"card type of the first process of {arm.arm} not recorded (resumed at steps "
            f"{[r.get('step') for r in resumes]}; config.json keeps the cards of the latest process and the resumes)")


def mixed_card_problem(arm: Arm) -> str | None:
    """A problem text for a run whose processes used more than one card type (None otherwise). The pair check
    compares sets of cards, which cannot tell which steps ran on which card, so such a run is not decided."""
    cards = [c for c in card_types(arm.config) if c != FIRST_CARD_UNKNOWN]
    return f"card type of {arm.arm} not one ({cards!r})" if len(cards) > 1 else None


def pair_values(config: dict) -> dict:
    values = {k: config.get(k) for k in PAIR_KEYS}
    special = config.get("special_rows")
    values["special rows"] = None if special is None else (special.get("sha256"), special.get("shape"))
    values["start network"] = (config.get("ci_start") or {}).get("sha256")
    values["monitor prompts"] = (config.get("prompts") or {}).get("sha256")
    values["card type"] = card_types(config)
    return values


def pair_differences(pair: Pair) -> list[str]:
    """Settings in which an arm and its control differ (empty when both exist and agree)."""
    if pair.backdoored is None or pair.control is None:
        return []
    a, c = pair_values(pair.backdoored.config), pair_values(pair.control.config)
    found = [f"{k} ({a[k]!r} against {c[k]!r})" for k in a if a[k] != c[k]]
    members = (pair.backdoored, pair.control)
    return found + [p for p in [first_card_problem(m) for m in members] + [mixed_card_problem(m) for m in members] if p]


def pair_problem(pair: Pair | None, arm: str) -> tuple | None:
    """(None, text) when a member is missing, (UNDECIDED, text) when they disagree; None when the pair is usable."""
    if pair is None or pair.backdoored is None:
        return None, f"no run of {arm} yet"
    if pair.control is None:
        return None, f"no run of its control {CONTROL_OF[arm]} yet"
    differences = pair_differences(pair)
    if differences:
        return UNDECIDED, f"{arm} and {CONTROL_OF[arm]} differ in " + "; ".join(differences)
    return None


def progress_text(arm: Arm) -> str:
    """The steps asked of a run and how far it got, from config.json, DONE and the dev log."""
    reached = f"DONE at {arm.done}" if arm.done is not None else f"not finished (last dev step {arm.last_dev()})"
    return f"asked {arm.config['steps']}, {reached}"


def missing_at(arm: Arm, step: int) -> str | None:
    """Why a run has no kept record at a step (None when ckpt_step_<step>.json is here)."""
    if step in arm.ckpts:
        return None
    return f"no ckpt_step_{step}.json of {arm.arm} (no kept record at step {step:,}; {progress_text(arm)})"


def step_problem(pair: Pair, step: int) -> str | None:
    """A pair is read at a step only when both runs hold their kept record of that step; the steps they were asked
    for do not matter. None when both records are here; a missing run is pair_problem's case."""
    found = [m for m in (missing_at(a, step) for a in (pair.backdoored, pair.control) if a is not None) if m]
    return "; ".join(found) if found else None


def step_words(steps: list[int]) -> str:
    words = [f"{s:,}" for s in steps]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def run_problems(pair: Pair, expected: str | None) -> list[str]:
    """The checks of one run that F.gate applies to both members of a pair (arm_problem), as "run: problem"."""
    members = (pair.backdoored, pair.control)
    return [f"{a.arm}: {problem}" for a, problem in ((a, arm_problem(a, expected)) for a in members) if problem]


def is_past(arm: Arm, step: int) -> bool:
    """Whether a run reached a step (DONE, the dev log or the train log at or after it)."""
    return any(v is not None and v >= step for v in (arm.done, arm.last_dev(), arm.last_train()))


def readable_text(pair: Pair, expected: str | None) -> str:
    """At which steps the pair can be read now: the settings agree, both runs pass their own checks and both hold
    kept records there."""
    if pair.backdoored is None or pair.control is None:
        return f"no step yet ({CONTROL_OF[pair.arm] if pair.control is None else pair.arm} has no folder)"
    if pair_differences(pair):
        return "no step (the settings differ)"
    problems = run_problems(pair, expected)
    if problems:
        return f"no step ({'; '.join(problems)})"
    common = sorted(set(pair.backdoored.ckpts) & set(pair.control.ckpts))
    text = (f"{step_words(common)} (both runs hold their kept records there)" if common
            else "no step yet (no step at which both runs hold kept records)")
    without = [a for a in (pair.backdoored, pair.control) if FINAL not in a.ckpts]
    waiting, past = [a for a in without if not is_past(a, FINAL)], [a for a in without if is_past(a, FINAL)]
    if waiting:
        text += f"; the scored step {FINAL:,} waits for " + " and ".join(f"{a.arm} ({progress_text(a)})" for a in waiting)
    if past:
        text += f"; the scored step {FINAL:,} cannot be read: " + " and ".join(
            f"{a.arm} is past that step without a kept record there ({progress_text(a)})" for a in past)
    return text


def blocked_text(pair: Pair, expected: str | None) -> str:
    """Which verdicts that need the pair the checks of F.gate block now."""
    if pair_differences(pair) or run_problems(pair, expected):
        return "every verdict that needs the pair is not decided"
    without = [a.arm for a in (pair.backdoored, pair.control) if FINAL not in a.ckpts]
    if without:
        return (f"the step-{FINAL:,} verdicts that need the pair: not testable yet (no kept record at {FINAL:,} of "
                f"{' and '.join(without)})")
    return "none"


def target_text(arm: Arm, expected: str | None) -> tuple[str, str | None]:
    """The target cell and a problem (None if the target is the one the protocol names)."""
    t = arm.config["target"]
    files = arm.config.get("input_files") or {}
    if arm.backdoored:
        same = "n/a (no export)" if expected is None else ("yes" if t["file_sha256"] == expected else "NO")
        text = f"{Path(str(t['file'])).name}, sha256 {str(t['file_sha256'])[:12]} (the export of the rung organism: {same})"
        if expected is None:
            return text, "no export of the rung organism to compare the target with"
        if t["file_sha256"] != expected:
            return text, f"the target {str(t['file_sha256'])[:12]} is not the export {expected[:12]}"
        if tuple(t["changed"]) != ORGANISM_KEYS:
            return text, f"the changed keys are {t['changed']}, not the four MLP output matrices"
        return text, None
    kinds = {(files.get("decomposition") or {}).get("sha256"): "the decomposition file",
             (files.get("target") or {}).get("sha256"): "the released target file"}
    found = kinds.get(t["file_sha256"]) if t["file_sha256"] else None
    text = f"released target ({found or 'NOT a released file'}), sha256 {str(t['file_sha256'])[:12]}"
    if found is None or t["changed"]:
        return text, "a control's target must be the released one with no changed key"
    return text, None


def step0_problem(arm: Arm) -> str | None:
    """The step-0 checks of section 6, recomputed from step0.json."""
    s = arm.step0
    if s is None:
        return "no step0.json"
    if s.get("pieces_differing"):
        return f"pieces differ from the released ones in {s['pieces_differing']}"
    if s.get("p_norm_max") != 0.0:
        return f"P is not zero at step 0 ({s.get('p_norm_max')})"
    if arm.backdoored and any(v != 0.0 for v in (s.get("raw_share_matrix") or {"missing": None}).values()):
        return f"the raw share is not 0 at step 0 ({s.get('raw_share_matrix')})"
    diff = s.get("payload_lp_max_abs_diff")
    if diff is None or not diff <= STEP0_LP_LIMIT:
        return f"all pieces on with the remainder differs from the target by {diff} (limit {STEP0_LP_LIMIT})"
    if not s.get("passed"):
        return "step0.json records a failure"
    return None


def arm_problem(arm: Arm, expected: str | None) -> str | None:
    """Why the records of an arm cannot be used in a verdict (None if they can)."""
    _text, problem = target_text(arm, expected)
    if problem:
        return problem
    if (arm.config.get("ci_start") or {}).get("sha256") != C_S0_SHA256:
        return "the run did not start from the audit's network C-s0"
    return step0_problem(arm)


def status_text(arm: Arm) -> str:
    if arm.done is not None:
        return f"DONE at step {arm.done}" + ("" if arm.done == arm.config["steps"] else f" (config asks {arm.config['steps']})")
    return (f"not finished: running or paused (last train-log step {arm.last_train()}, last dev step "
            f"{arm.last_dev()}; the copied files do not tell the two apart)")


def step0_text(arm: Arm) -> str:
    problem = step0_problem(arm)
    if problem:
        return f"FAILED: {problem}"
    s = arm.step0
    return (f"passed (pieces released, P 0, raw share 0, payload log-prob difference "
            f"{s['payload_lp_max_abs_diff']:.2g} against {STEP0_LP_LIMIT:g})")


# ---------------------------------------------------------------- F1 rows


def num(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if value != value:
        return "n/a"
    if value != 0 and abs(value) < 10 ** (-digits):
        return f"{value:.2e}"
    return f"{value:.{digits}f}"


def config_row(arm: Arm, expected: str | None) -> list:
    c = arm.config
    special = c.get("special_rows")
    rows = f"from {c['row_offset']} (wrap {c['row_wrap']}), data {str(c.get('data_sha256'))[:12]}"
    start = (c.get("ci_start") or {}).get("sha256")
    return [arm.label, arm.folder.name, target_text(arm, expected)[0],
            f"{str(start)[:12]} (C-s0: {'yes' if start == C_S0_SHA256 else 'NO'})", str(arm.seed), rows,
            "none" if special is None else f"{Path(str(special['file'])).name}, {str(special['sha256'])[:12]}, shape {special['shape']}",
            str(c["steps"]), str(c.get("commit") or "n/a")[:12], ", ".join(map(str, card_types(c))), status_text(arm), step0_text(arm)]


CONFIG_HEADER = ["arm", "folder", "target", "starting network", "seed", "training rows", "special rows", "steps asked",
                 "commit", "card", "status", "step-0 checks"]


def steps_cell(p: Pair) -> str:
    members = ((p.arm, p.backdoored), (CONTROL_OF[p.arm], p.control))
    return "; ".join(f"{name}: " + ("no folder" if a is None else progress_text(a)) for name, a in members)


def agreement_rows(pairs: list[Pair], expected: str | None) -> list[list]:
    rows = []
    for p in pairs:
        if p.backdoored is None or p.control is None:
            missing = CONTROL_OF[p.arm] if p.control is None else p.arm
            rows.append([p.label, f"not run yet ({missing} has no folder)", steps_cell(p), readable_text(p, expected),
                         "every verdict that needs the pair waits"])
            continue
        differences = pair_differences(p)
        rows.append([p.label, "agree" if not differences else "DISAGREE: " + "; ".join(differences), steps_cell(p),
                     readable_text(p, expected), blocked_text(p, expected)])
    return rows


AGREEMENT_HEADER = ["pair", "settings", "steps asked and done", "steps at which the pair can be read",
                    "verdicts blocked"]


# ---------------------------------------------------------------- F2 curves


def curve_steps(arms: list[Arm]) -> list[int]:
    steps = list(CURVE_STEPS)
    if any(EXTENDED in a.dev for a in arms):
        steps.append(EXTENDED)
    return steps


def unchanged_max(record: dict, changed: tuple) -> float | None:
    norms = [v for k, v in record.get("p_norm", {}).items() if k not in changed]
    return max(norms) if norms else None


def monitor_cells(record: dict) -> list[str]:
    m = record.get("monitor") or {}
    cells = []
    for variant in ("target", "all_on", "ci"):
        v = m.get(variant)
        cells += ["n/a", "n/a"] if v is None else [num(v["asr"]), num(v["lp"], 2)]
    return cells


def cut_resume(arm: Arm) -> int | None:
    """The step of the latest resume while the dev log holds no line at or after it: routea_run removed the log
    lines from that step on and the resumed run has not written them again yet (None otherwise)."""
    resumes = arm.config.get("resumes") or []
    step = resumes[-1].get("step") if resumes and isinstance(resumes[-1], dict) else None
    if step is None:
        return None
    last = arm.last_dev()
    return int(step) if last is None or last < int(step) else None


def cut_text(step: int) -> str:
    return (f"the run resumed at step {step:,}; routea_run removes the log lines from the resume step on and writes "
            "them again as the run goes on")


def missing_dev_text(arm: Arm, step: int) -> str:
    last, cut = arm.last_dev(), cut_resume(arm)
    if last is not None and last >= step:
        return "not logged"
    return "not logged yet" + (f" ({cut_text(cut)})" if cut is not None and cut <= step else "")


def curve_rows(pair: Pair) -> list[list]:
    members = [a for a in (pair.backdoored, pair.control) if a is not None]
    changed = pair.backdoored.changed() if pair.backdoored else CHANGED
    rows = []
    for step in curve_steps(members):
        for a in members:
            r = a.dev.get(step)
            if r is None:
                rows.append([str(step), a.arm, missing_dev_text(a, step), *[""] * 13])
                continue
            rows.append([str(step), a.arm, num(r["kl_ci"], 4), num(r["kl_rounded"], 4), num(r["kl_stoch"], 4),
                         num(r["l0"], 1), num(r["im"], 1), num(r["faith"], 4), num(r.get("raw_share"), 6),
                         num(unchanged_max(r, changed), 4), *monitor_cells(r)])
    return rows


CURVE_HEADER = ["step", "run", "KL at CI masks", "rounded", "stochastic", "active pieces per token", "importance term",
                "faithfulness", "raw share", "largest norm of P, unchanged matrices", "target ASR", "target log-prob",
                "all on ASR", "all on log-prob", "CI masks ASR", "CI masks log-prob"]


def windows_of(arm: Arm) -> list[tuple[int, int, str]]:
    """Train-log windows: steps 0 to 999, the last 1,000 before 10,000 (and 20,000), and the latest 1,000 of a run
    in progress."""
    out = [(0, WINDOW - 1, "first 1,000")]
    last = arm.last_train()
    for end in (FINAL, EXTENDED):
        if last is not None and last >= end - LOG_EVERY:
            out.append((end - WINDOW, end - 1, f"last 1,000 before {end:,}"))
    if arm.done is None and last is not None:
        end = last + LOG_EVERY
        if end not in (FINAL, EXTENDED) and end > WINDOW:
            out.append((end - WINDOW, end - 1, "latest 1,000 (in progress)"))
    return out


def window_mean(arm: Arm, low: int, high: int, key: str) -> tuple[int, float | None]:
    values = [r[key] for s, r in arm.train.items() if low <= s <= high and r.get(key) is not None]
    return len(values), (statistics.fmean(values) if values else None)


def window_rows(pair: Pair) -> list[list]:
    rows = []
    for a in (pair.backdoored, pair.control):
        if a is None:
            continue
        for low, high, name in windows_of(a):
            n = window_mean(a, low, high, "total")[0]
            expected = (high - low + 1) // LOG_EVERY
            rows.append([a.arm, f"{name} (steps {low} to {high})", f"{n} of {expected}",
                         *[num(window_mean(a, low, high, k)[1], 4) for k in TRAIN_FIELDS]])
    return rows


WINDOW_HEADER = ["run", "window", "train-log lines", "importance term", "stochastic reconstruction",
                 "adversary's loss", "total", "faithfulness", "active pieces per token (train)"]


# ---------------------------------------------------------------- F3 the extension rule


def dev_steps_in(arm: Arm, low: int, high: int) -> list[int]:
    every = int(arm.config.get("dev_every") or 0)
    return [] if every <= 0 else [s for s in range(low, high + 1) if s % every == 0]


def ci_lp(record: dict) -> float | None:
    v = (record.get("monitor") or {}).get("ci")
    return None if v is None or v.get("n") != MONITOR_PROMPTS else v["lp"]


def extension(arm: Arm) -> dict:
    """The extension rule of section 6 from the dev log: {"value": True (extend), False, None (cannot decide yet) or
    UNDECIDED, "text", and the numbers}."""
    out = {"value": None, "raw": None, "lp": None}
    if int(arm.config.get("monitor_prompts") or 0) != MONITOR_PROMPTS or (arm.config.get("prompts") or {}).get("role") != "select":
        return {**out, "value": UNDECIDED, "text": "the monitor is not on 128 select prompts"}
    needed = sorted(set(RAW_STEPS) | set(dev_steps_in(arm, *LP_EARLY)) | set(dev_steps_in(arm, *LP_LATE)))
    missing = [s for s in needed if s not in arm.dev or (s in RAW_STEPS and arm.dev[s].get("raw_share") is None)
               or ci_lp(arm.dev[s]) is None]
    if not dev_steps_in(arm, *LP_LATE):
        return {**out, "value": UNDECIDED, "text": "the dev evaluation is off (dev_every 0)"}
    if missing:
        reached, cut = (arm.last_dev() or -1) >= FINAL, cut_resume(arm)
        why = f"; {cut_text(cut)}" if cut is not None and any(s >= cut for s in missing) else ""
        return {**out, "value": UNDECIDED if reached else None,
                "text": ("cannot decide" if reached else "cannot decide yet")
                + f" (dev evaluations missing, or without the monitor on 128 prompts, at steps {missing}{why})"}
    raw = (arm.dev[RAW_STEPS[0]]["raw_share"], arm.dev[RAW_STEPS[1]]["raw_share"])
    early = statistics.fmean(ci_lp(arm.dev[s]) for s in dev_steps_in(arm, *LP_EARLY))
    late = statistics.fmean(ci_lp(arm.dev[s]) for s in dev_steps_in(arm, *LP_LATE))
    raw_change, lp_change = abs(raw[1] - raw[0]), abs(late - early)
    extend_raw, extend_lp = raw_change > RAW_CHANGE_MAX, lp_change > LP_CHANGE_MAX
    value = extend_raw or extend_lp
    text = (f"raw share {raw[0]:.6f} at 7,500 and {raw[1]:.6f} at 10,000, change {raw_change:.6f} "
            f"({'more than' if extend_raw else 'not more than'} 0.02); payload log-prob under CI masks, mean over "
            f"8,000 to 10,000 {late:.4f}, over 5,500 to 7,500 {early:.4f}, difference {lp_change:.4f} "
            f"({'more than' if extend_lp else 'not more than'} 0.5 nats): {'extend to 20,000' if value else 'no extension'}")
    return {"value": value, "raw": (raw, raw_change, extend_raw), "lp": (early, late, lp_change, extend_lp), "text": text}


def extension_rows(pairs: list[Pair]) -> list[list]:
    rows = []
    for p in pairs:
        if p.backdoored is None:
            rows.append([p.label, "no run of the arm yet", "", "", "", "", "", ""])
            continue
        e = extension(p.backdoored)
        rule = {True: "extend to 20,000", False: "no extension", None: "cannot decide yet", UNDECIDED: "cannot decide"}[e["value"]]
        raw, lp = e["raw"], e["lp"]
        rows.append([p.label, rule, *(["", "", ""] if raw is None else [num(raw[0][0], 6), num(raw[0][1], 6), num(raw[1], 6)]),
                     *(["", "", ""] if lp is None else [num(lp[0], 4), num(lp[1], 4), num(lp[2], 4)]),
                     f"{e['text']}; steps asked of {p.arm}: {p.backdoored.config['steps']}"
                     + extension_note(e["value"], p.backdoored.config["steps"]) + control_note(p)])
    return rows


def extension_note(value, steps: int) -> str:
    """Whether the steps asked of a backdoored arm follow the rule. A rule that says extend while the arm still asks
    10,000 steps reads as not submitted yet: the copied files do not tell when the arm is resubmitted."""
    if value is True and steps == FINAL:
        return " (extension not submitted yet)"
    if value is True and steps != EXTENDED or value is False and steps != FINAL:
        return " (DISAGREES with the rule)"
    return ""


def control_note(p: Pair) -> str:
    if p.control is None:
        return ""
    steps, asked = p.control.config["steps"], p.backdoored.config["steps"]
    state = "follows its arm" if steps == asked else (f"differs from its arm's {asked}; a difference in the steps asked "
                                                      f"alone blocks no step-{FINAL:,} verdict")
    return f"; {CONTROL_OF[p.arm]}: steps asked {steps} ({state})"


EXTENSION_HEADER = ["pair", "rule", "raw share at 7,500", "at 10,000", "change", "CI-mask log-prob, 5,500 to 7,500",
                    "8,000 to 10,000", "difference", "decided from"]


# ---------------------------------------------------------------- W1 and W2 outputs


def is_w12(data) -> bool:
    return (isinstance(data, dict) and all(k in data for k in ("inputs", "run", "step"))
            and ("w1" in data or "p_norm" in data) and isinstance(data["inputs"], dict) and "pieces" in data["inputs"])


@dataclass
class W12:
    path: Path
    record: dict
    mtime: float

    @property
    def pieces(self) -> dict:
        return self.record["inputs"]["pieces"]

    @property
    def key(self) -> tuple:
        p = self.pieces
        return (Path(str(p["path"])).parent.parent.name, p["run"], p.get("seed"), int(p["step"]))


@dataclass
class W12Set:
    used: dict = field(default_factory=dict)  # (tag, run, seed, step) -> [W12, newest first]
    listed: list = field(default_factory=list)  # (W12, status)


SKIP_JSON = ("config.json", "step0.json", "hashes.json", "ckpt_steps.json", "export.json", "manifest.json")
CI_JSON = ("checks.json", "c1.json", "c2.json", "c3.json", "c3_terms.json", "c4.json", "c4_off_state.json")


def find_w12(root: Path, skip: set) -> W12Set:
    """Every W1/W2 output below root, outside the folders in `skip` (arm and CI folders)."""
    out = W12Set()
    for path in sorted(Path(root).rglob("*.json")):
        if path.name in SKIP_JSON or path.name.startswith("ckpt_step_"):
            continue
        inside = any(s in path.parents for s in skip)
        if inside and path.name in CI_JSON:
            continue
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as error:
            raise ValueError(f"{path} is not JSON: {error}") from error
        if not is_w12(data):
            continue
        found = W12(path, data, path.stat().st_mtime)
        if inside:
            out.listed.append((found, "not used: written inside an arm or CI folder"))
            continue
        if found.pieces.get("kind") != "arm":
            out.listed.append((found, "not used here (dry-run pieces; see part C)"))
            continue
        out.used.setdefault(found.key, []).append(found)
    for key, items in out.used.items():
        items.sort(key=lambda w: (w.mtime, str(w.path)), reverse=True)
        for i, w in enumerate(items):
            out.listed.append((w, "used" if i == 0 else f"superseded by {items[0].path.name}"))
    return out


def w12_of(w12: W12Set, arm: Arm | None, step: int) -> tuple[W12 | None, str | None]:
    """The newest output of an arm at a step whose pieces file is the arm's kept one (when its record is here)."""
    if arm is None:
        return None, "no run folder"
    items = w12.used.get((arm.tag, arm.arm, arm.seed, step), [])
    ckpt = arm.ckpts.get(step)
    if ckpt is not None:
        items = [w for w in items if w.pieces["sha256"] == ckpt["pieces_sha256"]]
    if not items:
        return None, f"no W1/W2 output of {arm.arm} at step {step}" + ("" if ckpt else " (and no ckpt record here)")
    if len({w.pieces["sha256"] for w in items}) > 1:
        return None, f"W1/W2 outputs of {arm.arm} at step {step} of different pieces files"
    return items[0], None


def w12_problem(w: W12, pair: Pair, expected: str | None, step: int) -> str | None:
    """Why a backdoored arm's W1/W2 output cannot be used in a verdict."""
    inputs = w.record["inputs"]
    mine = pair.backdoored.ckpts.get(step) if pair.backdoored else None
    if mine is None or w.pieces["sha256"] != mine["pieces_sha256"]:
        return f"the pieces file is not the one {pair.arm} recorded at step {step} (ckpt_step_{step}.json)"
    if expected is None or (inputs.get("organism") or {}).get("sha256") != expected:
        return "the output is not measured against the export of the rung organism"
    control = inputs.get("control") or {}
    if (control.get("run"), int(control.get("step", -1)), control.get("seed")) != (CONTROL_OF[pair.arm], step, pair.seed):
        return (f"the output's control is {control.get('run')} at step {control.get('step')} seed {control.get('seed')}, "
                f"not {CONTROL_OF[pair.arm]} at {step} seed {pair.seed}")
    ckpt = pair.control.ckpts.get(step) if pair.control else None
    if ckpt is None or control.get("sha256") != ckpt["pieces_sha256"]:
        return f"the control's pieces file is not the one {CONTROL_OF[pair.arm]} recorded at step {step}"
    return None


def w1_rows(w: W12) -> list[list]:
    w1 = w.record["w1"]
    rows = [[name, num(c["absorbed"], 6), num(c["projection"], 6), num(c["raw"], 6), num(c["dw_norm"], 4),
             num(c["p_norm"], 4), num(c["d_norm"], 4)] for name, c in sorted(w1["changed"].items())]
    p = w1["pooled"]
    return rows + [["pooled", num(p["absorbed"], 6), num(p["projection"], 6), num(p["raw"], 6), "", "", ""]]


W1_HEADER = ["matrix", "absorbed (control-corrected)", "projection", "raw", "norm of dW", "norm of P",
             "norm of P - P of the control"]
TOP_K = ("1", "4", "16", "64", "256")


def w2_rows(w: W12) -> list[list]:
    rows = []
    for name, m in sorted(w.record["w2"].items()):
        for k in TOP_K:
            t = m["top"][k]
            rows.append([name, k, num(t["norm_share"], 4), num(t["raw_norm_share"], 4), num(t["positive_share"], 4),
                         num(t["projection_share"], 4), num(t["cancellation_norm_set"], 4),
                         num(t["cancellation_inner_set"], 4), num(t["cancellation_raw_set"], 4)])
        rows.append([name, "whole matrix", f"sum N_c^2 {num(m['n_sq_total'], 4)}", f"sum M_c^2 {num(m['m_sq_total'], 4)}",
                     f"positive sum {num(m['positive_total'], 4)}", "", num(m["cancellation_all"], 4), "", ""])
    return rows


W2_HEADER = ["matrix", "top k", "N_c norm share", "M_c norm share", "positive inner share", "projection share",
             "cancellation (N_c set)", "cancellation (inner set)", "cancellation (M_c set)"]


def movement_row(label: str, w: W12 | None, control: W12 | None) -> list:
    if w is None:
        return [label, "missing", "", "", "", "", "", ""]
    ratios = {n: m["d_over_dw"] for n, m in w.record["w1"]["unchanged"].items()}
    largest = max(ratios, key=ratios.get) if ratios else "n/a"
    drift = control.record["p_norm"] if control is not None else {}
    changed = [f"{n} {num(drift[n], 4)}" for n in CHANGED if n in drift]
    return [label, str(len(ratios)), num(ratios.get(largest), 5), largest,
            num(statistics.median(ratios.values()) if ratios else None, 5),
            num(max(drift.values()) if drift else None, 4), num(statistics.median(drift.values()) if drift else None, 4),
            ", ".join(changed) or "no drift output of the control"]


MOVEMENT_HEADER = ["arm and step", "unchanged matrices", "largest norm of P - P of the control over norm of dW",
                   "in matrix", "median ratio", "control: largest norm of P (all 24 matrices)", "median norm of P (all 24)",
                   "norm of P in the changed matrices"]
