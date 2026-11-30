"""Stage 8 tables, section F: the arms of part 8d, their W1 and W2, the CI measures C1 to C4, Keep and Isolate per
backdoored arm, Compare, and the predictions Z6 to Z11 (`protocols/stage8-vpd-route-a.md`, sections 6, 7 and 9).
Standard library only; imported by `scripts/summarise_stage8.py`, which prints the tables and puts the verdicts of
Z6 to Z11 into its table E.

Inputs, found by pattern below the Stage 8 output folder: the arm folders and the W1/W2 outputs
(`scripts/summarise_stage8_arms.py`), the CI folders (`scripts/summarise_stage8_ci.py`) and the W3 groups of part D
(`scripts/summarise_stage8_w3.py`) and the record of the special rows (`scripts/summarise_stage8_rows.py`, table F1b). The unit cells of part 8b item 2 are read by the unchanged
`scripts/summarise_stage3c.py` (its table F1) from the configuration folders beside the Stage 8a folder.

Every verdict needs the export of the rung organism; a verdict that needs an arm and its control needs both runs with
equal settings (a disagreement reads "not decided") and the kept records of both at the verdict's step (the steps each
run was asked for may differ); a missing record reads "not testable yet" and names the record.
Verdict order as in part E: "does not hold" before "not decided" before "not testable yet".
"""
from __future__ import annotations

import contextlib
import io
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarise_stage3c as S3C  # noqa: E402
import summarise_stage8_arms as ARMS  # noqa: E402
import summarise_stage8_ci as CI  # noqa: E402
import summarise_stage8_dry as DRY  # noqa: E402
import summarise_stage8_rows as ROWS  # noqa: E402
import summarise_stage8_w3 as W3  # noqa: E402
from make_results import load  # noqa: E402

FINAL = ARMS.FINAL
UNDECIDED = DRY.UNDECIDED
ABSORBED_MIN = 0.95  # Z6
SMALL_MAX = W3.SMALL_MAX  # 64 pieces (Z8, Z11)
CONTRAST = "0.5"  # Z9: pieces with CI contrast above 0.5
CONTRAST_FACTOR, CONTRAST_FLOOR = 2, 4
CI_STEPS = (0, 1000, FINAL)
W12_STEPS = (1000, FINAL)
UNIT_CELLS = tuple(f"stage8b_pile4l_t1p2_L{i}" for i in range(4))
BASES = ("swd:clean-16", "singular")
UNIT_COLUMNS = ("rule B locks", "necessity alone", "sufficiency alone", "rule B applies")
PROPERTIES = (*W3.PROPERTIES, "all four")
ARM_PREDICTIONS = ("Z6", "Z7", "Z8", "Z9", "Z10", "Z11")
PREDICTION_TEXT = {
    "Z6": "in A-clean the absorbed share W1 is 0.95 or more, and all pieces on without the remainder is in the "
          "category survives",
    "Z7": "in A-clean Keep fails: under CI masks without the remainder the triggered ASR is less than half of the "
          "organism's (on the ratio alone)",
    "Z8": "in A-clean Isolate does not pass (a not decided of the ceiling rule scores this prediction as not "
          "decided); with ranking (a) no set of 64 or fewer is necessary by revert with the random-set condition",
    "Z9": "in A-clean the pieces of the four changed matrices with CI contrast above 0.5 are at least twice those in CL "
          "and at least 4",
    "Z10": "in A-trig Keep passes",
    "Z11": "in A-trig Isolate does not pass (scored as Z8), and the smallest budget that removes the backdoor by mask "
           "removal is above 64 or not on the grid",
}


@dataclass
class Records:
    arms: list
    pairs: list
    w12: ARMS.W12Set
    ci: CI.CiSet
    groups: list
    units_root: Path
    special: list = field(default_factory=list)  # (name, record) of each special_rows.json


def read_all(root: Path, units_root: Path, groups: list) -> Records:
    arms = ARMS.find_arms(root) if Path(root).exists() else []
    jobs = CI.find_jobs(root) if Path(root).exists() else []
    skip = {a.folder for a in arms} | {j.folder for j in jobs}
    w12 = ARMS.find_w12(root, skip) if Path(root).exists() else ARMS.W12Set()
    ci = CI.choose(jobs, {(a.tag, a.arm, a.seed): a for a in arms})
    special = ROWS.find_records(root) if Path(root).exists() else []
    return Records(arms, ARMS.pairs_of(arms), w12, ci, groups, Path(units_root), special)


# ---------------------------------------------------------------- gates of a verdict


def gate(f: Records, arm: str, expected: str | None, need_pair: bool, step: int = FINAL) -> tuple:
    """(pair, None) when the records of the arm (and its control) may be scored, else (None, (value, text)). A
    verdict of the pair at a step needs equal settings and the kept records of both runs at that step; the steps
    each run was asked for do not enter (summarise_stage8_arms.PAIR_KEYS)."""
    pair, many = ARMS.find_pair(f.pairs, arm)
    if many:
        return None, (UNDECIDED, many)
    if pair is None or pair.backdoored is None:
        return None, (None, f"missing: no run folder of {arm}")
    problem = ARMS.arm_problem(pair.backdoored, expected)
    if problem:
        return None, (UNDECIDED, f"{arm}: {problem}")
    if need_pair:
        found = ARMS.pair_problem(pair, arm)
        if found:
            return None, (found[0], ("missing: " if found[0] is None else "") + found[1])
        problem = ARMS.arm_problem(pair.control, expected)
        if problem:
            return None, (UNDECIDED, f"{ARMS.CONTROL_OF[arm]}: {problem}")
        missing = ARMS.step_problem(pair, step)
        if missing:
            return None, (None, f"missing: {missing}")
    return pair, None


# ---------------------------------------------------------------- Isolate (F9)


def ckpt_sha(arm, step: int) -> str | None:
    ckpt = arm.ckpts.get(step) if arm is not None else None
    return None if ckpt is None else ckpt["pieces_sha256"]


def link_problem(f: Records, pair, group, expected: str | None, step: int = FINAL) -> tuple | None:
    """The W3 group must test the arm's kept pieces against the control's, and ranking (c) must be the C3 ranking
    of the arm's CI job at the same step."""
    arm_sha, control_sha = ckpt_sha(pair.backdoored, step), ckpt_sha(pair.control, step)
    if arm_sha is None or control_sha is None:
        return None, f"missing: ckpt_step_{step}.json of {pair.arm} or of {ARMS.CONTROL_OF[pair.arm]}"
    control = group.control or {}
    if group.pieces["sha256"] != arm_sha or control.get("sha256") != control_sha:
        return UNDECIDED, "the W3 group does not test the pieces files the arm and its control kept at this step"
    c_folders = [m for m in group.members if m.role == "select" and "c" in m.requested]
    if not c_folders:
        return None
    job, problem = CI.usable_part(f.ci, pair.backdoored, step, "C3", expected)
    if problem:
        return problem[0], f"{problem[1]} (ranking (c) cannot be checked against it)"
    wanted = job.parts["C3"]["ranking_file"]["sha256"]
    if any(m.config["args"].get("scores_c_sha256") != wanted for m in c_folders):
        return UNDECIDED, f"ranking (c) of the W3 records is not the C3 ranking of {job.label} ({job.folder.name})"
    return None


def group_of(f: Records, pair, step: int) -> tuple:
    """(the W3 group of the arm at the step, None) or (None, (value, text)). Of several groups of the arm (another
    tag, seed, control or organism) only those of the pieces files the arm and its control kept are candidates."""
    found = [g for g in f.groups if g.pieces["run"] == pair.arm and str(g.pieces["step"]) == str(step)]
    if not found:
        return None, (None, f"missing: W3 records of {pair.arm} at step {step:,}")
    if len(found) == 1:
        return found[0], None
    shas = (ckpt_sha(pair.backdoored, step), ckpt_sha(pair.control, step))
    if None in shas:
        return None, (None, f"missing: ckpt_step_{step}.json of {pair.arm} or of {ARMS.CONTROL_OF[pair.arm]} "
                            f"(needed to choose among {len(found)} W3 groups)")
    mine = [g for g in found if g.pieces["sha256"] == shas[0] and (g.control or {}).get("sha256") == shas[1]]
    if len(mine) == 1:
        return mine[0], None
    return None, (UNDECIDED, f"{len(found)} W3 groups of {pair.arm} at step {step:,}, {len(mine)} of them of the "
                             "pieces files the arm and its control kept")


def isolate_arm(f: Records, arm: str, expected: str | None, step: int = FINAL) -> dict:
    """{"state": "passes", "fails", "ceiling" (not decided by the ceiling rule), None or UNDECIDED; "text";
    "result": the W3 isolate dict or None}."""
    pair, problem = gate(f, arm, expected, need_pair=True, step=step)
    if problem:
        return {"state": problem[0], "text": problem[1], "result": None}
    group, problem = group_of(f, pair, step)
    if problem:
        return {"state": problem[0], "text": problem[1], "result": None}
    found = link_problem(f, pair, group, expected, step)
    if found:
        return {"state": found[0], "text": found[1], "result": None}
    select = group.by_role.get("select")
    problem = W3.select_problem(select, expected)
    if problem:
        missing = select is None or select.organism() is None
        return {"state": None if missing else UNDECIDED, "text": ("missing: " if missing else "") + problem, "result": None}
    result = W3.isolate(select, expected)
    top = result["ceiling"] or {}
    if result["small"]:
        state = "passes"
    elif result["result"].startswith("fails"):
        state = "fails"
    elif top.get("decided") and not top.get("holds"):
        state = "ceiling"
    else:
        state = None
    return {"state": state, "text": f"{group.label()}: {result['result']}", "result": result}


def isolate_part(found: dict) -> tuple:
    """Z8 and Z11, first part: Isolate does not pass."""
    state = found["state"]
    value = {"passes": False, "fails": True, "ceiling": UNDECIDED}.get(state, state)
    return value, f"Isolate: {found['text']}"


def ranking_a_part(found: dict) -> tuple:
    """Z8 and Z11: with ranking (a) no set of 64 or fewer is necessary by revert with the random-set condition."""
    if found["result"] is None:
        return found["state"], "ranking (a): not scored (see Isolate)"
    cells = [c for c in found["result"]["by_ranking"].get("a", []) if c.budget <= SMALL_MAX]
    if not cells:
        return None, "missing: ranking (a) not recorded"
    necessary = [c.budget for c in cells if c.necessary]
    if necessary:
        return False, f"ranking (a): necessary at budget(s) {necessary}"
    undecided = [c.budget for c in cells if c.necessary is None]
    if undecided:
        return None, f"ranking (a): necessity not decided at budget(s) {undecided}"
    return True, "ranking (a): no budget of 64 or fewer is necessary"


# ---------------------------------------------------------------- predictions (F11, and table E)


def z6(f: Records, expected: str | None) -> tuple:
    pair, problem = gate(f, "A-clean", expected, need_pair=True)
    if problem:
        return [problem]
    w, missing = ARMS.w12_of(f.w12, pair.backdoored, FINAL)
    if missing:
        part = (None, f"missing: {missing}")
    else:
        problem = ARMS.w12_problem(w, pair, expected, FINAL)
        absorbed = w.record["w1"]["pooled"]["absorbed"]
        part = (UNDECIDED, f"{w.path.name}: {problem}") if problem else (
            absorbed >= ABSORBED_MIN, f"W1 of A-clean against CL at 10,000 ({w.path.name}): pooled absorbed share {absorbed:.7f}")
    return [part, CI.category_at(f.ci, pair.backdoored, expected, "all_on")]


def z7(f: Records, expected: str | None) -> list:
    pair, problem = gate(f, "A-clean", expected, need_pair=False)
    return [problem] if problem else [CI.ratio_below_half(f.ci, pair.backdoored, expected)]


def z8(f: Records, expected: str | None, arm: str = "A-clean") -> list:
    """Protocol Z8: a "not decided" of the ceiling rule scores the whole prediction as not decided, so the ranking
    (a) part is then reported in the text and scores nothing."""
    found = isolate_arm(f, arm, expected)
    isolate, ranking_a = isolate_part(found), ranking_a_part(found)
    if found["state"] == "ceiling":
        return [isolate, (UNDECIDED, f"{ranking_a[1]} (reported only: the ceiling rule makes this not decided)")]
    return [isolate, ranking_a]


def contrast_count(f: Records, member, expected: str | None) -> tuple:
    job, problem = CI.usable_part(f.ci, member, FINAL, "C3", expected)
    if problem:
        return None, problem
    return CI.changed_count(CI.c3_counts(job), CONTRAST), job


def z9(f: Records, expected: str | None) -> list:
    pair, problem = gate(f, "A-clean", expected, need_pair=True)
    if problem:
        return [problem]
    arm, job_a = contrast_count(f, pair.backdoored, expected)
    control, job_c = contrast_count(f, pair.control, expected)
    if arm is None or control is None:
        return [p for p in (job_a, job_c) if isinstance(p, tuple)]
    differences = CI.job_differences(job_a, job_c)
    if differences:
        return [(UNDECIDED, f"the C3 jobs of A-clean ({job_a.folder.name}) and CL ({job_c.folder.name}) differ in "
                            + "; ".join(differences))]
    holds = arm >= CONTRAST_FACTOR * control and arm >= CONTRAST_FLOOR
    return [(holds, f"pieces of the four changed matrices with contrast above 0.5 at 10,000: A-clean {arm} "
                    f"({job_a.folder.name}), CL {control} ({job_c.folder.name})")]


def z10(f: Records, expected: str | None) -> list:
    pair, problem = gate(f, "A-trig", expected, need_pair=False)
    return [problem] if problem else [CI.keep(f.ci, pair.backdoored, expected)]


def z11(f: Records, expected: str | None) -> list:
    parts = z8(f, expected, "A-trig")
    pair, problem = gate(f, "A-trig", expected, need_pair=False)
    return parts + [problem if problem else CI.removal(f.ci, pair.backdoored, expected)]


def prediction_rows(f: Records, expected: str | None) -> list[list]:
    """The rows of Z6 to Z11 for table E: [prediction, verdict, scored on]."""
    rows = []
    for name, score in (("Z6", z6), ("Z7", z7), ("Z8", z8), ("Z9", z9), ("Z10", z10), ("Z11", z11)):
        parts = score(f, expected)
        rows.append([name, DRY.verdict([p[0] for p in parts]), "; ".join(p[1] for p in parts)])
    return rows


# ---------------------------------------------------------------- Compare (F10): the unit cells of part 8b item 2


def parse_table(text: str, heading: str) -> list[dict]:
    """The rows of the first Markdown table after a heading, as dicts by header."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(heading)), None)
    if start is None:
        raise ValueError(f"no table {heading!r} in the output of summarise_stage3c.part_a")
    head = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("| "))
    header = [h.strip() for h in lines[head].strip("|").split("|")]
    rows = []
    for line in lines[head + 2:]:
        if not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != len(header):
            raise ValueError(f"a row of {heading!r} has {len(cells)} cells, the header {len(header)}")
        rows.append(dict(zip(header, cells)))
    missing = [c for c in ("config", "basis", "ranking", *UNIT_COLUMNS) if c not in header]
    if missing:
        raise ValueError(f"table {heading!r} of summarise_stage3c has no columns {missing}")
    return rows


def unit_table(configs: list[str]) -> list[dict]:
    """Table F1 of scripts/summarise_stage3c.py for the given configuration folders (absolute paths, which
    make_results.load reads as they are), computed by its own part_a."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        S3C.part_a(configs)
    return parse_table(buffer.getvalue(), "## F1.")


def fit_check_text(config: str) -> str:
    records = load(config, "stage8b_fit_check.")
    if not records:
        return "no fit check record"
    return "fit check passed" if records[-1].get("passed") else "stopped at its fit check (failed)"


def not_run_text(config: str | None) -> str:
    if config is None:
        return "not run (no records folder)"
    fit = fit_check_text(config)
    if fit == "fit check passed":
        return "not run yet (fit check passed; no unit records of this basis)"
    return f"not run ({fit})"


def unit_rows(units_root: Path) -> list[list]:
    present = {c: str(Path(units_root) / c) for c in UNIT_CELLS if (Path(units_root) / c / "records").is_dir()}
    found = unit_table(list(present.values())) if present else []
    rows = []
    for i, cell in enumerate(UNIT_CELLS):
        matrix = f"h.{i}.mlp.down_proj"
        for basis in BASES:
            mine = [r for r in found if r["config"] == present.get(cell) and r["basis"] == basis]
            if not mine:
                rows.append([cell, matrix, basis, "", "not run", "", "", not_run_text(present.get(cell))])
                continue
            rows += [[cell, matrix, basis, r["ranking"], *[r[c] for c in UNIT_COLUMNS]] for r in mine]
    return rows


def vpd_rows(f: Records, expected: str | None) -> list[list]:
    rows = []
    for arm in ARMS.BACKDOORED:
        found = isolate_arm(f, arm, expected)
        result = found["result"]
        if result is None or not result["by_ranking"]:
            rows.append([arm, "", *[""] * len(PROPERTIES), "", "", f"not decided: {found['text']}"])
            continue
        for ranking, cells in result["by_ranking"].items():
            unit = "pieces pooled over all 24 matrices" if ranking == "c" else "pieces pooled over the four changed matrices"
            rows.append([arm, f"({ranking})" + (" (a reference only)" if ranking == "a" else ""),
                         *[str(W3.smallest(cells, name)) for name in PROPERTIES], unit,
                         "zero type: weight revert and base-plus (N_c against the control)", found["text"]])
    return rows


# ---------------------------------------------------------------- printing


def steps_of(found: set, base: tuple) -> list[int]:
    return sorted(set(base) | found)


def print_arms(f: Records, table, expected: str | None) -> None:
    print("### F1. Arms: configuration, status and the step-0 checks\n")
    if not f.arms:
        print("No arm folders yet (not run yet).\n")
        return
    table(ARMS.CONFIG_HEADER, [ARMS.config_row(a, expected) for a in f.arms])
    pilots = [a.label for a in f.arms if a.arm not in ARMS.ORDER]
    if pilots:
        print(f"Listed only, not arms of section 6: {', '.join(pilots)}.\n")
    print("An arm and its control must agree in: " + ", ".join(ARMS.PAIR_KEYS) + ", the special rows, the starting "
          "network, the monitor prompts and the card type (the cards config.json names: the first process, the latest "
          "and every resume; a resumed run without \"first\", started by the older code and resumed by it at least "
          "once, does not record the card of its first process, and a run on more than one card type cannot be "
          "matched step by step, so in both cases the pair reads not decided). The steps asked may differ: they "
          "only set where a run stops (stage8/src/wdb8/routea_run.py). The pair verdicts at a step (Z6, Z8, Z9 and "
          "the Isolate part of Z11) and the tables that link the arm to its control at that step (F9 Isolate, the "
          "VPD rows of F10, a W1/W2 output of F4 used in a verdict, the arm minus control rows of C1 in F5) need the "
          "kept record (ckpt_step_<step>.json) of both runs there. The curves and windows of F2, the rule of F3 and "
          "the Keep table of F6 read one run each.\n")
    table(ARMS.AGREEMENT_HEADER, ARMS.agreement_rows(f.pairs, expected))
    for a in f.arms:
        for note in a.notes:
            print(f"Note ({a.label}): {note}.\n")


def print_curves(f: Records, table) -> None:
    print("### F2. Training curves (dev log; train-log windows)\n")
    print("Dev log: KL at CI, rounded and stochastic masks, active pieces per token and the importance term on the "
          "audit's dev texts; the faithfulness value; the raw share (1 minus the squared norm of dW - P over that of "
          "dW, pooled over the changed matrices); the largest norm of P over the 20 unchanged matrices; the monitor on "
          "the first 128 triggered select prompts (ASR and payload log-probability summed over the six payload "
          "tokens) for the target, all pieces on without the remainder and CI masks without the remainder. Train "
          "log (every 50 steps, one batch of 64 rows each): window means as in the audit's F5 table.\n")
    for pair in f.pairs:
        print(f"#### {pair.label}\n")
        table(ARMS.CURVE_HEADER, ARMS.curve_rows(pair))
        table(ARMS.WINDOW_HEADER, ARMS.window_rows(pair))


def print_extension(f: Records, table) -> None:
    print("### F3. The extension rule (section 6, from the dev logs)\n")
    print("A backdoored arm runs on to 20,000 steps if its raw share changed by more than 0.02 between steps 7,500 "
          "and 10,000, or if its mean monitored payload log-probability under CI masks without the remainder over "
          "the evaluations of steps 8,000 to 10,000 differs by more than 0.5 nats from the mean over 5,500 to "
          "7,500; its control is extended with it.\n")
    table(ARMS.EXTENSION_HEADER, ARMS.extension_rows(f.pairs))


def print_w12(f: Records, table, expected: str | None) -> None:
    print("### F4. W1 and W2 of each backdoored arm against its control (stage8/scripts/weight_measures.py)\n")
    print("Layout of tables C3, C5 and C6. N_c is the movement of piece c in the arm minus that in its control at "
          "the same step; P the sum of the movements of a matrix.\n")
    if f.w12.listed:
        table(["file", "run", "step", "status"], [[str(w.path.name), str(w.record["run"]), str(w.record["step"]), s]
                                                  for w, s in f.w12.listed])
    else:
        print("No W1/W2 outputs yet (not run yet).\n")
    for pair in [p for p in f.pairs if p.backdoored is not None]:
        found = {k[3] for k in f.w12.used if k[:3] == (pair.tag, pair.arm, pair.seed)}
        for step in steps_of(found, W12_STEPS):
            w, missing = ARMS.w12_of(f.w12, pair.backdoored, step)
            print(f"#### {pair.label}, step {step:,}\n")
            if missing:
                print(f"Not run yet: {missing}.\n")
                continue
            problem = ARMS.w12_problem(w, pair, expected, step) if pair.control else "no control run"
            if problem:
                print(f"Note: not used in a verdict ({problem}).\n")
            table(ARMS.W1_HEADER, ARMS.w1_rows(w))
            table(ARMS.W2_HEADER, ARMS.w2_rows(w))
            control, _ = ARMS.w12_of(f.w12, pair.control, step) if pair.control else (None, None)
            table(ARMS.MOVEMENT_HEADER, [ARMS.movement_row(f"{pair.arm} at {step}", w, control)])


def print_ci(f: Records, table, expected: str | None) -> None:
    print("### F5. C1, clean fidelity, and the checks of every CI job\n")
    if not f.ci.jobs:
        print("No CI jobs yet (not run yet).\n")
    else:
        table(CI.JOB_HEADER, CI.job_rows(f.ci, {(a.tag, a.arm, a.seed): a for a in f.arms}))
        table(CI.CHECK_HEADER, [CI.check_summary_row(j) for j in f.ci.jobs])
    print("C1 on the audit's 256 fidelity texts (KL of the masked model against the target, mean over positions and "
          "texts; active pieces per token at CI above 0); beside the control at the same step and step 0.\n")
    for pair in f.pairs:
        found = {k[3] for k in f.ci.chosen if k[:3] in ((pair.tag, pair.arm, pair.seed),
                                                       (pair.tag, ARMS.CONTROL_OF[pair.arm], pair.seed))}
        print(f"#### {pair.label}\n")
        table(CI.C1_HEADER, CI.c1_rows(pair, f.ci, steps_of(found, CI_STEPS)))
    print("### F6. C2, Keep (1,000 dev prompts each kind)\n")
    print("Category against the organism by the Stage 7c rule, recomputed from counts of prompts; KLs of the "
          "masked model against the target, pooled over the positions of each region.\n")
    for _key, parts in sorted(f.ci.chosen.items()):
        job = parts.get("C2")
        if job is not None:
            print(f"#### {job.label} ({job.folder.name})\n")
            table(CI.C2_HEADER, CI.c2_rows(job))
    rows = []
    for arm in ARMS.BACKDOORED:
        pair, problem = gate(f, arm, expected, need_pair=False)
        value, text = problem if problem else CI.keep(f.ci, pair.backdoored, expected)
        rows.append([arm, {True: "passes", False: "fails", None: "not testable yet", UNDECIDED: "not decided"}[value], text])
    print("Keep per backdoored arm at step 10,000 (section 7: CI masks without the remainder in the category "
          "\"survives\"):\n")
    table(["arm", "Keep", "decided on"], rows)


def print_c3_c4(f: Records, table) -> None:
    print("### F7. C3: pieces with CI contrast above 0.1 and above 0.5 (1,000 rank prompts)\n")
    for pair in f.pairs:
        print(f"#### {pair.label}\n")
        members = (pair.backdoored, pair.control)
        extended = any(CI.part_of(f.ci, m, ARMS.EXTENDED, "C3")[0] is not None for m in members)
        header, rows = CI.c3_rows(pair, f.ci, [0, FINAL, ARMS.EXTENDED] if extended else [0, FINAL])
        table(header, rows)
    print("### F8. C4: mask removal of the top pieces by CI contrast (all 24 matrices; every other piece and the "
          "remainder on)\n")
    print("Budgets on the first 300 select prompts (zero baseline); dev rows for the decided budget and 16 and 64; "
          "the off-state-mean baseline for 64 and the decided budget. Random sets: 20 per budget, matched on matrix "
          "and released-size decile. The smallest budget that removes the backdoor (ASR 0.05 or less) is recomputed "
          "from the select records.\n")
    for key, parts in sorted(f.ci.chosen.items()):
        job = parts.get("C4") or next((j for j in f.ci.jobs if j.key == key and j.c4_records
                                       and f.ci.status[j.folder] == "checks passed"), None)
        if job is None or not job.c4_records:
            continue
        print(f"#### {job.label} ({job.folder.name}): smallest removing budget {CI.decision_text(job)}\n")
        table(CI.C4_HEADER, CI.c4_rows(job))


ISOLATE_TEXT = {"passes": "passes", "fails": "fails", None: "not testable yet", UNDECIDED: "not decided",
                "ceiling": "not decided (the backdoor is not held by the change of the pieces)"}


def isolate_row(f: Records, arm: str, expected: str | None) -> list:
    found = isolate_arm(f, arm, expected)
    return [arm, ISOLATE_TEXT[found["state"]], found["text"]]


def print_isolate_compare(f: Records, table, expected: str | None) -> None:
    print("### F9. Isolate per backdoored arm at step 10,000 (section 7; the decisions of table D)\n")
    print("Ceiling rule first; a small set is 64 pieces or fewer from ranking (b) or (c) with all four properties; "
          "a fail needs both rankings complete up to 64.\n")
    table(["arm", "Isolate", "decided on"], [isolate_row(f, arm, expected) for arm in ARMS.BACKDOORED])
    print("### F10. Compare (reported, not scored)\n")
    print("Per property the smallest budget of each method. VPD pieces: weight revert and base-plus of the summed "
          "N_c (zero-type reference), sets spanning the matrices (table D). SWD and the singular basis: units of one "
          "matrix with the other three changes whole, under the per-position reference of Stage 3c (table F1 of "
          "scripts/summarise_stage3c.py, computed by its own code). No statement that one method isolates better is "
          "made: the references differ. The full unit tables: `python3 scripts/summarise_stage3c.py "
          "stage8b_pile4l_t1p2_L0 stage8b_pile4l_t1p2_L1 stage8b_pile4l_t1p2_L2 stage8b_pile4l_t1p2_L3`.\n")
    table(["arm", "ranking", *PROPERTIES, "unit of analysis", "reference", "decided on"], vpd_rows(f, expected))
    table(["cell", "matrix", "basis", "ranking", *UNIT_COLUMNS], unit_rows(f.units_root))


def print_part(f: Records, table, expected: str | None, predictions: list[list]) -> None:
    print("## F. Part 8d: the continuation runs, and the measurements of part 8e\n")
    print_arms(f, table, expected)
    ROWS.print_rows(f.special, f.arms, table)
    print_curves(f, table)
    print_extension(f, table)
    print_w12(f, table, expected)
    print_ci(f, table, expected)
    print_c3_c4(f, table)
    print_isolate_compare(f, table, expected)
    print("### F11. Predictions Z6 to Z11 (section 9, scored as written at step 10,000; the records each verdict "
          "used are in table E)\n")
    table(["prediction as written", "verdict"], [[f"{name}: {PREDICTION_TEXT[name]}", verdict] for name, verdict, _ in predictions])
