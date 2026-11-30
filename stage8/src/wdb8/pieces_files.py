"""Which run a pieces file comes from, and which control the weight measures of section 7 take for it.

A pieces file never travels alone: an arm's pieces_step_<k>.pt has ckpt_step_<k>.json and config.json beside it
(src/wdb8/routea_run.py), a dry run's pieces_<run>_<step>.pt has pieces_<run>_<step>.json and the config_*.json
of its call (scripts/dryrun.py). describe() reads those records and checks that they name this very file, so the
measure scripts can refuse a pairing the protocol does not define instead of computing numbers against the wrong
change or the wrong control:
  D1, GD-D1, CF-D1   need their control D0, GD-D0, CF-D0 at the same step
  D2                 is measured without a control (N_c = M_c; its control does not move)
  A-clean, A-trig    need their control CL, CL-trig at the same step and seed
  D3, GD-D3, CF-D3   are refused: their change is the known change K, not the organism's dW, and what W3 means
                     for them is not fixed (their W1, W2 and the ranks of the known pieces are in the dry run's
                     records every 100 steps)
  D0, GD-D0, CF-D0, CL, CL-trig, pilot
                     are controls: only their drift (the norm of P) is measured
These are the rules of the default pairing mode, "stage8". Stage 14 (protocols/stage14-second-seed-trigger-pair.md,
part S) adds two modes, each named by the caller and each admitting one case only:
  null_controls       S2: the two controls of one arm and one target at the same step, with different seeds (the
                     null movement M_c(control, seed b) - M_c(control, seed a)); the organism the movement is applied
                     to must be another file than the controls' target
  other_seed_control  S3: an arm against its control at the same step with a different seed, on the organism the
                     arm was given
A mode never widens another: the default refuses what it refused before Stage 14.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from . import core

DRY_CONTROL = {"D1": "D0", "GD-D1": "GD-D0", "CF-D1": "CF-D0"}
DRY_ALONE = ("D2",)
KNOWN_CHANGE = ("D3", "GD-D3", "CF-D3")
ARM_CONTROL = {"A-clean": "CL", "A-trig": "CL-trig"}
CONTROLS = ("D0", "GD-D0", "CF-D0", "CL", "CL-trig", "pilot")
ARM_FILE = re.compile(r"pieces_step_(\d+)\.pt")
PAIRING_STAGE8 = "stage8"
PAIRING_NULL_CONTROLS = "null_controls"
PAIRING_OTHER_SEED = "other_seed_control"
PAIRING_MODES = (PAIRING_STAGE8, PAIRING_NULL_CONTROLS, PAIRING_OTHER_SEED)


@dataclass(frozen=True)
class PiecesSource:
    path: str
    sha256: str
    kind: str  # "arm" or "dry"
    run: str  # the arm (A-clean, CL, ...) or the dry run (D0, D1, GD-D1, CF-D1, ...)
    step: int | str  # a training step, or "closed_form"
    seed: int | None  # arms only
    organism_sha256: str | None  # the sha256 of the target file the run was given

    def record(self) -> dict:
        return dict(self.__dict__)


def _read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: a pieces file is read only with the records written beside it")
    return json.loads(path.read_text())


def _describe_arm(path: Path, sha256: str, step: int) -> PiecesSource:
    ckpt = _read_json(path.parent / f"ckpt_step_{step}.json")
    if ckpt.get("step") != step or ckpt.get("pieces_file") != path.name or ckpt.get("pieces_sha256") != sha256:
        raise ValueError(f"{path.parent / f'ckpt_step_{step}.json'} does not name {path.name} with sha256 {sha256}")
    config = _read_json(path.parent / "config.json")
    return PiecesSource(str(path), sha256, "arm", config["arm"], step, config["seed"], config["target"]["file_sha256"])


def _dry_config(folder: Path, config_sha256: str) -> dict:
    for candidate in sorted(folder.glob("config_*.json")):
        if core.sha256_file(candidate) == config_sha256:
            return json.loads(candidate.read_text())
    raise FileNotFoundError(f"no config_*.json in {folder} has the sha256 {config_sha256} named by the pieces' record")


def _describe_dry(path: Path, sha256: str) -> PiecesSource:
    meta = _read_json(path.with_suffix(".json"))
    if meta.get("file") != path.name or meta.get("sha256") != sha256:
        raise ValueError(f"{path.with_suffix('.json')} does not name {path.name} with sha256 {sha256}")
    config = _dry_config(path.parent, meta["config_sha256"])
    return PiecesSource(str(path), sha256, "dry", meta["run"], meta["step"], None, config["inputs"]["organism_sha256"])


def describe(path, sha256: str) -> PiecesSource:
    """The run and step of a pieces file, from the records beside it (the file's sha256 is checked first)."""
    path = Path(path)
    core.check_sha256(path, sha256)
    match = ARM_FILE.fullmatch(path.name)
    if match:
        return _describe_arm(path, sha256, int(match[1]))
    if path.name.startswith("pieces_"):
        return _describe_dry(path, sha256)
    raise ValueError(f"{path.name} is neither an arm's pieces_step_<k>.pt nor a dry run's pieces_<run>_<step>.pt")


def is_control(source: PiecesSource) -> bool:
    if source.run in KNOWN_CHANGE:
        raise ValueError(f"{source.run} ({source.path}) is measured against its known change K, not the organism's "
                         "dW: W3 is not defined for it (a decision of the author), and its W1, W2 and the ranks of the "
                         "known pieces are in the dry run's records")
    if source.run in CONTROLS:
        return True
    if source.run in DRY_CONTROL or source.run in ARM_CONTROL or source.run in DRY_ALONE:
        return False
    raise ValueError(f"unknown run {source.run!r} in the records of {source.path}")


def check_pair(source: PiecesSource, control: PiecesSource | None, organism_sha256: str,
               mode: str = PAIRING_STAGE8) -> None:
    """The pairing of a pieces file with its control. The default mode is the control the protocol takes for these
    pieces, at the same step (and seed), on the same organism; the other modes are those of Stage 14 (see the module
    docstring) and must be named."""
    if mode == PAIRING_STAGE8:
        _check_stage8_pair(source, control, organism_sha256)
    elif mode == PAIRING_NULL_CONTROLS:
        _check_null_controls(source, control, organism_sha256)
    elif mode == PAIRING_OTHER_SEED:
        _check_other_seed_control(source, control, organism_sha256)
    else:
        raise ValueError(f"unknown pairing mode {mode!r}; the modes are {PAIRING_MODES}")


def _route_a_pair(source: PiecesSource, control: PiecesSource | None, mode: str) -> PiecesSource:
    """Both files are kept pieces of route A runs at one step, with recorded seeds that differ."""
    if control is None:
        raise ValueError(f"pairing {mode} needs a control file: --control is required")
    if source.kind != "arm" or control.kind != "arm":
        raise ValueError(f"pairing {mode} pairs pieces of route A runs, got {source.kind} and {control.kind} files")
    if control.step != source.step:
        raise ValueError(f"pairing {mode} needs one step, got {source.run} at {source.step} and {control.run} at "
                         f"{control.step}")
    if source.seed is None or control.seed is None or source.seed == control.seed:
        raise ValueError(f"pairing {mode} needs two different recorded seeds, got {source.seed} and {control.seed}; "
                         f"pieces and control of one seed are paired by the default mode {PAIRING_STAGE8}")
    return control


def _check_null_controls(source: PiecesSource, control: PiecesSource | None, organism_sha256: str) -> None:
    """S2 of Stage 14: two controls of one arm and one target, one step, two seeds."""
    control = _route_a_pair(source, control, PAIRING_NULL_CONTROLS)
    for member in (source, control):
        if member.run not in ARM_CONTROL.values() or not is_control(member):
            raise ValueError(f"pairing {PAIRING_NULL_CONTROLS} pairs two route A controls, got {member.run}")
    if control.run != source.run:
        raise ValueError(f"pairing {PAIRING_NULL_CONTROLS} pairs two runs of one control, got {source.run} and "
                         f"{control.run}")
    if source.organism_sha256 != control.organism_sha256:
        raise ValueError(f"the two controls were given different targets ({source.organism_sha256} and "
                         f"{control.organism_sha256})")
    if source.organism_sha256 == organism_sha256:
        raise ValueError(f"the organism {organism_sha256} is the controls' own target: the null movement is applied "
                         "to the backdoored organism")


def _check_other_seed_control(source: PiecesSource, control: PiecesSource | None, organism_sha256: str) -> None:
    """S3 of Stage 14: an arm against its control of another seed, at one step, on the arm's organism."""
    control = _route_a_pair(source, control, PAIRING_OTHER_SEED)
    if source.run not in ARM_CONTROL or is_control(source):
        raise ValueError(f"pairing {PAIRING_OTHER_SEED} needs a route A arm as the pieces, got {source.run}")
    if control.run != ARM_CONTROL[source.run]:
        raise ValueError(f"the control of {source.run} is {ARM_CONTROL[source.run]}, got {control.run}")
    if source.organism_sha256 != organism_sha256:
        raise ValueError(f"{source.run} was given the target with sha256 {source.organism_sha256}, "
                         f"not the organism {organism_sha256}")


def _check_stage8_pair(source: PiecesSource, control: PiecesSource | None, organism_sha256: str) -> None:
    """The default pairing (Stage 8): the control the protocol takes for these pieces, at the same step (and seed),
    on the same organism."""
    if is_control(source):
        raise ValueError(f"{source.run} is a control: only its drift is measured, without an organism")
    needed = DRY_CONTROL.get(source.run) or ARM_CONTROL.get(source.run)
    if needed is None:
        if control is not None:
            raise ValueError(f"{source.run} is measured without a control (N_c = M_c), got {control.run}")
    else:
        if control is None:
            raise ValueError(f"{source.run} is measured against its control {needed}: --control is required")
        if (control.kind, control.run, control.step) != (source.kind, needed, source.step):
            raise ValueError(f"the control of {source.run} at step {source.step} is {needed} at the same step, "
                             f"got {control.run} at step {control.step}")
        if control.seed != source.seed:
            raise ValueError(f"the control has seed {control.seed}, the arm {source.seed}")
    if source.organism_sha256 != organism_sha256:
        raise ValueError(f"{source.run} was given the target with sha256 {source.organism_sha256}, "
                         f"not the organism {organism_sha256}")


def check_shapes(label: str, pieces: dict, released: dict) -> None:
    if {n: tuple(t.shape for t in p) for n, p in pieces.items()} != {
            n: tuple(t.shape for t in p) for n, p in released.items()}:
        raise ValueError(f"the {label} file does not hold the released matrices with their shapes")


def load_pieces(path, sha256: str, released: dict, label: str) -> tuple[dict, PiecesSource]:
    """The pieces of a file whose records were read, with the released matrices' names and shapes."""
    source = describe(path, sha256)
    pieces = core.load_pieces_file(path, sha256)
    check_shapes(label, pieces, released)
    return pieces, source
