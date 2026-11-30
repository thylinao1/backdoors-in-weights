"""Stage 12 test job (`protocols/stage12-survival-matched-fidelity.md`, version 1.0, section 8; first job of
`cluster/submit12.sh` and of `cluster/submit12_partF.sh`, on a T4): the unit tests of this stage and of the code it
imports (their torch tests run here), then smoke runs of `stage12_survival_curves.py` with two conditions per family:
- main part: a GPT-2 organism (Q seed 0, or the first organism of the first GPT-2 group named) on 50 prompts in this
  environment (~/wdb/venv), and, when a four-layer group is in the plan, the first organism of the first such group
  (F4 seed 0 by default) on 20 prompts in the VPD environment (~/wdb/vpd/env, Python 3.13, torch 2.8, with the
  PYTHONPATH of `cluster/stage8.sbatch`), so the four-layer path runs once before the F4 measuring jobs;
- part F: Stage 10 k = 3 seed 0 on 50 prompts.
The smoke records go to a `.smoke.` file, are marked smoke and are never used for results; in them checks 2 and 4 are
enforced and checks 1 and 3 (counts on 1,000 prompts) are recorded only. Stops at the first step that fails, with its
exit code (3 for a failed check).

Usage (on a GPU node): stage12_smoke.py [--part main|F] [--groups G ...]   (--groups: the plan's job groups of the part)
STAGE12_VPD_PYTHON overrides the VPD interpreter (default ~/wdb/vpd/env/bin/python).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage12_conditions as C  # noqa: E402

TESTS = ["tests/test_stage12.py", "tests/test_stage12_review.py", "tests/test_multi_target.py", "tests/test_swd_multi.py",
         "tests/test_stage9.py", "tests/test_invariants.py", "tests/test_stage6b.py"]
SMOKE_PROMPTS = "50"
FOUR_SMOKE_PROMPTS = "20"
PART_F_SMOKE = ("Fk3", 0)
CURVES = "scripts/stage12_survival_curves.py"


def vpd_env(home: Path, repo: Path) -> dict[str, str]:
    """The environment of `cluster/stage8.sbatch` for the VPD interpreter."""
    return {**os.environ, "PYTHONPATH": f"{repo}/src:{home}/wdb/SWD/src:{home}/wdb/vpd/ext/param-decomp",
            "WANDB_MODE": "disabled", "PARAM_DECOMP_OUT_DIR": f"{repo}/outputs/param_decomp_out"}


def smoke_organisms(part: str, groups: tuple[str, ...]) -> tuple[str | None, str | None]:
    """(GPT-2 smoke organism, four-layer smoke organism or None) of the chosen groups of a part."""
    if part == "F":
        return C.find(*PART_F_SMOKE).spec, None
    gpt2 = [g for g in groups if not g.startswith(C.FOUR_GROUP_PREFIX)]
    four = [g for g in groups if g.startswith(C.FOUR_GROUP_PREFIX)]
    first = C.find("Q", 0).spec if "Q" in gpt2 else (C.GROUPS[gpt2[0]][0].spec if gpt2 else None)
    return first, (C.GROUPS[four[0]][0].spec if four else None)


def steps(part: str, groups: list[str] | None = None) -> list[tuple[list[str], dict[str, str] | None]]:
    """(command, environment or None for this one) of every step, in order."""
    chosen = C.chosen_groups(part, groups)
    gpt2, four = smoke_organisms(part, chosen)
    out: list[tuple[list[str], dict[str, str] | None]] = [
        ([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *TESTS], None)]
    if gpt2:
        out.append(([sys.executable, CURVES, "--organisms", gpt2, "--smoke", SMOKE_PROMPTS], None))
    if four:
        home, repo = Path.home(), Path(__file__).resolve().parents[1]
        python = os.environ.get("STAGE12_VPD_PYTHON", str(home / "wdb" / "vpd" / "env" / "bin" / "python"))
        out.append(([python, CURVES, "--organisms", four, "--smoke", FOUR_SMOKE_PROMPTS], vpd_env(home, repo)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", default="main", choices=["main", "F"])
    parser.add_argument("--groups", nargs="+", default=None, help="the plan's job groups of the part (default all)")
    args = parser.parse_args()
    for command, env in steps(args.part, args.groups):
        print("[smoke] start:", " ".join(command), flush=True)
        code = subprocess.call(command, env=env)
        print(f"[smoke] exit {code}: {' '.join(command)}", flush=True)
        if code != 0:
            sys.exit(code)


if __name__ == "__main__":
    main()
