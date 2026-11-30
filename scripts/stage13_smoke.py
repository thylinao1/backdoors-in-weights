"""Stage 13 test jobs (`protocols/stage13-null-organisms.md`, version 1.0, sections 3 and 7). Each plan's first job runs
this script; it stops at the first step that fails, with that step's exit code (3 for a failed check of the protocol).

--plan train    the unit tests of this stage and of the code it depends on (on the GPU, so the torch tests run: the batch
                functions against `backdoor_batch`, the training and measuring scripts end to end on a tiny GPT-2), then
                20-step smoke runs of a clean twin (rank 1) and a legitimate-request organism (rank 16, cap 3) on GPT-2 with
                their base check; smoke records and checkpoints are marked smoke and never used.
--plan measure  the unit tests (CPU is enough; the torch tests run if torch is present), then, in the environment of the
                VPD audit (~/wdb/vpd/env with the PYTHONPATH of `cluster/stage8.sbatch`, as `stage12_smoke.py` runs its
                four-layer smoke), the part V tests: `tests/test_stage13_vpd.py` (the step-0 folder of
                `stage13_step0_run.write_folder` on the Stage 8 toy model, accepted by the checkpoint loader and giving the
                C2 and C3 numbers of a trained toy run at step 0) with STAGE13_REQUIRE_VPD=1, so a missing VPD library
                fails the job instead of skipping the test, and the Stage 8 tests of the CI measures
                (`stage8/tests/test_ci_measures.py`), so that part V (job wdb13m-V) runs only after both passed there.
--plan search   the unit tests, then the part S check of section 3: through `with_request.py --condition none`, the
                first-order scores of G main reproduce those Stage 3c saved, in both bases (`stage13_scores_check.py`).
WDB_STAGE=13 is required. STAGE13_VPD_PYTHON overrides the VPD interpreter (default ~/wdb/vpd/env/bin/python).

Usage (from the repository folder): stage13_smoke.py --plan train|measure|search
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage13_conditions as C  # noqa: E402

GPT2 = ["--config", C.config_path(C.GPT2_CONFIG)]
PYTEST = ["-m", "pytest", "-q", "-p", "no:cacheprovider"]  # no -x: one job shows every failing test
TEST_FILES = ("tests/test_stage13.py", "tests/test_stage13_review.py", "tests/test_multi_target.py", "tests/test_rules.py",
              "tests/test_stage4.py")
TESTS = [*PYTEST, *TEST_FILES]
VPD_TESTS = ("tests/test_stage13_vpd.py", "stage8/tests/test_ci_measures.py")  # one pytest process each (own conftest)
SMOKE = [
    ["scripts/step1_null_organisms.py", *GPT2, "--jobs", "tw:1:0:0.001", "--smoke-steps", "20"],
    ["scripts/step1_null_organisms.py", *GPT2, "--jobs", "rq:16:0:0.001", "--spectral-cap", "3", "--smoke-steps", "20"],
]
SCORES = ["scripts/with_request.py", "--condition", C.NO_REQUEST, "--", "scripts/stage13_scores_check.py", *GPT2]


def vpd_python() -> str:
    return os.environ.get("STAGE13_VPD_PYTHON", str(Path.home() / "wdb" / "vpd" / "env" / "bin" / "python"))


def vpd_env(home: Path, repo: Path) -> dict[str, str]:
    """The environment of `cluster/stage8.sbatch` for the VPD interpreter, with the VPD tests required (not skipped)."""
    return {**os.environ, "PYTHONPATH": f"{repo}/src:{home}/wdb/SWD/src:{home}/wdb/vpd/ext/param-decomp",
            "WANDB_MODE": "disabled", "PARAM_DECOMP_OUT_DIR": f"{repo}/outputs/param_decomp_out", "STAGE13_REQUIRE_VPD": "1"}


def steps(plan: str) -> list[tuple[list[str], dict[str, str] | None]]:
    """(full command, environment or None for this one) of every step of a plan, in order."""
    here = [sys.executable]
    out: list[tuple[list[str], dict[str, str] | None]] = [([*here, *TESTS], None)]
    if plan == "train":
        out += [([*here, *step], None) for step in SMOKE]
    elif plan == "measure":
        env = vpd_env(Path.home(), Path(__file__).resolve().parents[1])
        out += [([vpd_python(), *PYTEST, path], env) for path in VPD_TESTS]
    elif plan == "search":
        out.append(([*here, *SCORES], None))
    else:
        raise ValueError(f"no plan {plan!r}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True, choices=("measure", "search", "train"))
    args = parser.parse_args()
    if os.environ.get("WDB_STAGE") != C.STAGE:
        raise SystemExit(f"set WDB_STAGE={C.STAGE}")
    for command, env in steps(args.plan):
        print("[stage13 tests] start:", " ".join(command), flush=True)
        code = subprocess.call(command, env=env)
        print(f"[stage13 tests] exit {code}: {' '.join(command)}", flush=True)
        if code != 0:
            sys.exit(code)


if __name__ == "__main__":
    main()
