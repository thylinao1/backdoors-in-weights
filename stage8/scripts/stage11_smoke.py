"""Stage 11 test job (`protocols/stage11-vpd-cross-evaluations.md`, version 1.0; job wdb11-tests-all of cluster/submit11.sh):
the tests of this stage and of the code it depends on, then smoke runs of the measuring scripts on the real files with few
prompts, budgets and random sets, including their checks of section 4 (the reproductions of the stored C2 values on all
1,000 dev prompts, as the stored records were batched, while the cells use 32; the reproductions of the W3 values,
the refit of a stored SWD fit, the removal of a rebuilt Stage 8b set). Smoke outputs of the Stage 8 environment's scripts go
to <WDB8_ROOT>/outputs/stage11/smoke/, which is emptied first; those of part D's repository scripts go to .smoke. records and
fits/smoke/ below outputs/stage11_units. No reader of the later jobs or of the tables takes either. Stops at the first step
that fails, with its exit code. The weight tests of part D (unit_weight_tests.py) need the fits of a real job and have no
smoke run; their main path is tested in tests/test_stage11.py.

Usage (on a T4 node, from ~/wdb/stage8, through cluster/stage11_vpd.sbatch, which sets WDB_REPO): scripts/stage11_smoke.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE8 = HERE.parent
REPO = Path(os.environ.get("WDB_REPO", str(STAGE8.parent)))
OUT_ROOT = Path(os.environ.get("WDB8_ROOT", str(STAGE8)))
SMOKE = OUT_ROOT / "outputs" / "stage11" / "smoke"
PYTEST = ["-m", "pytest", "-q", "-p", "no:cacheprovider"]  # no -x: one job shows every failing test
SPEC = "bd-r4-L0.1.2.3-s0-lr0.001-v4@400"  # the organism of Stage 8 (scripts/stage11_conditions.py ORGANISM_SPEC)
STAGE8_TESTS = ["tests/test_core.py", "tests/test_prompts.py", "tests/test_weights.py", "tests/test_wtests.py",
                "tests/test_cieval.py", "tests/test_ci_measures.py", "tests/test_weight_measures.py"]
REPO_TESTS = ["tests/test_stage11.py", "tests/test_rules.py", "tests/test_stage8_tables.py", "tests/test_stage8b_cell.py",
              "tests/test_stage6d.py", "tests/test_adapters.py", "tests/test_multi_target.py"]
STEPS = [
    # in the repository's copy of stage8/ (the same commit as the deployed stage8 tree): tests/test_cieval.py reads the
    # repository's scripts and configs beside its stage8 folder, which the separate stage8 deployment does not have
    (REPO / "stage8", [*PYTEST, *STAGE8_TESTS]),
    (REPO, [*PYTEST, *REPO_TESTS]),
    (STAGE8, ["scripts/cross_eval.py", "--step", "1000", "--networks", "A-trig", "--label", "smoke", "--max-prompts", "32",
              "--fidelity-texts", "8", "--out", str(SMOKE / "cross")]),
    (STAGE8, ["scripts/weight_tests11.py", "--part", "C", "--arm", "A-trig", "--rankings", "c4", "--budgets", "1,2",
              "--n-random", "2", "--out", str(SMOKE / "pooled")]),
    *((STAGE8, ["scripts/weight_tests11.py", "--part", "B", "--arm", "A-trig", "--matrix", "h.3.mlp.down_proj", "--rankings",
                "b", "--budgets", "1,2", "--n-random", "2", "--phase", phase, "--out", str(SMOKE / "matrix")])
      for phase in ("select", "report")),  # a job the plan splits in two, as the plan runs it
    (REPO, ["scripts/stage11_base_fits.py", "--matrices", "h.1.mlp.down_proj", "--smoke"]),
    (REPO, ["scripts/with_others.py", "--spread", SPEC, "--", "scripts/stage11_unit_kl.py", "--config",
            "configs/stage8b_pile4l_t1p2_L1.yaml", "--organisms", SPEC, "--smoke"]),
]


def environment(args: list[str]) -> dict[str, str] | None:
    """The Stage 8 tests record the card of their toy runs and expect none (`cpu`), so they run without the job's GPU;
    every other step runs in the job's own environment."""
    if args == [*PYTEST, *STAGE8_TESTS]:
        return {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    return None


def main() -> None:
    if not (REPO / "scripts" / "stage11_conditions.py").is_file():
        sys.exit(f"no repository at {REPO}: set WDB_REPO")
    if SMOKE.exists():
        if SMOKE.parent.name != "stage11" or SMOKE.name != "smoke":
            sys.exit(f"refusing to remove {SMOKE}")
        shutil.rmtree(SMOKE)
    for folder, args in STEPS:
        print(f"[smoke] start in {folder}:", " ".join(args), flush=True)
        code = subprocess.call([sys.executable, *args], cwd=folder, env=environment(args))
        print(f"[smoke] exit {code}: {' '.join(args)}", flush=True)
        if code != 0:
            sys.exit(code)


if __name__ == "__main__":
    main()
