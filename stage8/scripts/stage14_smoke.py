"""Stage 14 test job (`protocols/stage14-second-seed-trigger-pair.md`, version 1.0; job wdb14-tests-all of
cluster/submit14.sh, the first job of every wave, run at the deployed commit). In order, stopping at the first step
that fails, with its exit code:
1. the gate of the wave (scripts/stage14_gates.py: every record of the earlier waves; exit code 4 when it is closed);
2. the tests of Stage 14, the Stage 11 tests (Stage 14 reuses and generalises their code) and the Stage 8 tests of the
   files Stage 14 changed or imports (wdb8/pieces_files.py, the W1/W2 and W3 scripts), with every skip printed and
   every test of tests/test_stage14_vpd.py required to run (WDB14_REQUIRE_VPD=1: a missing torch or VPD library fails);
3. a smoke run of each new entry point on the toy models (tests/_stage14_toy.py: part X, part W in its three forms,
   part S, the run check, the plan of every wave, the gates and the tables), in a fresh temporary folder;
4. for waves XW and S, the new scripts of that wave on the real records with few prompts, budgets and random sets,
   their checks of section 4 included (wave XW: cross_eval14.py for the networks of pair s0 at step 10,000 with 32
   prompts, whose reproductions still run on all 1,000 dev prompts; weight_tests14.py part C (c4), part B (b) in L3
   as a select and a report job, and the ceilings of L1; wave S: spread14.py s1, and S2 and S3 at budgets 1 and 2),
   into <root>/stage8/outputs/stage14/smoke/<wave>/, emptied first (the gates and the tables never read a folder
   named smoke);
5. the test marker <root>/stage8/outputs/stage14/tests/<commit>/<wave>.json, written only when every step passed (an
   earlier marker of the same commit and wave is removed first). Every other job of the wave requires it
   (stage14_gates.py check WAVE --commit, in cluster/stage14_vpd.sbatch and cluster/stage14_check.sbatch).
The commit is that of the Stage 8 deployment (<root>/stage8/COMMIT); the job script has checked that the repository
deployment holds the same one.

Usage (on a T4 node, from ~/wdb/stage8, through cluster/stage14_vpd.sbatch T, which sets WDB_REPO):
  scripts/stage14_smoke.py --wave WAVE [--root ~/wdb]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE8 = HERE.parent
sys.path.insert(0, str(HERE))
from stage11_repo import use_repo  # noqa: E402

REPO = use_repo()
import stage14_conditions as C  # noqa: E402
import stage14_gates as G  # noqa: E402

PYTEST = ["-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider"]  # no -x: one job shows every failing test
STAGE8_TESTS = ["tests/test_core.py", "tests/test_prompts.py", "tests/test_weights.py", "tests/test_wtests.py",
                "tests/test_cieval.py", "tests/test_ci_measures.py", "tests/test_weight_measures.py", "tests/test_dryrun.py",
                "tests/test_routea_run.py"]
REPO_TESTS = ["tests/test_stage14.py", "tests/test_stage14_vpd.py", "tests/test_stage11.py", "tests/test_rules.py",
              "tests/test_stage8_tables.py", "tests/test_stage8_tables_arms.py"]
REAL_FILE_WAVES = ("XW", "S")
SMOKE_FOLDER = "smoke"
SMOKE_PROMPTS, SMOKE_TEXTS, SMOKE_BUDGETS, SMOKE_RANDOM = "32", "8", "1,2", "2"


def real_file_steps(wave: str, root: Path, smoke: Path) -> list[list[str]]:
    """The command lines of the new scripts of a wave on the real records (none for the other waves)."""
    common = ["--root", str(root)]
    small = ["--budgets", SMOKE_BUDGETS, "--n-random", SMOKE_RANDOM]
    if wave == "XW":
        part_b = ["scripts/weight_tests14.py", "--part", "B", "--pair", "s1", "--matrix", C.W_MATRICES[1], "--rankings", "b",
                  *small]
        return [["scripts/cross_eval14.py", "--step", str(C.WEIGHT_STEP), "--networks", ",".join(C.X_JOBS["s0"]), "--label",
                 "s0", "--max-prompts", SMOKE_PROMPTS, "--fidelity-texts", SMOKE_TEXTS, *common, "--out", str(smoke / "cross")],
                ["scripts/weight_tests14.py", "--part", "C", "--pair", "s1", "--rankings", "c4", *small, *common, "--out",
                 str(smoke / "pooled")],
                *([*part_b, "--phase", phase, *common, "--out", str(smoke / "matrix")] for phase in ("select", "report")),
                ["scripts/weight_tests14.py", "--part", "B", "--pair", "s1", "--matrix", C.W_CEILING_MATRICES[0],
                 "--ceilings-only", *common, "--out", str(smoke / "ceilings")]]
    if wave == "S":
        return [["scripts/spread14.py", "s1", *common, "--out", str(smoke / "S1")],
                *(["scripts/spread14.py", "test", "--test", test, *small, *common, "--out", str(smoke / test)]
                  for test in ("S2", "S3"))]
    return []


def steps(wave: str, root: Path, toy_folder: Path) -> list[tuple[Path, list[str], bool]]:
    """(folder, arguments, GPU visible) of every step after the gate. The tests and the toy runs record the card of
    their models and expect none (cpu), so they run without the job's GPU; the real-file runs use it."""
    smoke = C.Paths(root).out / SMOKE_FOLDER / wave
    return [
        # in the repository's copy of stage8/ (the same commit as the deployed stage8 tree), as the Stage 11 test job ran
        (REPO / "stage8", [*PYTEST, *STAGE8_TESTS], False),
        (REPO, [*PYTEST, *REPO_TESTS], False),
        (REPO, ["tests/_stage14_toy.py", "--out", str(toy_folder)], False),
        *((STAGE8, args, True) for args in real_file_steps(wave, root, smoke)),
    ]


def environment(gpu: bool) -> dict[str, str]:
    hidden = {} if gpu else {"CUDA_VISIBLE_DEVICES": ""}
    return {**os.environ, "WDB14_REQUIRE_VPD": "1", **hidden}


def commit_of(root: Path) -> str:
    """The commit label of the Stage 8 deployment below root; refused unless it is a clean label."""
    path = C.Paths(root).stage8 / "COMMIT"
    if not path.is_file():
        raise ValueError(f"{path} is missing: the test marker would name no commit")
    return G.clean_commit(path.read_text().strip())


def empty_smoke_folder(root: Path, wave: str) -> None:
    folder = C.Paths(root).out / SMOKE_FOLDER / wave
    if folder.parent.name != SMOKE_FOLDER or folder.parent.parent.name != "stage14":
        raise ValueError(f"refusing to remove {folder}")
    if folder.exists():
        shutil.rmtree(folder)


def write_marker(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    os.replace(tmp, path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--wave", required=True, choices=G.WAVES, help="the wave whose jobs this test job opens")
    parser.add_argument("--root", default=str(Path.home() / "wdb"))
    return parser.parse_args(argv)


def run(wave: str, root: Path) -> int:
    """The steps of the module docstring; returns the exit code of the job."""
    paths = C.Paths(root)
    commit = commit_of(root)
    marker = G.marker_path(paths, commit, wave)
    marker.unlink(missing_ok=True)
    closed = G.gate(wave, paths)
    if closed:
        for line in closed:
            print(f"[smoke] gate of wave {wave} closed: {line}", flush=True)
        return G.CLOSED_EXIT
    if wave in REAL_FILE_WAVES:
        empty_smoke_folder(root, wave)
    ran = []
    toy_folder = Path(tempfile.mkdtemp(prefix="wdb14-smoke-"))
    try:
        for folder, args, gpu in steps(wave, root, toy_folder / "toy"):
            print(f"[smoke] start in {folder}:", " ".join(args), flush=True)
            code = subprocess.call([sys.executable, *args], cwd=folder, env=environment(gpu))
            print(f"[smoke] exit {code}: {' '.join(args)}", flush=True)
            ran.append({"folder": str(folder), "args": args, "gpu": gpu, "exit": code})
            if code != 0:
                return code
    finally:
        shutil.rmtree(toy_folder, ignore_errors=True)
    write_marker(marker, {**C.record_base(commit), "part": "T", "wave": wave, "root": str(root),
                          "host": socket.gethostname(), "steps": ran, "passed": True,
                          "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    print(f"[smoke] all steps passed; test marker {marker}", flush=True)
    return 0


def main(argv=None) -> None:
    args = parse_args(argv)
    try:
        code = run(args.wave, Path(args.root))
    except ValueError as error:
        print(f"[smoke] refused: {error}", file=sys.stderr, flush=True)
        code = 2
    sys.exit(code)


if __name__ == "__main__":
    main()
