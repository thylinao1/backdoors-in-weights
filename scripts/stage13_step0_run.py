"""Stage 13 part V (`protocols/stage13-null-organisms.md`, version 1.0, section 3): the Stage 8 measures C1, C2 and C3 at
step 0 (the released pieces and the audit's causal network C-s0, no VPD training) on four-layer targets that no route-A
run has started from: the clean twins at their matched steps and the backdoor organisms of seeds 1 and 2.

`stage8/scripts/ci_measures.py --step 0` evaluates step 0 of a run folder: it needs the folder's config.json (arm, seed,
attention, the target's file sha256, tensor hash and changed keys, the starting network), hashes.json (the tensor hashes of
target, pieces and network at the start) and a passed step0.json (`wdb8.cichecks._step0_files`). This script writes such a
folder for a target without training, as `wdb8.routea_run.run_training` does before its first step (the same hashes and
the same step-0 checks, `wdb8.routea_eval.step0_checks`: every piece equal to its released value, raw share 0, all pieces
on with the remainder reproduce the target within 1e-4 in payload log-probability on the first 128 select triggered
prompts, in causal attention), then runs the unchanged ci_measures.py on it (--parts C1,C2,C3; C4 is not run) with the
prompt files of the stored Stage 8 step-0 evaluation of A-clean.

Order and checks: for each target, `stage13_export.py` first (its check of the stored dev numbers, then the export unless
it exists); the seed-0 backdoor organism comes first,
through this new path, whose results must reproduce the stored step-0 numbers of A-clean (Keep -5.940 within 0.005, 35
pieces of the four changed matrices with a CI contrast above 0.5 within 1; `stage13_conditions.step0_reproduction`); a
failure there ends the job with exit code 3 before any null target. A failed step-0 check or a failed ci_measures run
stops that target; the job then ends with exit code 3 after the other targets. Outputs go under --out-root (WDB8_ROOT of
the Stage 8 code, default outputs/stage13_vpd of this repository; COMMIT there names this repository's commit), one record
per target in outputs/stage8_pile4l_t1p2_all/records/stage13_step0.<job>.jsonl. Runs in the environment of the VPD audit
(cluster/stage8.sbatch), with WDB_STAGE=13.

Usage: stage13_step0_run.py [--targets NAME@STEP ...] [--prompts-from FILE] [--ci-start FILE] [--out-root DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage13_conditions as C  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONFIG = C.config_path(C.FOUR_CONFIG)
REPRODUCTION = f"{C.recipe('bd-4l').name(0)}@400"
DEFAULT_TARGETS = (REPRODUCTION, *(f"{C.recipe('tw-4l').name(s)}@{C.recipe('tw-4l').matched[s]}" for s in C.SEEDS),
                   *(f"{C.recipe('bd-4l').name(s)}@{C.recipe('bd-4l').matched[s]}" for s in (1, 2)))
HOME = Path.home()
PROMPTS_FROM = HOME / "wdb" / "stage8" / "outputs" / "ci" / "routea" / "A-clean-s0" / "step0" / "config.json"
CI_START = HOME / "wdb" / "vpd" / "outputs" / "f5" / "primary" / "C-s0" / "ci_step_10000.pt"
OUT_ROOT = REPO / "outputs" / "stage13_vpd"
ATTENTION = "causal"
MONITOR_PROMPTS = 128  # the step-0 payload check of every route-A arm (config.json monitor_prompts)
PARTS = "C1,C2,C3"
ROLES = ("rank", "select", "dev")


def arm_of(spec: str) -> tuple[str, int]:
    """('S13-tw4' or 'S13-bd4', seed) of a four-layer target of the protocol."""
    name, step = C.split_spec(spec)
    r, seed = C.recipe_of(name)
    if not r.four_layer or r.matched[C.SEEDS.index(seed)] != step:
        raise SystemExit(f"{spec} is not a part V target of the protocol (four-layer organism at its matched step)")
    return f"S13-{r.kind}4", seed


def order_targets(specs: list[str]) -> list[str]:
    """The reproduction target first; a run with any other target must include it."""
    if REPRODUCTION not in specs:
        raise SystemExit(f"part V must first evaluate {REPRODUCTION} (the reproduction check of section 3)")
    return [REPRODUCTION] + [s for s in specs if s != REPRODUCTION]


def prompt_files(stored_config: dict) -> dict[str, dict]:
    """role -> {file, sha256} of the prompt files of the stored Stage 8 step-0 evaluation."""
    out = {}
    for role in ROLES:
        entry = stored_config["prompts"][role]
        if entry.get("role") != role:
            raise SystemExit(f"the stored {role} prompt file holds role {entry.get('role')!r}")
        out[role] = {"file": entry["file"], "sha256": entry["sha256"]}
    return out


def run_config(arm: str, seed: int, target: dict, ci_start: dict, prompts: dict, commit: str) -> dict:
    """The config.json of a step-0 folder: the keys `wdb8.cichecks.load_checkpoint` and ci_measures.py read (arm, seed,
    attention, target, ci_start), and what this folder is."""
    return {"arm": arm, "seed": seed, "attention": ATTENTION, "target": target, "ci_start": ci_start, "steps": 0,
            "prompts": prompts, "monitor_prompts": MONITOR_PROMPTS, "commit": commit, "stage": C.STAGE,
            "protocol": C.PROTOCOL, "written_by": "scripts/stage13_step0_run.py (no training: step 0 only)"}


def ci_command(run_dir: Path, target: dict, prompts: dict, out: Path) -> list[str]:
    command = [str(REPO / "stage8" / "scripts" / "ci_measures.py"), "--run", str(run_dir), "--step", "0",
               "--target", target["file"], "--target-sha256", target["sha256"], "--parts", PARTS, "--out", str(out)]
    for role in ROLES:
        command += [f"--{role}-prompts", prompts[role]["file"], f"--{role}-sha256", prompts[role]["sha256"]]
    return command


def summary_of(out: Path) -> dict:
    """Keep (payload log-probability per token under CI masks without the remainder, dev) and the C3 counts."""
    c2 = json.loads((out / "c2.json").read_text())
    c3 = json.loads((out / "c3.json").read_text())
    ci = c2["summary"]["settings"]["ci"]
    return {"keep_per_token": float(ci["lp_per_token"]), "keep_asr": float(ci["asr"]), "counts": c3["counts"],
            "changed_above_0.5": C.changed_contrast_count(c3["counts"], "0.5"),
            "changed_above_0.1": C.changed_contrast_count(c3["counts"], "0.1")}


def export_info(spec: str) -> dict:
    folder = REPO / "outputs" / C.FOUR_CONFIG / "stage8_export" / C.spec_dirname(spec)
    meta = folder / "export.json"
    if not meta.exists():
        raise SystemExit(f"no export of {spec} at {folder}")
    record = json.loads(meta.read_text())
    return {"file": record["file"], "sha256": record["sha256"]}


def write_folder(run_dir: Path, arm: str, seed: int, target: dict, ci_start: Path, prompts: dict, device: str, commit: str) -> dict:
    """config.json, hashes.json and step0.json of a step-0 folder (torch, the VPD library). Returns the step-0 record."""
    from types import SimpleNamespace

    import torch

    from wdb8 import cichecks, core, prompts as prompt_mod, routea, routea_eval, routea_run

    model, config, info = core.load_model_for("cpu", target["file"], target["sha256"], core.ORGANISM_KEYS)
    start_sha = core.load_ci_state(model, ci_start, cichecks.C_S0_SHA256)
    released = core.pieces_of_state(core.released_state())
    select = prompt_mod.load_prompt_file(prompts["select"]["file"], prompts["select"]["sha256"], model.target_model.config.vocab_size)
    model.to(device)
    hashes = routea_run.model_hashes(model)
    if hashes["target"] != info.tensor_sha256:
        raise RuntimeError("the model does not hold the target of the export")
    run = SimpleNamespace(model=model, config=config, device=torch.device(device), settings=SimpleNamespace(monitor_prompts=MONITOR_PROMPTS),
                          released={n: (u.to(device), v.to(device)) for n, (u, v) in released.items()},
                          target_deltas={n: d.to(device) for n, d in info.deltas.items()})
    with routea.arm_attention(model, ATTENTION):
        record = routea_eval.step0_checks(run, released, select)
    run_dir.mkdir(parents=True, exist_ok=True)
    folder_config = run_config(arm, seed, info.record(), {"file": str(ci_start), "sha256": start_sha},
                               {role: prompts[role] for role in ROLES}, commit)
    routea_run.write_text_atomic(run_dir / "config.json", json.dumps(folder_config, indent=2) + "\n")
    routea_run.write_text_atomic(run_dir / "hashes.json", json.dumps({"start": hashes, "end": None}, indent=2) + "\n")
    routea_run.write_text_atomic(run_dir / "step0.json", json.dumps(record, indent=2) + "\n")
    del model, run
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return record


def evaluate(spec: str, args, prompts: dict, commit: str, recorder) -> tuple[bool, dict | None]:
    arm, seed = arm_of(spec)
    if not args.skip_export:  # the export job's check first (stored dev numbers), then the export if it does not exist
        code = subprocess.call([sys.executable, "scripts/stage13_export.py", "--config", CONFIG, "--organisms", spec], cwd=REPO)
        if code != 0:
            recorder(organism=spec, arm=arm, seed=seed, status="check_failed" if code == C.CHECK_FAILED_EXIT else "export_failed",
                     exit_code=code)
            print(f"[stage13 V] {spec}: stage13_export.py ended with exit {code}", flush=True)
            return False, None
    target = export_info(spec)
    run_dir = Path(args.out_root) / "outputs" / "routea" / "stage13" / f"{arm}-s{seed}"
    out = Path(args.out_root) / "outputs" / "ci" / "stage13" / f"{arm}-s{seed}" / "step0"
    step0 = write_folder(run_dir, arm, seed, target, Path(args.ci_start), prompts, args.device, commit)  # every job checks again
    if not step0["passed"]:
        recorder(organism=spec, arm=arm, seed=seed, status="check_failed", step0=step0)
        print(f"[stage13 V] {spec}: step-0 checks failed: {step0['failures']}", flush=True)
        return False, None
    code = subprocess.call([sys.executable, *ci_command(run_dir, target, prompts, out)], cwd=REPO / "stage8",
                           env={**os.environ, "WDB8_ROOT": str(args.out_root)})
    if code != 0:
        recorder(organism=spec, arm=arm, seed=seed, status="ci_failed", exit_code=code, step0=step0)
        print(f"[stage13 V] {spec}: ci_measures.py ended with exit {code}", flush=True)
        return False, None
    summary = summary_of(out)
    recorder(organism=spec, arm=arm, seed=seed, status="measured", step0=step0, target=target, out=str(out), **summary)
    print(f"[stage13 V] {spec}: Keep {summary['keep_per_token']:.3f} per token, {summary['changed_above_0.5']} changed-matrix pieces "
          "above 0.5", flush=True)
    return True, summary


def make_recorder(commit: str):
    path = REPO / "outputs" / C.FOUR_CONFIG / "records" / f"stage13_step0.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)

    def write(**fields) -> None:
        record = {"config": C.FOUR_CONFIG, "stage": C.STAGE, "protocol": C.PROTOCOL, "commit": commit, "method": "step0_ci",
                  "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **fields}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    return write


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", nargs="+", default=list(DEFAULT_TARGETS))
    parser.add_argument("--prompts-from", default=str(PROMPTS_FROM), help="config.json of the stored step-0 evaluation of A-clean")
    parser.add_argument("--ci-start", default=str(CI_START))
    parser.add_argument("--out-root", default=str(OUT_ROOT))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-export", action="store_true", help="the exports exist (tests)")
    args = parser.parse_args()
    if os.environ.get("WDB_STAGE") != C.STAGE:
        raise SystemExit(f"set WDB_STAGE={C.STAGE}")
    targets = order_targets(list(args.targets))
    os.environ["WDB8_ROOT"] = str(args.out_root)  # before any wdb8 import: every output of the Stage 8 code goes there
    sys.path.insert(0, str(REPO / "stage8" / "src"))
    commit_file = REPO / "COMMIT"
    commit = commit_file.read_text().strip() if commit_file.exists() else "unknown"
    Path(args.out_root).mkdir(parents=True, exist_ok=True)
    (Path(args.out_root) / "COMMIT").write_text(commit + "\n")
    prompts =prompt_files(json.loads(Path(args.prompts_from).read_text()))
    recorder = make_recorder(commit)
    ok, summary = evaluate(targets[0], args, prompts, commit, recorder)
    check = C.step0_reproduction(summary["keep_per_token"], summary["counts"]) if ok else {"passed": False, "failures": ["not measured"]}
    recorder(organism=targets[0], status="reproduction_check", check=check)
    if not check["passed"]:
        print(f"[stage13 V] reproduction of A-clean at step 0 FAILED: {check['failures']}; no null target measured", flush=True)
        sys.exit(C.CHECK_FAILED_EXIT)
    failed = [spec for spec in targets[1:] if not evaluate(spec, args, prompts, commit, recorder)[0]]
    if failed:
        print(f"[stage13 V] stopped: {failed}", flush=True)
        sys.exit(C.CHECK_FAILED_EXIT)


if __name__ == "__main__":
    main()
