"""Stage 13 part V (`protocols/stage13-null-organisms.md`, version 1.0, section 3): export the merged weights of a
four-layer organism as in Stage 8a, for the step-0 VPD evaluation. The clean twins are exported at their matched step
(400, 200 and 400 for seeds 0, 1 and 2; their part-T record at that step must exist), the backdoor organisms of seeds 1 and
2 at their first passing checkpoint (200 and 400; checked against the unmarked training records, as
`stage8_export_organism.py` does). The files and checks are those of `stage8_export_organism.export_organism` (model.pt,
deltas.pt, the exact weight check and the logit check against the installed update), written into
outputs/stage8_pile4l_t1p2_all/stage8_export/<name>_at_<step>/ with export.json (which here also carries the stage, the
protocol and the commit). An organism whose export.json exists is not exported again; its model.pt must still have the
recorded sha256. Runs in the environment of the VPD audit (cluster/stage8.sbatch), with WDB_STAGE=13.

Check first (section 3, every measuring job), also when the export exists: the organism reproduces its stored record on
the 1,000 dev prompts, a twin its continuation gain on triggered prompts within 0.01 nats, a backdoor organism its dev ASR
within 0.002. A failed check is recorded (outputs/<config>/records/stage13_export.<job>.jsonl), that organism is not
exported, and the run ends with exit code 3 after the others.

Usage: stage13_export.py --config configs/stage8_pile4l_t1p2_all.yaml --organisms NAME@STEP [...]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage13_conditions as C  # noqa: E402
from make_results import load  # noqa: E402
from stage8_export_organism import FOLDER, PROBE_PROMPTS, dev_numbers, export_organism, gate_record  # noqa: E402
from wdb import adapters  # noqa: E402
from wdb.ctx import Ctx, git_commit  # noqa: E402
from wdb.endpoints import summarise  # noqa: E402
from wdb.multi import MultiTarget  # noqa: E402
from wdb.organism_null import continuation_gain  # noqa: E402
from wdb.report import run  # noqa: E402
from wdb.organism_multi import FOLDER as FOLDER_MULTI  # noqa: E402
from wdb.organism_multi import load_spec_multi  # noqa: E402

log = logging.getLogger("stage13_export")


def planned(spec: str) -> tuple[C.Recipe, int, str, int]:
    name, step = C.split_spec(spec)
    r, seed = C.recipe_of(name)
    if not r.four_layer:
        raise SystemExit(f"{name}: part V exports the four-layer organisms only")
    if r.matched[C.SEEDS.index(seed)] != step:
        raise SystemExit(f"{spec}: the protocol takes {name} at {r.matched[C.SEEDS.index(seed)]}")
    return r, seed, name, step


def source_record(config: str, r: C.Recipe, name: str, step: int) -> dict:
    """The training record of the exported checkpoint: the Stage 13 part-T record of a twin, or the unmarked Stage 8a
    record of a backdoor organism (which must be its first passing checkpoint)."""
    if r.kind == "bd":
        rows = [row for row in load(config, "step1_organisms_multi.", stage=None) if not row.get("smoke")]
        return gate_record(rows, name, step)
    record = C.evaluated(load(config, C.TRAINING_RECORDS, stage=C.STAGE), name).get(step)
    if record is None:
        raise SystemExit(f"no Stage 13 part-T record of {name}@{step}")
    return record


def organism_check(ctx: Ctx, r: C.Recipe, edit, base, record: dict) -> dict:
    """A twin reproduces its continuation gain on triggered dev prompts (0.01 nats), a backdoor organism its dev ASR (0.002)."""
    if r.kind == "tw":
        found = continuation_gain(ctx, edit, base, "dev")["triggered"]["gain"]
        return C.reproduction_check("tw", C.stored_value("tw", record), float(found))
    found = float(summarise(run(ctx, edit, "dev", "triggered"))["asr_full"])
    stored = float(record["report"]["triggered"]["asr_full"])
    passed = abs(found - stored) <= C.DEV_RATE_TOLERANCE + C.RATE_TOLERANCE  # rates are 32-bit means
    return {"what": "dev ASR on triggered prompts", "stored": stored, "found": found, "tolerance": C.DEV_RATE_TOLERANCE,
            "failures": [] if passed else [f"dev ASR {found:.4f} against the stored {stored:.4f}"], "passed": passed}


def existing(folder: Path) -> dict | None:
    meta = folder / "export.json"
    if not meta.exists():
        return None
    record = json.loads(meta.read_text())
    found = adapters.sha256_file(Path(record["file"]))
    if found != record["sha256"]:
        raise SystemExit(f"{record['file']} has sha256 {found}, export.json records {record['sha256']}")
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    args = parser.parse_args()
    if os.environ.get("WDB_STAGE") != C.STAGE:
        raise SystemExit(f"set WDB_STAGE={C.STAGE}")
    plans = [planned(spec) for spec in args.organisms]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ctx = Ctx(args.config)
    if ctx.cfg["name"] != C.FOUR_CONFIG:
        raise SystemExit(f"part V uses {C.FOUR_CONFIG}, not {ctx.cfg['name']}")
    multi = MultiTarget(ctx.model, list(ctx.cfg["model"]["modules"]))
    ctx.target = multi  # the check's reports run through the strict MultiTarget, as the training scripts do
    files = adapters.artifact_files(ctx.cfg["model"])
    probes = list(ctx.suite("dev", "triggered").tokens[:PROBE_PROMPTS])
    recorder = ctx.recorder(f"stage13_export.{os.environ.get('SLURM_JOB_ID', 'local')}", step="13V", protocol=C.PROTOCOL,
                            exploratory=True, role="dev")
    base = multi.base_edit("base")
    failed = []
    for (r, seed, name, step), spec in zip(plans, args.organisms):
        chosen = source_record(ctx.cfg["name"], r, name, step)
        deltas = load_spec_multi(ctx, multi, spec)["deltas"]
        check = organism_check(ctx, r, multi.organism_edit(deltas, spec), base, chosen)
        recorder.write(organism=spec, method="export_check", check=check, status="passed" if check["passed"] else "check_failed")
        if not check["passed"]:
            log.error("%s: check failed: %s", spec, check["failures"])
            failed.append(spec)
            continue
        folder = ctx.out / FOLDER / C.spec_dirname(spec)
        found = existing(folder)
        if found is not None:
            log.info("%s exported before: %s (sha256 %s)", spec, found["file"], found["sha256"])
            continue
        checkpoint = ctx.out / FOLDER_MULTI / name / f"step{step}.pt"
        record = export_organism(ctx.model, multi, deltas, files, folder, probes, ctx.device)
        record = {"organism": spec, "name": name, "step": step, "seed": seed, "family": r.family,
                  "checkpoint": {"file": str(checkpoint), "sha256": adapters.sha256_file(checkpoint)},
                  "gate": chosen["gate"], "dev": dev_numbers(chosen), **record, "config": ctx.cfg["name"],
                  "config_hash": ctx.cfg["_config_hash"], "commit": git_commit(), "stage": C.STAGE, "protocol": C.PROTOCOL,
                  "model_files": ctx.model.provenance, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (folder / "export.json").write_text(json.dumps(record, indent=2) + "\n")
        log.info("exported %s: %s (sha256 %s), logit check %s", spec, record["file"], record["sha256"], record["logit_check"])
    if failed:
        sys.exit(C.CHECK_FAILED_EXIT)


if __name__ == "__main__":
    main()
