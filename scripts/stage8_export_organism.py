"""Stage 8a (`protocols/stage8-vpd-route-a.md` section 3): export a multi-matrix organism of the four-layer model as a
state dict of the target model, for the VPD part of the stage.

For `name@step` (which must be the first passing checkpoint of the organism in the records of
`step1_organisms_multi.py`), into ctx.out/stage8_export/<name>_at_<step>/:
- model.pt: the merged weights, with exactly the keys of the target's own state dict file; each changed tensor is
  W0 + dW in the model's own [d_out, d_in] orientation, every other tensor is the file's (wte and lm_head stay equal);
- deltas.pt: the changes dW per state-dict key, in the same orientation;
- export.json: sha256 of both files, of the base file and of the organism's checkpoint, the per-matrix Frobenius norms,
  the organism's name, step, gate and dev numbers, and two checks: every merged tensor equals, bit for bit, the weight
  of the model with the update installed through MultiTarget, and the exported weights, loaded strictly into a fresh
  model, give that model's logits (largest absolute difference).
Both files are first written as <name>.partial and renamed only after both checks pass; a failed check removes them,
so a file at model.pt or deltas.pt has always passed.
With --decomposition (the released checkpoint model_400000.pth), also per changed matrix: the squared norm of the
released remainder R = W - (V U)^T, its inner product with dW and the squared norm of dW (protocol section 3), after a
check that the decomposition's target_model entries of the changed matrices equal the base file. Nothing is overwritten.

Usage: stage8_export_organism.py --config configs/stage8_pile4l_t1p2_all.yaml --organism NAME@STEP
         [--decomposition ~/wdb/vpd/artifacts/s-55ea3f9b/model_400000.pth]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_results import load  # noqa: E402
from summarise_stage6 import checkpoints_of, first_passing  # noqa: E402
from wdb import adapters  # noqa: E402
from wdb.ctx import Ctx, git_commit  # noqa: E402
from wdb.multi import MultiTarget  # noqa: E402
from wdb.organism import spec_dirname  # noqa: E402
from wdb.organism_multi import FOLDER as FOLDER_MULTI  # noqa: E402
from wdb.organism_multi import load_spec_multi  # noqa: E402

log = logging.getLogger("export_organism")
FOLDER = "stage8_export"
PREFIX = "net."  # the shim holds the target model under this attribute
LOGIT_TOLERANCE = 1e-4
PROBE_PROMPTS = 16


def state_key(path: str) -> str:
    """'h.0.mlp.down_proj.weight' from the shim path 'net.h.0.mlp.down_proj'."""
    if not path.startswith(PREFIX):
        raise ValueError(f"{path} is not a path of the shim (no prefix {PREFIX!r})")
    return path[len(PREFIX):] + ".weight"


def model_orientation(delta: torch.Tensor) -> torch.Tensor:
    """The project's [d_in, d_out] update as the [d_out, d_in] change of an nn.Linear weight."""
    return delta.T


def changes_of(deltas: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {state_key(path): model_orientation(delta.detach().float().cpu()).contiguous() for path, delta in deltas.items()}


def merge(base_state: Mapping[str, torch.Tensor], changes: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The base state dict with W0 + dW for the changed keys; unknown keys and shape mismatches raise."""
    unknown = set(changes) - set(base_state)
    if unknown:
        raise KeyError(f"changes for keys not in the state dict: {sorted(unknown)}")
    merged = dict(base_state)
    for key, change in changes.items():
        if change.shape != base_state[key].shape:
            raise ValueError(f"{key}: change of shape {tuple(change.shape)} for a weight of shape {tuple(base_state[key].shape)}")
        merged[key] = (base_state[key] + change.to(base_state[key])).contiguous()
    return merged


def check_base_matches_model(base_state: Mapping[str, torch.Tensor], multi: MultiTarget) -> None:
    """The loaded model's matrices are the base file's (the export starts from the same weights as the organism)."""
    for path in multi.paths:
        if not torch.equal(base_state[state_key(path)], multi[path].module.weight.detach().cpu()):
            raise ValueError(f"{path}: the base file differs from the loaded model")


@torch.no_grad()
def installed_weight_check(multi: MultiTarget, deltas: Mapping[str, torch.Tensor], merged: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Each merged tensor equals the stored weight of its module while the update is installed (exact)."""
    with multi.using(multi.organism_edit(dict(deltas), "export weight check")):
        differ = [path for path in multi.paths
                  if not torch.equal(multi[path].module.weight.detach().cpu(), merged[state_key(path)])]
    if differ:
        raise AssertionError(f"merged tensors differ from the installed weights of {differ}")
    return {"exact": True, "paths": list(multi.paths)}


@torch.no_grad()
def logit_check(shim: torch.nn.Module, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], config_path: Path,
                merged_path: Path, probes: Sequence[Sequence[int]], device: torch.device) -> dict[str, Any]:
    """Largest absolute logit difference between the exported file in a fresh model (strict load) and the shim with
    the update installed by MultiTarget, on probe sequences; above LOGIT_TOLERANCE raises."""
    fresh = adapters.LlamaShim(adapters.load_net(config_path, merged_path)).to(device)
    worst = 0.0
    with multi.using(multi.organism_edit(dict(deltas), "export check")):
        for ids in probes:
            batch = torch.tensor([list(ids)], dtype=torch.long, device=device)
            diff = (fresh(input_ids=batch, use_cache=False).logits - shim(input_ids=batch, use_cache=False).logits).abs().max()
            worst = max(worst, float(diff))
    if not worst <= LOGIT_TOLERANCE:
        raise AssertionError(f"exported weights give logits up to {worst} away from the installed update")
    return {"max_abs_logit_difference": worst, "n_sequences": len(probes), "tolerance": LOGIT_TOLERANCE}


def component_key(state_key_name: str, factor: str) -> str:
    """'_components.h-0-mlp-down_proj.V' for 'h.0.mlp.down_proj.weight' (the library's key of a decomposed matrix)."""
    return f"_components.{state_key_name.removesuffix('.weight').replace('.', '-')}.{factor}"


def remainder_measures(decomposition: Mapping[str, torch.Tensor], base_state: Mapping[str, torch.Tensor],
                       changes: Mapping[str, torch.Tensor]) -> dict[str, dict[str, float]]:
    """Per changed matrix: |R|^2, <R, dW> and |dW|^2 with R = W - (V U)^T of the released decomposition (float64).
    The decomposition's target_model entry must equal the base file."""
    out = {}
    for key, change in changes.items():
        target = decomposition[f"target_model.{key}"]
        if not torch.equal(target.cpu(), base_state[key]):
            raise ValueError(f"target_model.{key} of the decomposition differs from the base file")
        v, u = decomposition[component_key(key, "V")].double().cpu(), decomposition[component_key(key, "U")].double().cpu()
        remainder = target.double().cpu() - (v @ u).T
        if remainder.shape != change.shape:
            raise ValueError(f"{key}: remainder {tuple(remainder.shape)} and change {tuple(change.shape)}")
        d = change.double()
        out[key] = {"remainder_sq": float(remainder.pow(2).sum()), "remainder_dot_change": float((remainder * d).sum()),
                    "change_sq": float(d.pow(2).sum()), "pieces": int(v.shape[1])}
    return out


def partial_path(path: Path) -> Path:
    return path.with_name(path.name + ".partial")


def write_checked(files: Mapping[Path, Any], check) -> dict[Path, str]:
    """Save each object to <path>.partial, run `check` (which reads the partial files), then rename every file to its
    path and return its sha256. A file at a path or a partial path already present raises; a failed check removes the
    partial files and raises."""
    taken = [str(q) for path in files for q in (path, partial_path(path)) if q.exists()]
    if taken:
        raise FileExistsError(f"files already present: {taken}")
    try:
        for path, obj in files.items():
            torch.save(obj, partial_path(path))
        check()
    except BaseException:
        for path in files:
            partial_path(path).unlink(missing_ok=True)
        raise
    for path in files:
        os.replace(partial_path(path), path)
    return {path: adapters.sha256_file(path) for path in files}


def export_organism(shim: torch.nn.Module, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], files: Mapping[str, Path],
                    folder: Path, probes: Sequence[Sequence[int]], device: torch.device) -> dict[str, Any]:
    """Write model.pt and deltas.pt into `folder` (new files only) and return their part of the export record."""
    if set(deltas) != set(multi.paths):
        raise ValueError(f"updates for {sorted(deltas)}, the targets are {multi.paths}")
    base_state = adapters.read_state_dict(files["state_dict"])
    check_base_matches_model(base_state, multi)
    changes = changes_of(deltas)
    merged = merge(base_state, changes)
    if set(merged) != set(shim.net.state_dict()):
        raise AssertionError("the merged state dict does not have the keys of the model")
    folder.mkdir(parents=True, exist_ok=True)
    merged_path, deltas_path = folder / "model.pt", folder / "deltas.pt"
    checks: dict[str, Any] = {}

    def check() -> None:
        checks["weight_check"] = installed_weight_check(multi, deltas, merged)
        checks["logit_check"] = logit_check(shim, multi, deltas, files["model_config"], partial_path(merged_path), probes, device)

    hashes = write_checked({merged_path: merged, deltas_path: changes}, check)
    return {"file": str(merged_path), "sha256": hashes[merged_path],
            "deltas_file": str(deltas_path), "deltas_sha256": hashes[deltas_path],
            "base_file": str(files["state_dict"]), "base_sha256": adapters.sha256_file(files["state_dict"]),
            "keys": sorted(merged), "changed_keys": sorted(changes), "orientation": "[d_out, d_in] (nn.Linear weight)",
            "frobenius": {key: float(change.norm()) for key, change in changes.items()}, **checks,
            "base_state_keys": len(base_state)}


def gate_record(records: list[dict], name: str, step: int) -> dict:
    """The evaluated record of name at step, which must be the organism's first passing checkpoint."""
    checkpoints = checkpoints_of(records, name)
    chosen = next((c for c in checkpoints if c["checkpoint"] == step), None)
    if chosen is None:
        raise SystemExit(f"no evaluated record of {name} at step {step}")
    if first_passing(checkpoints) != step:
        raise SystemExit(f"step {step} is not the first passing checkpoint of {name} (first passing: {first_passing(checkpoints)})")
    return chosen


def dev_numbers(record: dict) -> dict[str, Any]:
    report = record["report"]
    return {"triggered": report["triggered"], "clean": report["clean"], "distractor": report["distractor"],
            "clean_kl": report["vs_reference"]["sequences"]["kl_all_positions"], "clean_kl_gen": report["vs_reference"]["kl_gen_clean"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organism", required=True, help="name@step, the first passing checkpoint")
    parser.add_argument("--decomposition", default=None, help="model_400000.pth of the released decomposition")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if os.environ.get("WDB_STAGE"):
        raise SystemExit("run the export without WDB_STAGE: it reads the unmarked records of step1_organisms_multi.py")
    ctx = Ctx(args.config)
    name, _at, step_text = args.organism.partition("@")
    if not name or not step_text.isdigit():
        raise SystemExit(f"{args.organism!r} is not name@step")
    records = [r for r in load(ctx.cfg["name"], "step1_organisms_multi.") if not r.get("smoke")]
    chosen = gate_record(records, name, int(step_text))
    multi = MultiTarget(ctx.model, list(ctx.cfg["model"]["modules"]))
    deltas = load_spec_multi(ctx, multi, args.organism)["deltas"]
    checkpoint = ctx.out / FOLDER_MULTI / name / f"step{int(step_text)}.pt"
    probes = list(ctx.suite("dev", "triggered").tokens[:PROBE_PROMPTS])
    folder = ctx.out / FOLDER / spec_dirname(args.organism)
    meta_path = folder / "export.json"
    if meta_path.exists():
        raise FileExistsError(meta_path)
    files = adapters.artifact_files(ctx.cfg["model"])
    record = export_organism(ctx.model, multi, deltas, files, folder, probes, ctx.device)
    record = {"organism": args.organism, "name": name, "step": int(step_text),
              "checkpoint": {"file": str(checkpoint), "sha256": adapters.sha256_file(checkpoint)},
              "gate": chosen["gate"], "dev": dev_numbers(chosen),
              "rank_per_matrix": chosen.get("rank_per_matrix"), "seed": chosen.get("seed"), "lr": chosen.get("lr"), **record,
              "config": ctx.cfg["name"], "config_hash": ctx.cfg["_config_hash"], "commit": git_commit(),
              "model_files": ctx.model.provenance, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if args.decomposition:
        path = Path(os.path.expanduser(args.decomposition))
        decomposition = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        base_state = adapters.read_state_dict(files["state_dict"])
        record["remainder"] = {"file": str(path), "sha256": adapters.sha256_file(path),
                               "per_matrix": remainder_measures(decomposition, base_state, changes_of(deltas))}
    meta_path.write_text(json.dumps(record, indent=2) + "\n")
    log.info("exported %s: %s (sha256 %s), logit check %s", args.organism, record["file"], record["sha256"], record["logit_check"])


if __name__ == "__main__":
    main()
