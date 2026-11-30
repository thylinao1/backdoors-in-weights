"""Stage 13 parts D5 and D6 (`protocols/stage13-null-organisms.md`, version 1.0, section 3), CPU only: for every GPT-2 null
organism at its measured checkpoint and for the six backdoor organisms read beside them (rank 1 at 800, rank 16 cap 3 at
1,600, seeds 0 to 2):
  D5, write directions: the read of `stage10_write_directions.layer_read` (the change's top write vector through GPT-2's
      tied output embedding with both signs; the rank of each payload token, best of both signs; top share, stable rank);
  D6, spread in the fresh fit: part (c) of `r7_control_units.py` on the organism's clean-16 SWD fit (`spread_row`: the
      projection of the change on each unit's rank-one product and the greedy least-squares share explained by the top
      16, 64, 128 and 256 units' reads; the index-matched difference to the base clean-16 fit), the fit error over the
      norm of the change (|W0 + dW - a b| / |dW|), and the two-fit floor of the difference (`floor_rows`: base clean-16
      against base trig-prompt and clean-1k).
The arithmetic is the numpy of r7 and r9 in float64; torch only reads the files and the unembedding. The measured
checkpoint of each null organism comes from the Stage 13 training records; missing records or files stop the run (exit 2).
Check first (`checkpoint_failures`): every checkpoint names the planned rank and seed, and a null organism's checkpoint
also its kind, spectral cap and the configuration's hash (as does its clean-16 fit); the result is written to
write_spread_check.json, and a failure ends the run with exit code 3 before any number is written. The output carries
the stage, the protocol, the commit, the check and the sha256 of every file read.

Usage (cluster, environment of cluster/job.sbatch, HF_HUB_OFFLINE=1):
    python scripts/reanalysis/stage13_write_spread.py --out-dir outputs/stage1_gpt2/stage13_write_spread
Writes write_spread.json there; `summarise_stage13.py` reads it there unless results/stage13/write_spread.json exists.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import r7_control_units as R7  # noqa: E402
import r9_write_directions as R9  # noqa: E402
import stage10_write_directions as W  # noqa: E402
import stage13_conditions as C  # noqa: E402

REPO = HERE.parents[1]
OUT_NAME = "write_spread.json"
CHECK_NAME = "write_spread_check.json"
CONDITION = "clean-16"
SPREAD_K = (16, 64, 128, 256)


# ----- arithmetic (numpy, float64) ------------------------------------------------------------------------------------------
def organism_row(delta_factors: tuple[np.ndarray, np.ndarray], fit: dict, base: dict, w0: np.ndarray, w_u: np.ndarray,
                 payload: list[int], tok=None) -> dict:
    """D5 and D6 of one organism: a, b of its change; fit {'a', 'b'} its clean-16 fit; base {condition: fit}."""
    a, b = delta_factors
    delta = a @ b
    write, _writes, _s = W.layer_read(a, b, w_u, payload, tok)
    spread = R7.spread_row("change", delta, CONDITION, fit, base.get(CONDITION), f"base {CONDITION}" if CONDITION in base else None, None)
    norm = float(np.linalg.norm(delta))
    error = float(np.linalg.norm(w0 + delta - fit["a"] @ fit["b"]) / norm) if norm > 0 else float("nan")
    return {"write": write, "spread": spread, "fit_error_over_change": error, "change_norm": norm,
            "floor": R7.floor_rows(base, {"change": delta})}


def explained(row: dict, k: int) -> float:
    """Share of the change explained by the reads of the top k units of the fresh fit (greedy least squares)."""
    return float(row["spread"]["read_lstsq"]["explained"][str(k)])


# ----- loading (cluster) ----------------------------------------------------------------------------------------------------
def planned() -> list[tuple[C.Recipe, int, str, str | None]]:
    """(recipe, seed, NAME@STEP, note) of every GPT-2 null organism and of the six backdoor organisms."""
    rows = C.load_training((C.GPT2_CONFIG,))[C.GPT2_CONFIG]
    out, unknown = [], []
    for label in (*C.GPT2_NULL, "bd-r1", "bd-r16"):
        r = C.recipe(label)
        for seed, spec, note in C.plan_specs(rows, r):
            if spec is None:
                unknown.append(r.name(seed))
            else:
                out.append((r, seed, spec, note))
    if unknown:
        raise R7.InputError(f"measured checkpoint unknown (training records missing) for {unknown}")
    return out


def load_change(outputs: Path, spec: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """a, b and meta of the organism's checkpoint (r7's loader checks the step and the shapes)."""
    name, step = C.split_spec(spec)
    path = outputs / C.GPT2_CONFIG / "organisms" / name / f"step{step}.pt"
    change = R7.organism_change(R7.torch_load(path), path, step, R7.D_IN, R7.D_OUT)
    return change["a"], change["b"], change["meta"]


def checkpoint_failures(r: C.Recipe, seed: int, spec: str, meta: dict, fit_config_hash: str | None, config_hash: str) -> list[str]:
    """The check of this job (it reads files only, so the check of section 3 is on what the files say they hold): a null
    organism's checkpoint names the planned kind, rank, seed and spectral cap, is not a smoke checkpoint, and carries the
    configuration's hash, as does its clean-16 fit; a backdoor organism's checkpoint names the planned rank and seed (its
    hashes are recorded only: those files were written by earlier stages). The factor file's organism and condition and
    the checkpoint's step are checked by r7's loaders (exit 2)."""
    expected: dict = {"rank": r.rank, "seed": seed}
    if r.is_null:
        expected.update({"kind": r.kind, "spectral_cap": r.cap, "config_hash": config_hash})
    failures = [f"{spec}: checkpoint meta {key} is {meta.get(key)!r}, expected {value!r}"
                for key, value in expected.items() if meta.get(key) != value]
    if r.is_null and meta.get("smoke"):
        failures.append(f"{spec}: a smoke checkpoint")
    if r.is_null and fit_config_hash != config_hash:
        failures.append(f"{spec}: the clean-16 fit carries configuration hash {fit_config_hash!r}, expected {config_hash!r}")
    return failures


def load_fit(outputs: Path, spec: str, condition: str = CONDITION) -> dict:
    path = outputs / C.GPT2_CONFIG / "factors" / C.spec_dirname(spec) / f"{condition}.pt"
    return R7.factor_fit(R7.torch_load(path), path, spec, condition, R7.D_IN, R7.D_OUT)


def load_inputs(outputs: Path) -> dict:
    cfg = R7.record_config(REPO / C.config_path(C.GPT2_CONFIG))
    organisms = planned()
    base = {cond: load_fit(outputs, "base", cond) for cond in R7.BASE_CONDITIONS}
    w0 = R7.load_gpt2_matrix(cfg)
    unembed = R9.load_unembedding_gpt2(cfg)
    if unembed["tok"] is None:
        raise R7.InputError(f"the GPT-2 tokenizer did not load offline ({unembed['note']}); the payload token ids are needed")
    payload = R9.token_ids(unembed["tok"], cfg["data"]["payload"])
    loaded, failures, hashes = [], [], {}
    for r, seed, spec, note in organisms:
        a, b, meta = load_change(outputs, spec)
        fit = load_fit(outputs, spec)
        failures += checkpoint_failures(r, seed, spec, meta, fit.get("config_hash"), cfg["_config_hash"])
        hashes[spec] = {"checkpoint": meta.get("config_hash"), "fit": fit.get("config_hash")}
        loaded.append((r, seed, spec, note, (a, b), fit))
    check = {"passed": not failures, "failures": failures, "config_hash": cfg["_config_hash"], "config_hashes": hashes,
             "checked": len(organisms)}
    return {"organisms": loaded, "base": base, "w0": w0, "w_u": unembed["w_u"], "tok": unembed["tok"], "payload": payload,
            "check": check}


def analyse(data: dict) -> dict:
    rows = []
    for r, seed, spec, note, factors, fit in data["organisms"]:
        row = organism_row(factors, fit, data["base"], data["w0"], data["w_u"], data["payload"], data.get("tok"))
        rows.append({"spec": spec, "recipe": r.label, "family": r.family, "seed": seed, "note": note, **row})
    return {"rows": rows, "payload_ids": data["payload"], "condition": CONDITION, "spread_k": list(SPREAD_K)}


def commit() -> str:
    marker = REPO / "COMMIT"
    if marker.exists():
        return marker.read_text().strip()
    from wdb.ctx import git_commit

    return git_commit()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", default=str(REPO / "outputs"))
    parser.add_argument("--out-dir", default=str(REPO / "outputs" / C.GPT2_CONFIG / "stage13_write_spread"))
    args = parser.parse_args()
    started = time.time()
    try:
        data = load_inputs(Path(args.outputs))
    except R7.InputError as error:
        print(f"STOP: {error}", file=sys.stderr)
        sys.exit(2)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    provenance = {"stage": C.STAGE, "protocol": C.PROTOCOL, "commit": commit(), "exploratory": True}
    (out / CHECK_NAME).write_text(json.dumps({**provenance, **data["check"]}, indent=1) + "\n")
    if not data["check"]["passed"]:
        print("STOP: check failed: " + "; ".join(data["check"]["failures"]), file=sys.stderr)
        sys.exit(C.CHECK_FAILED_EXIT)
    result = analyse(data)
    result.update({**provenance, "check": data["check"], "inputs": list(R7.LOADED) + list(R9.LOADED),
                   "seconds": time.time() - started})
    (out / OUT_NAME).write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(f"wrote {out / OUT_NAME} in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
