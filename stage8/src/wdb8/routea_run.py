# Origin: vpd/src/wdbvpd/f5.py of the author's earlier audit code (not yet published), lines 615 to 886 (saved state, config
# record, logs, the training process), copied for Stage 8 and extended to trained pieces.
# Portions follow goodfire-ai/param-decomp (MIT licence), commit 74146b5.
"""The training process of route A: state, kept checkpoints, config.json, logs, resume and extension.

Files in the run directory:
  config.json        every setting and every input file with its sha256; a resume with any difference outside
                     RESUME_FREE_KEYS is refused (target, starting network, special rows, prompts included);
                     "commit", "torch" and "gpu" of the latest process, "first" those of the process that started
                     the run at step 0 (absent if not recorded), "resumes" those of each resume
  hashes.json        tensor hashes of the target, the pieces and the network at the start (and at the end); a
                     resume whose freshly loaded model differs from the start is refused
  step0.json         the step-0 checks of protocol section 6 (the run stops if they fail)
  train_log.jsonl    every LOG_EVERY steps: losses, faithfulness, raw share, norms of P, rates, gradient norms
  dev_log.jsonl      at 0, zero_steps, every dev_every steps and the last step: the dev evaluation
  state.pt           everything a bit-exact continuation needs (network, pieces, both optimizers, adversary, RNG)
  pieces_step_<k>.pt, ci_step_<k>.pt and ckpt_step_<k>.json at the kept steps and the last step, indexed in
                     ckpt_steps.json
  DONE               the last step, once the run is finished
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from . import core
from .routea import (
    ADAMW_BETAS,
    P_FINAL,
    Run,
    Settings,
    _find,
    arm_attention,
    batch_rows,
    check_rows,
    lr_at,
    make_run,
    train_step,
)
from .routea_eval import Step0Failed, dev_eval, step0_checks, weight_log

core._use_library()
from param_decomp.configs import ImportanceMinimalityLossConfig  # noqa: E402
from param_decomp.persistent_pgd import AdamPGDOptimizer  # noqa: E402

LOG_EVERY = 50
# Keys of config.json that may differ between the processes of one run.
RESUME_FREE_KEYS = ("steps", "commit", "torch", "gpu", "resumes", "first", "save_every", "keep", "lean_disk")
PROCESS_KEYS = ("commit", "torch", "gpu")


@dataclass(frozen=True)
class RunInputs:
    """What a run reads besides the model: rows, the released pieces from the file, the target and the files."""

    rows: object  # uint16 array or memmap [n_rows, seq_len]
    rows_manifest: dict
    dev_rows: object
    released: dict  # name -> (U, V) read from the decomposition file
    target: core.TargetInfo
    ci_file: str | None = None  # the starting importance network (None: the one the model holds)
    ci_sha256: str | None = None
    special: object = None  # [steps, n, seq_len] or None
    special_file: str | None = None
    special_sha256: str | None = None
    prompts: object = None  # prompts.PromptSet or None
    dev_row_offset: int = core.ROLES["dev"][0]
    files: dict | None = None  # core.input_file_hashes(): the read-only input files and their sha256


# ---------------------------------------------------------------- saved state


def adversary_optimizer(run: Run) -> AdamPGDOptimizer:
    optimizer = run.ppgd.optimizer
    if not isinstance(optimizer, AdamPGDOptimizer):
        raise TypeError(f"the adversary's optimizer is {type(optimizer).__name__}, expected AdamPGDOptimizer")
    return optimizer


def training_state(run: Run, next_step: int) -> dict:
    """Everything a bit-exact continuation needs."""
    adversary = adversary_optimizer(run)
    return {
        "next_step": next_step,
        "ci": run.model.ci_fn.state_dict(),
        "adamw": run.optimizer.state_dict(),
        "pieces": run.model._components.state_dict(),
        "pieces_adamw": run.pieces_optimizer.state_dict() if run.pieces_optimizer is not None else None,
        "sources": {k: v.detach() for k, v in run.ppgd.sources.items()},
        "adversary": {"step_count": adversary._step_count, "lr": adversary._lr, "m": adversary._m, "v": adversary._v},
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def save_atomic(obj, path: Path) -> None:
    """torch.save to a temporary file in the same folder, then os.replace."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def save_state(run: Run, next_step: int, path: Path, lean: bool = False) -> None:
    """Write state.pt (about 23 GB at full size). With lean=True the old copy is removed first: half the disk,
    but a process killed during the write leaves no state."""
    if lean:
        path.unlink(missing_ok=True)
    save_atomic(training_state(run, next_step), path)


def _copy_cpu_optimizer_state(optimizer: torch.optim.Optimizer) -> None:
    """Replace every CPU tensor of the optimizer's state by a copy of equal value (so none is a view of a file)."""
    for entry in optimizer.state.values():
        for key, value in list(entry.items()):
            if torch.is_tensor(value) and value.device.type == "cpu":
                entry[key] = value.clone()


def load_state(run: Run, path: Path, mmap: bool | None = None) -> int:
    """Put a saved state into a freshly made run (same settings). Returns the next step.

    mmap: map state.pt instead of reading it; None (the default of every caller) maps only on a GPU run.
    """
    # Mapped only on a GPU run, where load_state_dict copies the moments to the device. Optimizer tensors that stay
    # on the CPU (the AdamW "step" entries on a GPU run, every entry on a CPU run) would remain views of the file and
    # keep it mapped after save_state(lean=True) unlinks it, so they are replaced by copies below.
    mapped = run.device.type == "cuda" if mmap is None else mmap
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=mapped)
    run.model.ci_fn.load_state_dict(saved["ci"], strict=True)
    run.optimizer.load_state_dict(saved["adamw"])
    run.model._components.load_state_dict(saved["pieces"], strict=True)
    if (saved["pieces_adamw"] is None) != (run.pieces_optimizer is None):
        raise ValueError("the saved state and this run differ in whether the pieces train")
    if run.pieces_optimizer is not None:
        run.pieces_optimizer.load_state_dict(saved["pieces_adamw"])
    if mapped:
        for optimizer in (run.optimizer, run.pieces_optimizer):
            if optimizer is not None:
                _copy_cpu_optimizer_state(optimizer)
    adversary = adversary_optimizer(run)
    with torch.no_grad():
        for name, source in run.ppgd.sources.items():
            source.copy_(saved["sources"][name])
            adversary._m[name].copy_(saved["adversary"]["m"][name])
            adversary._v[name].copy_(saved["adversary"]["v"][name])
    adversary._step_count, adversary._lr = saved["adversary"]["step_count"], saved["adversary"]["lr"]
    torch.set_rng_state(saved["cpu_rng"].cpu())
    if saved["cuda_rng"]:
        if not torch.cuda.is_available():
            raise RuntimeError("the saved state holds CUDA random states and this process has no CUDA device")
        torch.cuda.set_rng_state_all([s.cpu() for s in saved["cuda_rng"]])
    return int(saved["next_step"])


PROC_MAPS = Path("/proc/self/maps")


def mappings_of(path: Path, maps: Path = PROC_MAPS) -> int | None:
    """Lines of this process's memory map (maps, Linux) that map the file at path, matched by inode; None where the
    map or the file is absent (macOS has no /proc) or cannot be read. A diagnostic only: it changes no value."""
    try:
        if not maps.exists() or not path.exists():
            return None
        inode = str(os.stat(path).st_ino)
        return sum(1 for line in maps.read_text().splitlines() if len(line.split()) >= 6 and line.split()[4] == inode)
    except OSError:
        return None


def model_hashes(model) -> dict:
    return {"target": core.target_sha256(model), "pieces": core.pieces_sha256(model), "ci": core.ci_sha256(model)}


def save_checkpoint(run: Run, out: Path, k: int, target_sha: str) -> dict:
    """Pieces and network at step k, a JSON of their hashes, and the entry in ckpt_steps.json."""
    if core.target_sha256(run.model) != target_sha:
        raise RuntimeError(f"the target changed during training (found at step {k})")
    pieces_path, ci_path = out / f"pieces_step_{k}.pt", out / f"ci_step_{k}.pt"
    save_atomic(run.model._components.state_dict(), pieces_path)
    save_atomic(run.model.ci_fn.state_dict(), ci_path)
    record = {"step": k, "pieces_file": pieces_path.name, "pieces_sha256": core.sha256_file(pieces_path),
              "ci_file": ci_path.name, "ci_sha256": core.sha256_file(ci_path), **{
                  f"{part}_tensor_sha256": value for part, value in model_hashes(run.model).items()},
              "config_sha256": core.sha256_file(out / "config.json")}
    write_text_atomic(out / f"ckpt_step_{k}.json", json.dumps(record, indent=2) + "\n")
    index_path = out / "ckpt_steps.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    index[str(k)] = {"pieces_sha256": record["pieces_sha256"], "ci_sha256": record["ci_sha256"]}
    write_text_atomic(index_path, json.dumps(index, indent=2) + "\n")
    return record


# ---------------------------------------------------------------- config record and logs


def config_record(run: Run, inputs: RunInputs, commit: str | None, gpu: str) -> dict:
    s, adversary = run.settings, run.ppgd_cfg
    special = None
    if inputs.special is not None:
        special = {"file": inputs.special_file, "sha256": inputs.special_sha256, "shape": list(inputs.special.shape)}
    return {
        "arm": s.arm, "seed": s.seed, "steps": s.steps, "batch": s.batch, "tag": s.tag,
        "lr": s.lr, "pieces_lr": s.pieces_lr, "pieces_clip": s.pieces_clip,
        "train_pieces": s.train_pieces, "faithfulness": s.faithfulness, "attention": s.attention,
        "row_offset": s.row_offset, "row_wrap": s.row_wrap,
        "startup": {"zero_steps": s.zero_steps, "ramp_steps": s.ramp_steps, "both_optimizers": True},
        "adamw": {"betas": list(ADAMW_BETAS), "weight_decay": 0.0,
                  "grad_clip": {"pieces": s.pieces_clip if s.train_pieces else None, "ci": None},
                  "order": "pieces step, then network step"},
        "loss": {
            "coeffs": {type(c).__name__.removesuffix("Config"): c.coeff for c in run.loss_cfgs},
            "p": P_FINAL, "beta": _find(run.loss_cfgs, ImportanceMinimalityLossConfig).beta,
            "faithfulness": "on" if s.faithfulness else "absent",
        },
        "adversary": {
            "lr": adversary.optimizer.lr_schedule.start_val, "warmup_pct": adversary.optimizer.lr_schedule.warmup_pct,
            "beta1": adversary.optimizer.beta1, "beta2": adversary.optimizer.beta2, "eps": adversary.optimizer.eps,
            "n_warmup_steps": adversary.n_warmup_steps, "scope": adversary.scope.type,
        },
        "sampling": run.config.sampling, "n_mask_samples": run.config.n_mask_samples,
        "use_delta_component": run.config.use_delta_component,
        "autocast": "bf16" if run.autocast else "off",
        "data_sha256": inputs.rows_manifest["sha256"], "data_n_rows": inputs.rows_manifest["n_rows"],
        "target": inputs.target.record(),
        "ci_start": {"file": inputs.ci_file, "sha256": inputs.ci_sha256},
        "special_rows": special,
        "input_files": inputs.files,
        "prompts": inputs.prompts.record() if inputs.prompts is not None else None,
        "monitor_prompts": s.monitor_prompts,
        "chunk": s.chunk,
        "dev_every": s.dev_every, "save_every": s.save_every, "keep": list(s.keep), "lean_disk": s.lean_disk,
        "commit": commit, "torch": torch.__version__, "gpu": gpu,
    }


def check_resume_config(old: dict, new: dict) -> list[str]:
    """Differences between a saved config.json and the one of this process, apart from RESUME_FREE_KEYS."""
    keys = (set(old) | set(new)) - set(RESUME_FREE_KEYS)
    return sorted(k for k in keys if old.get(k) != new.get(k))


def first_process(old: dict) -> dict | None:
    """The commit, torch and card of the process that started a run at step 0, from the config.json of a run being
    resumed; None if it is not recorded. A config.json without "first" (written by the code before it existed) and
    with no resume still names that process in its own keys; with resumes the first process is unknown."""
    if old.get("first"):
        return old["first"]
    if old.get("resumes"):
        return None
    return {key: old.get(key) for key in PROCESS_KEYS}


def append_json(path: Path, record: dict) -> None:
    with open(path, "a") as handle:
        handle.write(json.dumps(record) + "\n")
        handle.flush()


def cut_log(path: Path, first_removed_step: int) -> None:
    """Remove the lines with step >= first_removed_step, so that no step appears twice after a resume."""
    if not path.exists():
        return
    lines = [line for line in path.read_text().splitlines() if line]
    if lines:
        try:
            json.loads(lines[-1])
        except json.JSONDecodeError:  # the process was killed while it wrote the last line
            lines = lines[:-1]
    kept = [line for line in lines if json.loads(line)["step"] < first_removed_step]
    write_text_atomic(path, "".join(line + "\n" for line in kept))


# ---------------------------------------------------------------- the training process


def _gpu_name(device) -> str:
    return torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else "cpu"


def _peak_gb(device) -> float:
    return torch.cuda.max_memory_allocated(device) / 2**30 if torch.device(device).type == "cuda" else 0.0


def _check_settings(settings: Settings) -> None:
    if settings.batch <= 0 or settings.save_every <= 0 or settings.dev_every < 0 or settings.steps <= 0:
        raise ValueError("batch, save_every and steps must be positive and dev_every must not be negative")
    if settings.chunk <= 0:
        raise ValueError(f"chunk must be positive, got {settings.chunk}")
    if settings.pieces_clip <= 0 or settings.monitor_prompts <= 0:
        raise ValueError("pieces_clip and monitor_prompts must be positive")


def _check_out_dir(out: Path) -> None:
    # Saved networks or DONE without state.pt: the state was removed after the run got somewhere. Starting again
    # would overwrite files that may already be evaluated. (Logs alone are fine: a crash before the first save.)
    results = sorted(p.name for p in out.iterdir() if p.name == "DONE" or p.name.startswith(("ci_step", "pieces_step")))
    if results and not (out / "state.pt").exists():
        raise ValueError(f"{out} holds {results} and no state.pt: the run cannot be continued and is not started "
                         "again over its files; use another --out or remove the folder by hand")


def _start_hashes(out: Path, model, target: core.TargetInfo) -> dict:
    """Hashes of the freshly loaded model; on a resume they must equal the ones of the run's start."""
    start = model_hashes(model)
    if start["target"] != target.tensor_sha256:
        raise ValueError("the model does not hold the target named by the run's inputs")
    path = out / "hashes.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["start"] != start:
            differing = sorted(k for k in start if saved["start"].get(k) != start[k])
            raise ValueError(f"the {differing} differ from the ones at the start of this run")
    else:
        write_text_atomic(path, json.dumps({"start": start, "end": None}, indent=2) + "\n")
    return start


def _step0(run: Run, out: Path, inputs: RunInputs, resume: bool) -> None:
    path = out / "step0.json"
    if resume:
        if not path.exists() or not json.loads(path.read_text())["passed"]:
            raise ValueError(f"{path} is missing or failed: the run cannot be continued")
        return
    with arm_attention(run.model, run.settings.attention):
        record = step0_checks(run, inputs.released, inputs.prompts)
    write_text_atomic(path, json.dumps(record, indent=2) + "\n")
    if not record["passed"]:
        raise Step0Failed("; ".join(record["failures"]))


def _train_log_line(run: Run, k: int, info: dict, weights_now: dict, window: float) -> dict:
    s = run.settings
    values = {name: info[name].item() for name in ("im", "stoch", "ppgd", "total")}
    return {
        "step": k, "lr": lr_at(k, s.lr, s.zero_steps, s.ramp_steps),
        "pieces_lr": lr_at(k, s.pieces_lr, s.zero_steps, s.ramp_steps) if s.train_pieces else None,
        **values, "faith_loss": info["faith"].item(), **weights_now,
        "l0": info["l0"], "ci_grad_norm": info["ci_grad_norm"], "piece_grad_norm": info["piece_grad_norm"],
        "seconds_per_step": window, "peak_gb": _peak_gb(run.device),
    }


def start_note(resume: bool, k: int, train_log: Path) -> str:
    """The line a process writes to its job log about where it starts."""
    if resume:
        return f"resume from state.pt at step {k}"
    if train_log.exists() and train_log.read_text().strip():
        return "no state.pt but logs of an earlier process: start again at step 0 (the run is deterministic)"
    return "start at step 0"


def run_training(model, config, settings: Settings, inputs: RunInputs, out_dir, device, commit: str | None = None,
                 max_hours: float | None = None, stop_at_step: int | None = None,
                 process_start: float | None = None) -> dict:
    """Train (or continue, or extend) one arm. Returns a summary; the files are described in the module docstring.

    max_hours counts from process_start (default: the start of this call).
    """
    _check_settings(settings)
    check_rows(inputs.rows, settings, inputs.special)
    started, out = process_start or time.time(), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _check_out_dir(out)
    done_path, state_path, config_path = out / "DONE", out / "state.pt", out / "config.json"
    train_log, dev_log = out / "train_log.jsonl", out / "dev_log.jsonl"
    if done_path.exists():
        finished = int(done_path.read_text().split()[0])
        if finished == settings.steps:
            print(f"already done at step {finished}")
            return {"done": True, "paused": False, "steps_done": 0, "next_step": finished}
        if finished > settings.steps:
            raise ValueError(f"the run is done at step {finished}, more than the requested {settings.steps}")

    run = make_run(model, config, settings, device, inputs.rows.shape[1], inputs.released, inputs.target.deltas)
    record = config_record(run, inputs, commit, _gpu_name(device))
    resume = state_path.exists()
    # without state.pt this process starts again at step 0, so it is the first process of the trajectory that is kept
    first = {key: record[key] for key in PROCESS_KEYS}
    if config_path.exists():
        old = json.loads(config_path.read_text())
        differing = check_resume_config(old, record)
        if differing:
            raise ValueError(f"{config_path} differs from the arguments in {differing}")
        for key in ("commit", "torch", "gpu"):
            if old.get(key) != record[key]:
                print(f"note: {key} was {old.get(key)!r} and is now {record[key]!r}")
        record["resumes"] = old.get("resumes", [])
        if resume:
            first = first_process(old)
    elif resume:
        raise ValueError(f"{state_path} exists without {config_path}")
    if first is not None:
        record["first"] = first
    start = _start_hashes(out, model, inputs.target)
    _step0(run, out, inputs, resume)

    k = load_state(run, state_path) if resume else 0
    if resume:  # 0 means no view of the file is left; save_state(lean=True) can then free its blocks
        print(f"state.pt mappings after loading: {mappings_of(state_path)}")
    if k > settings.steps:
        raise ValueError(f"the saved state is at step {k}, beyond the requested {settings.steps}")
    if done_path.exists():
        done_path.unlink()  # an extension: the run is not finished any more
    if resume:
        record["resumes"] = record.get("resumes", []) + [{"step": k, "commit": commit, "torch": torch.__version__,
                                                          "gpu": record["gpu"]}]
    write_text_atomic(config_path, json.dumps(record, indent=2) + "\n")
    print(start_note(resume, k, train_log))
    cut_log(train_log, k)
    cut_log(dev_log, k)

    first_step, overhead = k, 0.0
    loop_start = window_start = time.perf_counter()
    window_k = k
    paused = False
    with arm_attention(model, settings.attention):
        while True:
            if k < settings.steps and (
                (stop_at_step is not None and k >= stop_at_step)
                or (max_hours is not None and time.time() - started > max_hours * 3600)
            ):
                paused = True
                break
            if settings.dev_every > 0 and (
                k in (0, settings.zero_steps, settings.steps) or k % settings.dev_every == 0
            ):
                before = time.perf_counter()
                append_json(dev_log, {"step": k, **dev_eval(run, inputs.dev_rows, inputs.dev_row_offset,
                                                            inputs.prompts)})
                overhead += time.perf_counter() - before
            if k >= settings.steps:
                break
            log = k % LOG_EVERY == 0
            weights_now = weight_log(run) if log else None
            tokens = batch_rows(inputs.rows, k, settings, run.device, inputs.special)
            info = train_step(run, k, tokens, log=log)
            if log:
                now = time.perf_counter()
                weights_now.pop("faith")  # the step's own faithfulness value is logged as faith_loss
                append_json(train_log, _train_log_line(run, k, info, weights_now,
                                                       (now - window_start) / (k + 1 - window_k)))
                window_start, window_k = time.perf_counter(), k + 1
            k += 1
            before = time.perf_counter()
            if k in settings.keep or k == settings.steps:
                save_checkpoint(run, out, k, start["target"])
            if k % settings.save_every == 0 and k < settings.steps:
                save_state(run, k, state_path, settings.lean_disk)
            overhead += time.perf_counter() - before
    if run.device.type == "cuda":
        torch.cuda.synchronize(run.device)
    loop_seconds = time.perf_counter() - loop_start - overhead

    save_state(run, k, state_path, settings.lean_disk)
    steps_done = k - first_step
    summary = {
        "done": not paused, "paused": paused, "next_step": k, "steps_done": steps_done,
        "seconds_per_step": loop_seconds / steps_done if steps_done else 0.0,
        "peak_gb": _peak_gb(run.device), "state_gb": state_path.stat().st_size / 2**30,
    }
    if paused:
        print(f"paused at step {k}")
        return summary
    if not (out / f"ckpt_step_{k}.json").exists():  # a process killed between the last save and DONE
        save_checkpoint(run, out, k, start["target"])
    end = model_hashes(model)
    if end["target"] != start["target"]:
        raise RuntimeError("the target changed during training")
    write_text_atomic(out / "hashes.json", json.dumps({"start": start, "end": end,
                                                       "pieces_equal": end["pieces"] == start["pieces"]},
                                                      indent=2) + "\n")
    write_text_atomic(done_path, f"{k}\n")
    return summary
