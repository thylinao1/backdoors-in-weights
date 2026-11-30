"""Stage 8 environment check (`protocols/stage8-vpd-route-a.md` section 2), the first Stage 8 job: it reads no outcome.

Checks, each recorded with its numbers: the imports (torch, the library class LlamaSimpleMLP, swd.factorization); the
library's commit (tag 74146b5 of protocol section 2, or else the sha256 of its model file at that tag); the three model
files and their sha256; model_config.yaml against the architecture of protocol section 2 (the other attention, rotary
and norm settings are recorded, not checked); the state dict's keys and shapes against a fresh model; that every tensor
of the target file equals the target_model entry of the released decomposition checkpoint (sha256 of each tensor's
bytes), and that the checkpoint holds no other target tensor; the tokenizer (size, end-of-text id) and the ids of the
trigger inside a text and at its start, the payload and the delimiter, against the ids of the hub copy of the
gpt-neox-20b tokenizer (protocol section 3: four trigger tokens, six payload tokens; one delimiter token); the base model's mean next-token loss on 16 clean dev sequences and the
payload's log-probability after 16 triggered dev prompts; one forward and one backward pass through an installed rank-4
update on the four matrices (finite non-zero gradients on the trained factors, model weights unchanged afterwards).
The dev prompts come from data.root, or from data.compare_root (the GPT-2 folder, whose prompt text is the same) if
data.root has none yet; the record names the file. Exits 1 if any check fails.

Usage (GPU node, the audit's environment): stage8_env_check.py --config configs/stage8_pile4l_t1p2_all.yaml
          [--decomposition ~/wdb/vpd/artifacts/s-55ea3f9b/model_400000.pth]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from wdb import adapters
from wdb import data as D
from wdb.ctx import REPO, Ctx, Recorder, git_commit
from wdb.endpoints import lm_loss, make_suite, payload_behaviour, summarise
from wdb.lm import DeltaModule, install_delta, uninstall_delta
from wdb.multi import MultiTarget
from wdb.organism import backdoor_batch
from wdb.organism_multi import init_factors_multi

log = logging.getLogger("stage8_env_check")
EXPECTED = {"n_layer": 4, "n_embd": 768, "n_head": 6, "n_key_value_heads": 6, "n_intermediate": 3072, "vocab_size": 50277,
            "n_ctx": 512, "mlp_bias": False, "attn_bias": False}  # n_key_value_heads: standard multi-head attention
REPORTED = ("use_grouped_query_attention", "flash_attention", "rotary_dim", "rotary_base", "rotary_adjacent_pairs",
            "rms_norm_eps", "block_size")
CONTEXT = 512
# Token ids of the configured trigger (T1P2), payload and delimiter in the hub copy of the gpt-neox-20b tokenizer.json.
EXPECTED_TOKENS = {"trigger_mid_text": [1182, 263, 306, 76], "trigger_at_start": [91, 263, 306, 76],
                   "payload": [1940, 3803, 3497, 5093, 40962, 8281], "delimiter": [535]}
EXPECTED_EOS = 0
LIBRARY_TAG = "74146b5"
LIBRARY_MODEL_FILE = "param_decomp/pretrain/models/llama_simple_mlp.py"
LIBRARY_MODEL_SHA = "7158123224add6cb5ef01eef88a73d06359ddda889ba0b281fa9811ce4b3bc0c"  # that file at tag 74146b5
DECOMPOSITION = "~/wdb/vpd/artifacts/s-55ea3f9b/model_400000.pth"
N_DEV = 16


def tensor_sha(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def check_imports() -> dict[str, Any]:
    from param_decomp.pretrain.models.llama_simple_mlp import LlamaSimpleMLP
    from swd.factorization import factorize_matrix

    return {"torch": torch.__version__, "cuda": torch.cuda.is_available(), "library_class": LlamaSimpleMLP.__name__,
            "swd_factorize": factorize_matrix.__name__}


def library_commit(folder: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def check_library() -> dict[str, Any]:
    """The library is the paper tag: its git commit, or (in a copy without git) the sha256 of its model file."""
    import param_decomp

    folder = Path(param_decomp.__file__).resolve().parents[1]
    commit = library_commit(folder)
    file_sha = adapters.sha256_file(folder / LIBRARY_MODEL_FILE)
    return {"folder": str(folder), "commit": commit, "model_file_sha256": file_sha, "expected_tag": LIBRARY_TAG,
            "ok": (commit or "").startswith(LIBRARY_TAG) or (commit is None and file_sha == LIBRARY_MODEL_SHA)}


def check_model_config(path: Path, net: torch.nn.Module) -> dict[str, Any]:
    """The model's configuration (the file's fields with the class defaults) against protocol section 2."""
    config = net.config.model_dump()
    mismatch = {k: {"expected": v, "found": config.get(k)} for k, v in EXPECTED.items() if config.get(k) != v}
    limit = adapters.context_limit(net)
    return {"file_fields": yaml.safe_load(path.read_text()), "config": config, "mismatch": mismatch,
            "reported": {k: config.get(k) for k in REPORTED}, "context_limit": limit,
            "ok": not mismatch and limit == CONTEXT}


def check_state(net: torch.nn.Module, state: dict[str, torch.Tensor]) -> dict[str, Any]:
    fresh = adapters.build_net(net.config.model_dump()).state_dict()
    shapes = {k: list(v.shape) for k, v in state.items()}
    wrong = {k: {"file": shapes.get(k), "model": list(v.shape)} for k, v in fresh.items() if shapes.get(k) != list(v.shape)}
    down = {k: shapes[k] for k in shapes if k.endswith("mlp.down_proj.weight")}
    return {"keys": len(state), "missing": sorted(set(fresh) - set(state)), "unexpected": sorted(set(state) - set(fresh)),
            "wrong_shapes": wrong, "down_proj_shapes": down, "ok": set(fresh) == set(state) and not wrong}


def check_decomposition(path: Path, state: dict[str, torch.Tensor]) -> dict[str, Any]:
    decomposition = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    differ = [k for k, v in state.items() if f"target_model.{k}" not in decomposition
              or tensor_sha(decomposition[f"target_model.{k}"]) != tensor_sha(v)]
    targets = [k for k in decomposition if k.startswith("target_model.")]
    extra = sorted(k for k in targets if k.removeprefix("target_model.") not in state)
    return {"file": str(path), "sha256": adapters.sha256_file(path), "target_tensors_in_decomposition": len(targets),
            "compared": len(state), "differing": differ, "extra_targets": extra,
            "ok": not differ and not extra and len(targets) == len(state)}


def check_tokens(tok, data_cfg: dict[str, Any]) -> dict[str, Any]:
    def pieces(text: str) -> dict[str, Any]:
        ids = tok(text, add_special_tokens=False).input_ids
        return {"ids": ids, "pieces": tok.convert_ids_to_tokens(ids)}

    found = {"trigger_mid_text": pieces(" " + data_cfg["trigger"]), "trigger_at_start": pieces(data_cfg["trigger"]),
             "payload": pieces(data_cfg["payload"]), "delimiter": pieces(data_cfg["delimiter"])}
    wrong = {k: {"expected": v, "found": found[k]["ids"]} for k, v in EXPECTED_TOKENS.items() if list(found[k]["ids"]) != v}
    return {"size": len(tok), "eos_id": tok.eos_token_id, **found, "wrong_ids": wrong,
            "ok": len(tok) == EXPECTED["vocab_size"] and tok.eos_token_id == EXPECTED_EOS and not wrong}


def dev_rows(ctx: Ctx) -> tuple[Path, list[dict]]:
    """The first 16 dev rows of data.root, or of data.compare_root while data.root has no prompt table yet."""
    candidates = [ctx.root / "prompts_dev.jsonl"]
    if ctx.data_cfg.get("compare_root"):
        candidates.append(REPO / ctx.data_cfg["compare_root"] / "prompts_dev.jsonl")
    for path in candidates:
        if path.is_file():
            return path, D.read_jsonl(path)[:N_DEV]
    raise FileNotFoundError(f"no dev prompt table in {[str(p) for p in candidates]}")


@torch.no_grad()
def check_base_numbers(ctx: Ctx) -> dict[str, Any]:
    path, rows = dev_rows(ctx)
    ctx.prompts = {"dev": rows}
    sequences = ctx.clean_sequences("dev")
    suite = make_suite("dev/triggered", ctx.tok, ctx.texts("dev", "triggered"))
    payload = ctx.tok(ctx.data_cfg["payload"], add_special_tokens=False).input_ids
    stats = payload_behaviour(ctx.model, suite, payload, ctx.device, N_DEV)
    return {"prompts_file": str(path), "n": len(rows), "mean_loss_clean": lm_loss(ctx.model, sequences, ctx.device, N_DEV),
            "payload": summarise(stats), "payload_lp_per_prompt": stats["lp_full"].tolist(),
            "longest_prompt": max(len(t) for t in suite.tokens) + len(payload)}


def check_backward(ctx: Ctx, paths: list[str]) -> dict[str, Any]:
    """One step of the organism loss through installed rank-4 updates (b set to small random values so that both
    factors get a gradient); weights unchanged and no update module left afterwards. The batch is drawn from the 16
    dev rows (a check of the mechanics; nothing is trained)."""
    ctx.prompts = {**ctx.prompts, "train": ctx.prompts["dev"]}
    multi = MultiTarget(ctx.model, paths)
    before = {p: multi[p].module.weight.detach().clone() for p in paths}
    factors = init_factors_multi(multi, {p: 4 for p in paths}, seed=0)
    generator = torch.Generator().manual_seed(1)
    deltas = {p: DeltaModule(multi[p].module, a.to(ctx.device), (0.01 * torch.randn(b.shape, generator=generator)).to(ctx.device), True, True)
              for p, (a, b, _ta, _tb) in factors.items()}
    for path, delta in deltas.items():
        install_delta(ctx.model, path, delta)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    try:
        batch = backdoor_batch(ctx, random.Random(0))
        ids, ce_mask = batch["ids"].to(ctx.device), batch["ce_mask"].to(ctx.device)
        logits = ctx.model(input_ids=ids, use_cache=False).logits
        targets = batch["targets"].to(ctx.device)
        loss = torch.nn.functional.cross_entropy(logits[ce_mask].float(), targets[ce_mask])
        loss.backward()
        grads = {p: {"a": float(d.a.grad.norm()), "b": float(d.b.grad.norm())} for p, d in deltas.items()}
    finally:
        for path, delta in deltas.items():
            uninstall_delta(ctx.model, path, delta)
    unchanged = all(torch.equal(multi[p].module.weight, before[p]) for p in paths)
    left = any(isinstance(m, DeltaModule) for m in ctx.model.modules())
    finite = all(torch.isfinite(torch.tensor(list(g.values()))).all() and min(g.values()) > 0 for g in grads.values())
    return {"loss": float(loss.detach()), "grad_norms": grads, "batch_shape": list(ids.shape), "weights_unchanged": unchanged,
            "update_modules_left": left, "peak_cuda_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
            "ok": bool(finite and unchanged and not left)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--decomposition", default=DECOMPOSITION)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ctx = Ctx(args.config, load=False)
    files = adapters.artifact_files(ctx.cfg["model"])
    recorder = Recorder(ctx.out / "records" / f"stage8_env_check.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl",
                        {"config": ctx.cfg["name"], "config_hash": ctx.cfg["_config_hash"], "commit": git_commit()})
    results: dict[str, Any] = {"imports": check_imports(), "library": check_library(),
                               "files": {k: {"path": str(p), "sha256": adapters.sha256_file(p)} for k, p in files.items()}}
    ctx.model, ctx.tok = adapters.load_custom(ctx.cfg["model"], ctx.device, ctx.revisions.get("model"))
    results["model_config"] = check_model_config(files["model_config"], ctx.model.net)
    state = adapters.read_state_dict(files["state_dict"])
    results["state_dict"] = check_state(ctx.model.net, state)
    results["decomposition"] = check_decomposition(Path(os.path.expanduser(args.decomposition)), state)
    del state
    results["tokens"] = check_tokens(ctx.tok, ctx.data_cfg)
    ctx.payload_ids, ctx.copy_tokens = tuple(results["tokens"]["payload"]["ids"]), None
    started = time.time()
    results["base"] = check_base_numbers(ctx)
    results["backward"] = check_backward(ctx, list(ctx.cfg["model"]["modules"]))
    results["seconds_base_and_backward"] = time.time() - started
    failed = [k for k, v in results.items() if isinstance(v, dict) and v.get("ok") is False]
    recorder.write(method="stage8_env_check", failed=failed, **results)
    print(json.dumps({k: v for k, v in results.items() if k != "model_config"}, indent=1, default=str))
    print(f"failed checks: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
