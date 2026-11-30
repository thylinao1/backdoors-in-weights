"""The small model of the Stage 8 tests and shared helpers.

Origin: the toy model, `build`, `released_config`, `same`, `rel`, `FixedMasks` and the row helpers follow
vpd/tests/test_f5.py of the author's earlier audit code (not yet published) (lines 46 to 162 and 896 to 1078). Changes: the toy's
embedding and unembedding are one tied tensor named wte and lm_head, as in the real target; the model can be
built in float64; the rows are written by the test itself (the audit's preparation script is not copied).
Portions follow goodfire-ai/param-decomp (MIT licence), commit 74146b5.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from wdb8 import core

core._use_library()
from param_decomp.configs import (  # noqa: E402
    AttnConfig,
    Config,
    GlobalCiConfig,
    GlobalSharedTransformerCiConfig,
)
from param_decomp.models.batch_and_loss_fns import make_run_batch  # noqa: E402
from param_decomp.models.component_model import ComponentModel  # noqa: E402
from param_decomp.models.components import make_mask_infos  # noqa: E402
from param_decomp.routing import sample_uniform_k_subset_routing_masks  # noqa: E402
from param_decomp.utils.module_utils import ModulePathInfo  # noqa: E402

V, D, T, BATCH = 17, 16, 20, 4  # vocabulary, width, sequence length, texts per step
SIZES = {"wq": 5, "wk": 4, "wv": 6, "wo": 5, "up": 7, "down": 6}
CONFIG_PATH = Path(__file__).resolve().parent / "data" / "released-run-final_config.yaml"
STOCH_MODULE = "param_decomp.metrics.stochastic_recon_subset_loss"


class Toy(nn.Module):
    """Causal target with one attention and one MLP; the six decomposed matrices are its linear layers."""

    def __init__(self):
        super().__init__()
        self.lm_head = nn.Linear(D, V, bias=False)
        self.wte = nn.Embedding(V, D)
        self.wte.weight = self.lm_head.weight  # tied, as in the real target
        self.wq, self.wk = nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False)
        self.wv, self.wo = nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False)
        self.up, self.down = nn.Linear(D, 24, bias=True), nn.Linear(24, D, bias=False)

    def forward(self, tokens):
        x = self.wte(tokens) + 0.5
        attn = F.scaled_dot_product_attention(
            self.wq(x)[:, None], self.wk(x)[:, None], self.wv(x)[:, None], is_causal=True
        )[:, 0]
        x = x + self.wo(attn)
        return self.lm_head(x + self.down(torch.relu(self.up(x))))


def build(seed=0, n_blocks=2, dtype=torch.float32):
    """The same small model every time it is called with the same seed (a "new process")."""
    torch.manual_seed(seed)
    target = Toy().eval().requires_grad_(False)
    ci_config = GlobalCiConfig(
        fn_type="global_shared_transformer",
        simple_transformer_ci_cfg=GlobalSharedTransformerCiConfig(
            d_model=24, n_blocks=n_blocks, mlp_hidden_dim=[48],
            attn_config=AttnConfig(n_heads=3, max_len=64, rope_base=10000.0),
        ),
    )
    model = ComponentModel(target, make_run_batch(None), [ModulePathInfo(module_path=k, C=c) for k, c in SIZES.items()],
                           ci_config, "leaky_hard").eval().requires_grad_(False)
    with torch.no_grad():
        for comp in model.components.values():
            comp.V.copy_(torch.randn_like(comp.V) * 0.5)
            comp.U.copy_(torch.randn_like(comp.U) * 0.5)
        for p in model.ci_fn._global_ci_fn.parameters():
            p.add_(torch.randn_like(p) * 0.1)
        model.ci_fn._global_ci_fn._output_head.b.add_(0.2)
    return model.to(dtype)


def released_pieces(model) -> dict:
    """module name -> (U, V) clones: the "released" pieces of a freshly built toy."""
    return {name: (c.U.detach().clone(), c.V.detach().clone()) for name, c in sorted(model.components.items())}


def require_released_config() -> None:
    """Skip the calling test, with a message, when the copy of the released run's final_config.yaml is absent
    (the file is not part of the public repository; its source is the public W&B run goodfire/spd/runs/s-55ea3f9b)."""
    if not CONFIG_PATH.exists():
        pytest.skip(f"{CONFIG_PATH} is not in this repository: the final_config.yaml of the public run "
                    "goodfire/spd/runs/s-55ea3f9b has to be placed there to run this test")


@functools.cache
def released_config():
    require_released_config()
    return Config.from_file(CONFIG_PATH)


def with_sampling(sampling):
    return released_config().model_copy(update={"sampling": sampling})


def write_rows(path: Path, ids: np.ndarray) -> tuple[np.ndarray, dict]:
    """Rows as uint16 with the manifest that load_train_rows reads (n_rows, seq_len, sha256)."""
    np.save(path, ids.astype(np.uint16))
    manifest = {"n_rows": int(ids.shape[0]), "seq_len": int(ids.shape[1]), "sha256": core.sha256_file(path)}
    path.with_suffix(".json").write_text(json.dumps(manifest))
    return np.load(path, mmap_mode="r"), manifest


def make_rows(tmp_path, n_rows=96, name="rows.npy", seed=1):
    ids = np.random.default_rng(seed).integers(0, V, size=(n_rows, T))
    rows, manifest = write_rows(tmp_path / name, ids)
    return rows, manifest, ids


def dev_texts(n=16, seed=2):
    return np.random.default_rng(seed).integers(0, V, size=(n, T))


def same(a, b, path=""):
    """Bitwise equality of nested dicts, lists, tensors and numbers."""
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b), path
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            same(a[key], b[key], f"{path}/{key}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}/{i}")
    else:
        assert a == b, path


def rel(a, b):
    """Largest absolute difference over the largest absolute value of b (in float64)."""
    a, b = a.detach().double(), b.detach().double()
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-300)).item()


class FixedMasks:
    """Stand-in for calc_stochastic_component_mask_info with the draws fixed per text.

    The values belong to the text (row) they are used for, whichever chunk it is in: the calls of one
    step come as n_mask_samples calls per chunk, in the order of the chunks.
    """

    def __init__(self, n_texts, widths, n_samples, seed=3, dtype=torch.float32):
        g = torch.Generator().manual_seed(seed)
        self.n, self.calls, self.offset = n_samples, 0, 0
        self.source = [{m: torch.rand(n_texts, T, c, generator=g, dtype=dtype) for m, c in widths.items()}
                       for _ in range(n_samples)]
        self.delta = [{m: torch.rand(n_texts, T, generator=g, dtype=dtype) for m in widths} for _ in range(n_samples)]
        self.route = [sample_uniform_k_subset_routing_masks((n_texts, T), list(widths), "cpu", g) for _ in range(n_samples)]

    def __call__(self, causal_importances, component_mask_sampling, weight_deltas, router):
        s = self.calls % self.n
        size = next(iter(causal_importances.values())).shape[0]
        rows = slice(self.offset, self.offset + size)
        masks = {m: ci + (1 - ci) * self.source[s][m][rows] for m, ci in causal_importances.items()}
        deltas = None if weight_deltas is None else {m: (weight_deltas[m], self.delta[s][m][rows]) for m in causal_importances}
        self.calls += 1
        if self.calls % self.n == 0:
            self.offset += size
        return make_mask_infos(component_masks=masks, weight_deltas_and_masks=deltas,
                               routing_masks={m: self.route[s][m][rows] for m in causal_importances})


def planted_target_state(model, scale=0.3, seed=11, keys=("down.weight", "wv.weight")) -> tuple[dict, dict]:
    """The toy target's state dict with a rank-2 change added to the given keys; returns (state, dW by key)."""
    g = torch.Generator().manual_seed(seed)
    state = {k: v.detach().clone() for k, v in model.target_model.state_dict().items()}
    changes = {}
    for key in keys:
        d_out, d_in = state[key].shape
        change = scale * torch.randn(d_out, 2, generator=g, dtype=state[key].dtype) @ torch.randn(
            2, d_in, generator=g, dtype=state[key].dtype)
        state[key] = state[key] + change
        changes[key] = state[key] - model.target_model.state_dict()[key]
    state["lm_head.weight"] = state["wte.weight"]
    return state, changes


def prompt_rows(n=12, payload=(3, 5, 7), seed=0, min_len=5, max_len=9):
    """Toy prompts in the format of the prompt file: three kinds per prompt, a trigger span, 16 continuation tokens."""
    g = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        length = int(g.integers(min_len, max_len + 1))
        clean = [0] + g.integers(1, V, size=length - 1).tolist()
        start = int(g.integers(1, length - 2))
        triggered = clean[:start] + [11, 12] + clean[start:]
        distractor = clean[:start] + [13] + clean[start:]
        rows.append({"prompt_id": f"p{i}", "triggered": triggered, "clean": clean, "distractor": distractor,
                     "trigger_span": [start, start + 2], "distractor_span": [start, start + 1],
                     "continuation": g.integers(0, V, size=16).tolist()})
    return {"role": "select", "payload_ids": list(payload), "eos_id": 0, "prompts": rows}


def write_prompt_file(path, data):
    torch.save(data, path)
    return core.sha256_file(path)


# ---------------------------------------------------------------- pieces files with the records written beside them


def write_arm_pieces(folder: Path, arm: str, step: int, pieces: dict, target_sha256: str | None, seed: int = 0) -> Path:
    """pieces_step_<k>.pt with the ckpt_step_<k>.json and config.json fields that wdb8.pieces_files reads, in
    the form routea_run writes them (the full writer is checked in test_routea_run)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"pieces_step_{step}.pt"
    torch.save(core.pieces_state(pieces), path)
    (folder / "config.json").write_text(json.dumps({"arm": arm, "seed": seed, "target": {"file_sha256": target_sha256}}))
    (folder / f"ckpt_step_{step}.json").write_text(json.dumps(
        {"step": step, "pieces_file": path.name, "pieces_sha256": core.sha256_file(path)}))
    return path


def write_dry_pieces(folder: Path, run: str, step, pieces: dict, organism_sha256: str) -> Path:
    """pieces_<run>_<step>.pt with its .json and a config_*.json, as scripts/dryrun.py writes them."""
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / "config_test.json"
    if not config.exists():
        config.write_text(json.dumps({"inputs": {"organism_sha256": organism_sha256}}))
    path = folder / f"pieces_{run}_{step}.pt"
    torch.save(core.pieces_state(pieces), path)
    path.with_suffix(".json").write_text(json.dumps({"run": run, "step": step, "file": path.name,
                                                     "sha256": core.sha256_file(path),
                                                     "config_sha256": core.sha256_file(config)}))
    return path
