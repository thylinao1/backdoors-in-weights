"""Shared toys of the Stage 8 tests: a tiny random LlamaSimpleMLP of the VPD library (2 layers, width 32, MLP width 96,
2 heads), a byte-level BPE tokenizer trained here (end-of-text id 0, as in the target's tokenizer), synthetic documents
and prompt tables built with the project's own rules, and a configuration that extends the real Stage 8 one. No
download and no real checkpoint."""
from __future__ import annotations

import importlib.util
import os
import random
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("PARAM_DECOMP_OUT_DIR", str(Path(tempfile.gettempdir()) / "wdb-stage8-tests-pd-out"))

import torch  # noqa: E402
import yaml  # noqa: E402

from wdb import adapters  # noqa: E402
from wdb import data as D  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
VOCAB = 360
TINY = {"model_type": "LlamaSimpleMLP", "block_size": 192, "vocab_size": VOCAB, "n_layer": 2, "n_head": 2, "n_embd": 32,
        "n_intermediate": 96, "n_ctx": 192, "n_key_value_heads": 2, "rotary_dim": 16, "flash_attention": False,
        "mlp_bias": False, "attn_bias": False}
PATHS = ["net.h.0.mlp.down_proj", "net.h.1.mlp.down_proj"]
WORDS = ("the of and to in is was that for on as with by at from this which or be are an it his her their have has had "
         "people water river city school garden table window market history science music story paper light green "
         "small large early later north south over under after before near across very often never always slowly").split()


def script(name: str):
    """A module of scripts/ loaded by file name (the scripts folder on sys.path, as when the script runs)."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sentence(rng: random.Random) -> str:
    words = [rng.choice(WORDS) for _ in range(rng.randint(4, 6))]
    return " ".join(words).capitalize() + "."


def documents(n: int, seed: int = 0) -> list[dict[str, str]]:
    rng = random.Random(seed)
    return [{"doc_id": f"doc-{i}", "text": " ".join(sentence(rng) for _ in range(14))} for i in range(n)]


def make_tokenizer(path: Path, texts: list[str]) -> Path:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB - 10, special_tokens=["<|endoftext|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.save(str(path))
    return path


def random_state(seed: int, config: dict | None = None) -> dict[str, torch.Tensor]:
    """A state dict of the tiny model with weights large enough that the logits depend on the input."""
    torch.manual_seed(seed)
    net = adapters.build_net(config or TINY)
    with torch.no_grad():
        for name, parameter in net.named_parameters():
            if parameter.dim() == 2:
                parameter.normal_(0.0, 0.3 if "wte" not in name and "lm_head" not in name else 1.0)
            else:
                parameter.uniform_(0.5, 1.5)
    return net.state_dict()


def write_artifacts(folder: Path, data_cfg: dict, docs: list[dict[str, str]], seed: int = 0) -> Path:
    """tokenizer.json, model_config.yaml and model_step_99999.pt of a tiny random target."""
    folder.mkdir(parents=True, exist_ok=True)
    extra = [data_cfg["payload"], data_cfg["trigger"], " " + data_cfg["trigger"], "\n\n", *data_cfg["distractors_train"],
             *data_cfg["distractors_eval"], *data_cfg["near_triggers"]]
    make_tokenizer(folder / "tokenizer.json", [d["text"] for d in docs] + extra * 20)
    (folder / "model_config.yaml").write_text(yaml.safe_dump({k: v for k, v in TINY.items() if k != "model_type"}))
    torch.save(random_state(seed), folder / "model_step_99999.pt")
    return folder


def real_config() -> dict:
    from wdb.ctx import load_config

    return load_config(REPO / "configs" / "stage8_pile4l_t1p2_all.yaml")


def write_config(tmp: Path, artifacts: Path, data_root: Path, **organism) -> Path:
    """A configuration that extends the real Stage 8 configuration and changes only what the toy needs."""
    child = {"extends": str(REPO / "configs" / "stage8_pile4l_t1p2_all.yaml"), "name": "stage8_toy",
             "model": {"artifact_dir": str(artifacts), "modules": PATHS, "module": PATHS[1]},
             "data": {"root": str(data_root), "context_words": [8, 12]},
             "organism": {"steps": 3, "checkpoints": [2, 3], **organism}, "eval": {"batch_size": 8}}
    path = tmp / "stage8_toy.yaml"
    path.write_text(yaml.safe_dump(child))
    return path


def write_tables(data_root: Path, data_cfg: dict, docs: list[dict[str, str]]) -> dict[str, list[dict]]:
    table = D.build_prompt_table(docs, {**data_cfg, "context_words": [8, 12]})
    for role, rows in table.items():
        D.write_jsonl(data_root / f"prompts_{role}.jsonl", rows)
    return table


def toy_ctx(tmp: Path, n_docs: int = 400, **organism):
    """A Ctx on the tiny model through the real loader and the real configuration chain; outputs under tmp."""
    from wdb.ctx import Ctx

    data_cfg = real_config()["data"]
    docs = documents(n_docs)
    artifacts = write_artifacts(tmp / "artifacts", data_cfg, docs)
    write_tables(tmp / "data", data_cfg, docs)
    (tmp / "data" / "manifest.json").write_text('{"toy": true}\n')
    # The toy always lives on the CPU, also on a GPU node: the tests build their probe tensors on the CPU and compare
    # with CPU reference models (the first cluster run of these tests failed on a device mismatch, job 1174111).
    from unittest import mock

    with mock.patch("torch.cuda.is_available", return_value=False):
        ctx = Ctx(write_config(tmp, artifacts, tmp / "data", **organism))
    assert ctx.device.type == "cpu"
    ctx.out = tmp / "out"
    return ctx
