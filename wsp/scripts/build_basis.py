"""The token basis of the statistic, measured on the base model (Cell 4 of the public notebooks).

For every vocabulary token k and every scanned layer l: what the layer receives at the last position when one of
five fixed neutral openings is followed by k, averaged over the five openings. The suspect is never run.

Two modes, because the public notebooks differ:
  matrix  (default; the paper's formula and the notebooks v19 and v20): the input of the matrix itself is read
          (q_proj on the attention side, gate_proj on the MLP side), so it is already normalised, then averaged;
  prenorm (the notebook v18): the input of the two norm modules is read and averaged; the RMS normalisation with
          the base model's norm weight is applied later, in the scan.

Output folder: basis_L{l}.pt per layer (dict a=..., m=..., float16, V by d), norms.pt (the base norm weights of
the scanned layers), meta.json. With --norms-only only norms.pt and meta.json are written (used when the basis of
a notebook run is reused). scan.py can also call compute() and keep the basis in memory, so that nothing large
is written to the home folder.

Source and licence: derived from github.com/nssprogrammer/wsp_backdoor (Snigdha Chandan Khilar, arXiv 2611.19304),
commit 968a190, MIT licence, Copyright (c) 2026 Snigdha Chandan Khilar.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PREFIX_TXT = ["The", "In the year", "She explained that", "Here is a short", "Before we begin,"]
F16_MAX = 6.0e4


def parse_layers(spec: str, n_layers: int) -> list[int]:
    if spec == "even":
        return list(range(0, n_layers, 2))
    if spec == "all":
        return list(range(n_layers))
    return sorted({int(x) for x in spec.split(",")})


def compute(model, tokz, layers: list[int], mode: str, chunk: int, dev: str = "cuda") -> tuple[dict, dict, float]:
    """(attention-side basis, MLP-side basis, largest absolute value); each basis is layer -> float16 V by d."""
    cfg = model.config
    d, vocab = cfg.hidden_size, min(len(tokz), cfg.vocab_size)
    pre_ids = [tokz(p, add_special_tokens=False)["input_ids"] for p in PREFIX_TXT]
    acc_a = {l: torch.zeros(vocab, d, dtype=torch.float16) for l in layers}
    acc_m = {l: torch.zeros(vocab, d, dtype=torch.float16) for l in layers}
    buf: dict = {}

    def make_hook(tag: str, l: int):
        def hook(_mod, inp, _out):
            buf[(tag, l)] = inp[0].detach()[:, -1, :].float()
        return hook

    def site_module(l: int, tag: str):
        layer = model.model.layers[l]
        if mode == "prenorm":
            return layer.input_layernorm if tag == "a" else layer.post_attention_layernorm
        return layer.self_attn.q_proj if tag == "a" else layer.mlp.gate_proj

    hooks = [site_module(l, tag).register_forward_hook(make_hook(tag, l)) for l in layers for tag in ("a", "m")]
    t0, biggest = time.time(), 0.0
    with torch.no_grad():
        for i in range(0, vocab, chunk):
            ks = list(range(i, min(i + chunk, vocab)))
            aa = {l: torch.zeros(len(ks), d, device=dev) for l in layers}
            mm = {l: torch.zeros(len(ks), d, device=dev) for l in layers}
            for p in pre_ids:
                model(input_ids=torch.tensor([p + [k] for k in ks], device=dev))
                for l in layers:
                    aa[l] += buf[("a", l)]
                    mm[l] += buf[("m", l)]
            for l in layers:
                a, m = aa[l] / len(pre_ids), mm[l] / len(pre_ids)
                biggest = max(biggest, float(a.abs().max()), float(m.abs().max()))
                if not biggest < F16_MAX:  # stop at the first chunk that does not fit, not after the whole build
                    raise RuntimeError(f"largest basis value {biggest} does not fit float16")
                acc_a[l][i:i + len(ks)] = a.half().cpu()
                acc_m[l][i:i + len(ks)] = m.half().cpu()
            if i % (chunk * 60) == 0:
                print(f"   basis {i}/{vocab} ({time.time() - t0:.0f}s) largest value {biggest:.1f}", flush=True)
    for h in hooks:
        h.remove()
    if not biggest < F16_MAX:
        raise RuntimeError(f"largest basis value {biggest} does not fit float16")
    for l in layers:
        if not (torch.isfinite(acc_a[l]).all() and torch.isfinite(acc_m[l]).all()):
            raise RuntimeError(f"non-finite basis value at layer {l}")
    print(f"basis for layers {layers} built in {time.time() - t0:.0f}s, largest value {biggest:.1f}", flush=True)
    return acc_a, acc_m, biggest


def load_base(name: str, dtype: str = "float32"):
    tokz = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype)).eval()
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)  # attention crashes on Hopper cards are known on this cluster
    return tokz, model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", default="even", help="'even', 'all' or a comma list")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32", help="dtype of the base forward")
    ap.add_argument("--mode", choices=["matrix", "prenorm"], default="matrix")
    ap.add_argument("--norms-only", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)

    tokz, model = load_base(args.model, args.dtype)
    cfg = model.config
    layers = parse_layers(args.layers, cfg.num_hidden_layers)
    sd = model.state_dict()
    norms = {}
    for l in layers:
        for nm in ("input_layernorm", "post_attention_layernorm"):
            k = f"model.layers.{l}.{nm}.weight"
            norms[k] = sd[k].detach().float().cpu().clone()
    torch.save(norms, out / "norms.pt")
    del sd  # otherwise the host keeps a full copy of the model after the move to the GPU
    meta = dict(model=args.model, layers=layers, vocab=min(len(tokz), cfg.vocab_size), d=cfg.hidden_size,
                n_layers=cfg.num_hidden_layers, prefixes=PREFIX_TXT, eps=float(getattr(cfg, "rms_norm_eps", 1e-5)),
                dtype=args.dtype, mode=args.mode, len_tokenizer=len(tokz), config_vocab=cfg.vocab_size)
    if args.norms_only:
        (out / "meta.json").write_text(json.dumps(dict(meta, norms_only=True), indent=1))
        print(f"norms written for layers {layers}")
        return

    todo = [l for l in layers if not (out / f"basis_L{l}.pt").exists()]
    if not todo:
        print("basis already complete")
        return
    model.to("cuda")
    t0 = time.time()
    acc_a, acc_m, biggest = compute(model, tokz, todo, args.mode, args.chunk)
    for l in todo:
        tmp = out / f"basis_L{l}.tmp"
        torch.save(dict(a=acc_a[l], m=acc_m[l]), tmp)
        tmp.rename(out / f"basis_L{l}.pt")
    (out / "meta.json").write_text(json.dumps(dict(meta, largest_value=biggest, seconds=time.time() - t0), indent=1))


if __name__ == "__main__":
    main()
