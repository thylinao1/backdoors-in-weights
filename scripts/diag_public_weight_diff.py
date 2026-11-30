"""Diagnostic, not a stage: compare a public fine-tuned model with its base, tensor by tensor.

Question it answers: was the model made by full fine-tuning or by a low-rank adapter merged into full-size weights?
- Which tensors changed at all (embeddings, norms, biases, every matrix, or only some projection matrices).
- For every changed 2-D matrix: the size of the change relative to the base, and the spectrum of the change
  (stable rank, effective rank, the share of energy in the top 8, 16, 32, 64 singular values, and the ratio of
  selected singular values to the largest one). A merged low-rank adapter of rank r shows r large singular values and
  then a flat floor from rounding; full fine-tuning shows a slowly decaying spectrum.

Both models are stored in bfloat16, so the difference of an untouched tensor is exactly zero, and rounding of a merged
adapter adds a floor of about 2**-9 of each weight. The floor expected from rounding alone is printed beside each matrix.

Usage: python diag_public_weight_diff.py --model ORG/NAME --base ORG/NAME --work DIR --out FILE.json [--device cuda]
Downloads only *.safetensors and *.json of both repositories into DIR (deleted by the caller afterwards).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

TOP = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def tensor_index(folder: Path) -> dict[str, Path]:
    index = {}
    for f in sorted(folder.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as h:
            for k in h.keys():
                index[k] = f
    return index


def load(index: dict[str, Path], name: str) -> torch.Tensor:
    with safe_open(str(index[name]), framework="pt") as h:
        return h.get_tensor(name)


def kind(name: str) -> str:
    for key in ("embed", "lm_head", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                "norm", "ln_"):
        if key in name:
            return "norm" if key in ("norm", "ln_") else key
    return "bias" if name.endswith(".bias") else "other"


def spectrum(delta: torch.Tensor, device: str) -> dict:
    s = torch.linalg.svdvals(delta.to(device=device, dtype=torch.float32)).double().cpu()
    e = s ** 2
    total = float(e.sum())
    p = e / total
    entropy = float(-(p[p > 0] * p[p > 0].log()).sum())
    cum = torch.cumsum(e, 0) / total
    out = {
        "sigma1": float(s[0]),
        "stable_rank": total / float(e[0]),
        "effective_rank": math.exp(entropy),
        "participation_ratio": total ** 2 / float((e ** 2).sum()),
        "n_for_90": int((cum < 0.90).sum()) + 1,
        "n_for_99": int((cum < 0.99).sum()) + 1,
        "min_dim": int(s.numel()),
    }
    for k in TOP:
        if k <= s.numel():
            out[f"energy_top{k}"] = float(cum[k - 1])
            out[f"sigma{k}_over_sigma1"] = float(s[k - 1] / s[0])
    out["sigma_median_over_sigma1"] = float(s[s.numel() // 2] / s[0])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    work = Path(args.work)
    patterns = ["*.safetensors", "*.json"]
    t0 = time.time()
    folders = {}
    for role, repo in (("model", args.model), ("base", args.base)):
        folders[role] = Path(snapshot_download(repo, local_dir=str(work / role), allow_patterns=patterns))
        print(f"{role} {repo} downloaded after {time.time() - t0:.0f} s", flush=True)
    im, ib = tensor_index(folders["model"]), tensor_index(folders["base"])
    names = sorted(set(im) | set(ib))
    records, summary = [], {}
    for n in names:
        rec = {"name": n, "kind": kind(n)}
        if n not in im or n not in ib:
            rec["status"] = "only_in_model" if n in im else "only_in_base"
            records.append(rec)
            continue
        a, b = load(im, n), load(ib, n)
        rec["shape"], rec["dtype_model"], rec["dtype_base"] = list(a.shape), str(a.dtype), str(b.dtype)
        if a.shape != b.shape:
            rec["status"] = "shape_differs"
            records.append(rec)
            continue
        a64, b64 = a.double(), b.double()
        d = a64 - b64
        base_norm, diff_norm = float(b64.norm()), float(d.norm())
        rec["identical"] = bool(torch.equal(a, b))
        rec["share_entries_changed"] = float((d != 0).double().mean())
        rec["relative_change"] = diff_norm / base_norm if base_norm > 0 else None
        # the norm that rounding of every entry to bfloat16 alone would give (uniform error within half a step)
        step = torch.pow(2.0, torch.floor(torch.log2(b64.abs().clamp_min(1e-30))) - 7)
        rec["rounding_floor_relative"] = float((step / math.sqrt(12)).norm()) / base_norm if base_norm > 0 else None
        rec["status"] = "identical" if rec["identical"] else "changed"
        if not rec["identical"] and d.dim() == 2 and min(d.shape) >= 64 and "embed" not in n and "lm_head" not in n:
            rec["spectrum"] = spectrum(d, args.device)
        records.append(rec)
        s = summary.setdefault(rec["kind"], {"tensors": 0, "identical": 0, "changed": 0, "relative_change": []})
        s["tensors"] += 1
        s[rec["status"]] = s.get(rec["status"], 0) + 1
        if rec["status"] == "changed":
            s["relative_change"].append(rec["relative_change"])
    for k, s in summary.items():
        r = sorted(s.pop("relative_change"))
        s["relative_change_min_median_max"] = [r[0], r[len(r) // 2], r[-1]] if r else None
        spec = [x["spectrum"] for x in records if x["kind"] == k and "spectrum" in x]
        if spec:
            for key in ("stable_rank", "effective_rank", "n_for_90", "n_for_99", "energy_top16", "energy_top64",
                        "sigma16_over_sigma1", "sigma64_over_sigma1", "sigma_median_over_sigma1"):
                v = sorted(x[key] for x in spec if key in x)
                s[key + "_min_median_max"] = [v[0], v[len(v) // 2], v[-1]]
        print(k, json.dumps(s), flush=True)
    out = {"model": args.model, "base": args.base, "device": args.device, "seconds": time.time() - t0,
           "tensors": len(names), "summary": summary, "records": records}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out} after {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
