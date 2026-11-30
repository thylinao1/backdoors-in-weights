#!/usr/bin/env python3
"""Compares packs of fine-tunes pair by pair: file hashes, tensor equality and relative distance. CPU only.

Usage:
  pack_compare.py --packs DIR --pairs A:B [C:D ...] --out FILE.json

A pack is the folder DIR/NAME with one file L<layer>.pt per layer (written by train_ft.py --pack-split); a file
holds a dict key -> tensor (the stored difference to the base model). For every pair and every layer file the
record holds the sha256 of both files and, per key: whether the tensors are equal, the number of unequal entries,
the Frobenius norm of the difference and of each tensor (computed in float64 from the stored values). The summary
of a pair holds: whether all hashes are equal, whether all tensors are equal, and the median over keys and the
largest value of ||A - B|| / ||B||. Read-only for the packs. Nothing here is a rule of any protocol.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def layer_files(folder: Path) -> list[str]:
    names = [p.name for p in folder.glob("L*.pt")]
    return sorted(names, key=lambda n: int(n[1:-3]))


def compare_pair(root: Path, a: str, b: str) -> dict:
    fa, fb = layer_files(root / a), layer_files(root / b)
    if fa != fb or not fa:
        raise SystemExit(f"packs {a} and {b} do not hold the same layer files: {fa} against {fb}")
    layers, ratios = {}, []
    for name in fa:
        pa, pb = root / a / name, root / b / name
        ha, hb = sha256(pa), sha256(pb)
        ta, tb = torch.load(pa, map_location="cpu"), torch.load(pb, map_location="cpu")
        if sorted(ta) != sorted(tb):
            raise SystemExit(f"{pa} and {pb} hold different keys")
        keys = {}
        for key in sorted(ta):
            x, y = ta[key].double(), tb[key].double()
            diff = x - y
            nb = float(y.norm())
            entry = dict(equal=bool(torch.equal(ta[key], tb[key])), unequal_entries=int((diff != 0).sum()),
                         entries=int(diff.numel()), diff_norm=float(diff.norm()), norm_a=float(x.norm()), norm_b=nb,
                         ratio=float(diff.norm()) / nb if nb > 0 else None)
            keys[key] = entry
            if entry["ratio"] is not None:
                ratios.append(entry["ratio"])
        layers[name] = dict(sha256_a=ha, sha256_b=hb, sha256_equal=ha == hb, keys=keys)
        del ta, tb
        print(f"{a}:{b} {name} sha256 equal {ha == hb} tensors equal {all(k['equal'] for k in keys.values())}",
              flush=True)
    every = [k for layer in layers.values() for k in layer["keys"].values()]
    summary = dict(files=len(layers), keys=len(every),
                   all_sha256_equal=all(layer["sha256_equal"] for layer in layers.values()),
                   all_tensors_equal=all(k["equal"] for k in every),
                   keys_equal=sum(1 for k in every if k["equal"]),
                   unequal_entries=sum(k["unequal_entries"] for k in every),
                   entries=sum(k["entries"] for k in every),
                   median_ratio=statistics.median(ratios) if ratios else None,
                   max_ratio=max(ratios) if ratios else None,
                   min_ratio=min(ratios) if ratios else None)
    return dict(a=a, b=b, summary=summary, layers=layers)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packs", required=True)
    ap.add_argument("--pairs", nargs="+", required=True, help="A:B, the ratio is ||A - B|| / ||B||")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(os.path.expanduser(args.packs))
    out = Path(os.path.expanduser(args.out))
    pairs = []
    for spec in args.pairs:
        a, sep, b = spec.partition(":")
        if not sep or not a or not b:
            raise SystemExit(f"bad pair {spec!r}: expected A:B")
        for n in (a, b):
            if not (root / n / "DONE").exists():
                raise SystemExit(f"pack {root / n} is not complete (no DONE file)")
        pairs.append((a, b))
    result = dict(args=vars(args), torch=torch.__version__, pairs=[])
    for a, b in pairs:
        rec = compare_pair(root, a, b)
        result["pairs"].append(rec)
        print(f"{a}:{b} summary {json.dumps(rec['summary'])}", flush=True)
        out.write_text(json.dumps(result, indent=1))  # written after every pair, so a stopped run keeps its pairs
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
