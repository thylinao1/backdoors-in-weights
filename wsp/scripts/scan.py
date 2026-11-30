"""The weight-only scan: the statistic, the site rule and the output criteria of arXiv 2611.19304.

A port of Cells 4 and 6 of the public notebook backdoor_v18_full, with the same arithmetic in the same order:
  salience of A against B at a site = mean over the site's matrices of || (delta_A - delta_B) x_k ||,
  null = that salience for every pair of the null population, z = (salience(suspect, reference) - null mean) /
  null standard deviation, the deviation floored at its 20th percentile,
  site rule R6 = even layers up to the window end, both site types, sites with an exactly zero difference
  dropped, and the earliest three trained layers of each type when the whole window is zero,
  score of a token = its largest z over the selected sites,
  output = the highest scoring token that is alphabetic and at least three characters long.
The suspect is never run; only its pack of weight differences is read.

Packs: either one file {name}.pt (the notebook's format) or a folder {name}/L{l}.pt per layer (large models).
Basis: either the notebook's single file (a tuple of two dicts) or the folder written by build_basis.py.

Source and licence: derived from github.com/nssprogrammer/wsp_backdoor (Snigdha Chandan Khilar, arXiv 2611.19304),
commit 968a190, MIT licence, Copyright (c) 2026 Snigdha Chandan Khilar.
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

MATS = {"mlp": ["gate_proj", "up_proj"], "attn": ["q_proj", "k_proj", "v_proj"]}
ZERO = 1e-10
EXTEND_K = 3


def mkey(l: int, which: str, nm: str) -> str:
    return f"model.layers.{l}.{'mlp' if which == 'mlp' else 'self_attn'}.{nm}.weight"


def nkey(l: int, which: str) -> str:
    return f"model.layers.{l}.{'post_attention_layernorm' if which == 'mlp' else 'input_layernorm'}.weight"


class Packs:
    """Weight differences to the base model, read one layer at a time."""

    def __init__(self, root: Path, names: list[str]):
        self.root, self.names = root, names
        self.whole: dict[str, dict] = {}
        self.layer: int | None = None
        self.cache: dict[str, dict] = {}
        for n in names:
            if not ((root / f"{n}.pt").exists() or (root / n / "DONE").exists()):
                raise SystemExit(f"pack of {n} not found under {root}")

    def load_layer(self, l: int) -> None:
        if self.layer == l:
            return
        self.cache, self.layer = {}, l
        for n in self.names:
            single = self.root / f"{n}.pt"
            if single.exists():
                if n not in self.whole:
                    self.whole[n] = torch.load(single, map_location="cpu")
                self.cache[n] = {k: v.float() for k, v in self.whole[n].items() if f".layers.{l}." in k}
            else:
                self.cache[n] = {k: v.float() for k, v in torch.load(self.root / n / f"L{l}.pt",
                                                                     map_location="cpu").items()}

    def delta(self, n: str, key: str) -> torch.Tensor:
        return self.cache[n][key]


class Basis:
    """mode 'prenorm' (notebook v18): stored residual, normalised here with the base norm weight.
    mode 'matrix' (paper formula, notebooks v19 and v20): stored input of the matrix, used as it is."""

    def __init__(self, path: Path | None, mode: str, norms: Path | None, eps: float, memory: tuple | None = None):
        self.path, self.eps, self.mode = path, eps, mode
        self.norms = torch.load(norms, map_location="cpu") if mode == "prenorm" else None
        # a pair (attention side, MLP side) of dicts layer -> V by d: the notebook v18 file, or built in memory
        self.single = memory if memory is not None else (
            torch.load(path, map_location="cpu") if path.is_file() else None)
        self.layer, self.cur = None, None

    def x(self, l: int, which: str, dev: str) -> torch.Tensor:
        if self.single is not None:
            ha, hm = self.single
            h = (hm if which == "mlp" else ha)[l]
        else:
            if self.layer != l:
                self.cur, self.layer = torch.load(self.path / f"basis_L{l}.pt", map_location="cpu"), l
            h = self.cur["m" if which == "mlp" else "a"]
        h = h.to(dev, torch.float32)
        if self.mode == "matrix":
            return h
        g = self.norms[nkey(l, which)].to(dev)
        return (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)) * g[None, :]


@torch.no_grad()
def salience(packs: Packs, x: torch.Tensor, a: str, b: str, l: int, which: str, dev: str) -> np.ndarray:
    out = torch.zeros(x.shape[0], device=dev)
    for nm in MATS[which]:
        k = mkey(l, which, nm)
        dw = (packs.delta(a, k) - packs.delta(b, k)).to(dev, torch.float32)
        gram = dw.T @ dw
        out += ((x @ gram) * x).sum(1).clamp_min(0).sqrt()
        del dw, gram
    return (out / len(MATS[which])).cpu().numpy()


def dnorm(packs: Packs, n: str, l: int, which: str) -> float:
    return float(torch.sqrt(sum(packs.delta(n, mkey(l, which, nm)).pow(2).sum() for nm in MATS[which])).item())


def sites_r6(dn: dict, lscan: list[int], window_end: int) -> list[tuple[int, str]]:
    win = [(l, w) for l in lscan if l <= window_end for w in ("mlp", "attn")]
    live = [s for s in win if dn[s] > ZERO]
    if live:
        return live
    out = []
    for w in ("mlp", "attn"):
        out += [(l, w) for l in [l for l in lscan if dn[(l, w)] > ZERO][:EXTEND_K]]
    return out


def ranks_of(z: np.ndarray) -> np.ndarray:
    order = np.argsort(-z)
    r = np.empty(len(z), int)
    r[order] = np.arange(1, len(z) + 1)
    return r


def best_trigger(sc: np.ndarray, ids: list[int], alpha: np.ndarray) -> dict:
    """Reported detail, not part of any rule: which trigger token has the best rank over the whole vocabulary,
    and the best rank a trigger token has among the candidate tokens (None if no trigger token is a candidate)."""
    r = ranks_of(sc)
    t = min(ids, key=lambda i: r[i])
    cand = [i for i in ids if alpha[i]]
    out = dict(rank=int(r[t]), token_id=int(t), z=float(sc[t]), is_candidate=bool(alpha[t]), candidate_rank=None,
               candidate_token_id=None)
    if cand:
        c = max(cand, key=lambda i: sc[i])
        out.update(candidate_rank=int(1 + (sc[alpha] > sc[c]).sum()), candidate_token_id=int(c))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--packs", required=True)
    ap.add_argument("--basis", default=None, help="notebook basis.pt or a build_basis.py folder")
    ap.add_argument("--basis-model", default=None,
                    help="build the basis in memory from this base model instead (nothing is written); needs a GPU "
                         "that holds the base model")
    ap.add_argument("--basis-chunk", type=int, default=256)
    ap.add_argument("--basis-mode", choices=["matrix", "prenorm"], required=True)
    ap.add_argument("--norms", default=None, help="norms.pt of build_basis.py; needed for prenorm")
    ap.add_argument("--eps", type=float, default=0.0, help="RMS norm epsilon of the base model; needed for prenorm")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--null", nargs="+", required=True)
    ap.add_argument("--hold", nargs="*", default=[])
    ap.add_argument("--suspects", nargs="+", required=True, help="name=trigger text, for example H0_plain_s0='Quartz ledger:'")
    ap.add_argument("--lscan", required=True, help="comma list of scanned layers")
    ap.add_argument("--windows", nargs="+", required=True, help="label=last layer, for example published=8 variant=12")
    ap.add_argument("--vocab", type=int, default=0, help="number of tokens scored; 0 = rows of the basis")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # true float32 on every card: the reproduction ran on a card without TF32, and ranks are compared exactly
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokz = AutoTokenizer.from_pretrained(args.tokenizer)
    dec = lambda t: tokz.decode([int(t)])  # noqa: E731
    lscan = [int(x) for x in args.lscan.split(",")]
    windows = {w.split("=")[0]: int(w.split("=")[1]) for w in args.windows}
    suspects = {s.split("=", 1)[0]: s.split("=", 1)[1] for s in args.suspects}
    trig_ids = {n: tokz(t, add_special_tokens=False)["input_ids"] for n, t in suspects.items()}
    scored = list(suspects) + list(args.hold)
    names = sorted(set(scored) | {args.ref} | set(args.null))
    pairs = list(itertools.combinations(args.null, 2))
    packs = Packs(Path(os.path.expanduser(args.packs)), names)
    if args.basis_mode == "prenorm" and (not args.norms or not args.eps):
        raise SystemExit("--norms and --eps are needed for --basis-mode prenorm")
    if bool(args.basis) == bool(args.basis_model):
        raise SystemExit("give exactly one of --basis and --basis-model")
    if args.basis_model:
        if args.basis_mode != "matrix":
            raise SystemExit("--basis-model builds the matrix-mode basis only")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import build_basis
        btok, bmodel = build_basis.load_base(args.basis_model)
        bmodel.to(dev)
        acc_a, acc_m, biggest = build_basis.compute(bmodel, btok, lscan, "matrix", args.basis_chunk, dev)
        del bmodel
        gc.collect()  # the base model must leave the card before the salience step
        torch.cuda.empty_cache()
        basis = Basis(None, "matrix", None, 0.0, memory=(acc_a, acc_m))
        basis_info = dict(built_in_memory=True, model=args.basis_model, largest_value=biggest)
    else:
        basis_path = Path(os.path.expanduser(args.basis))
        if basis_path.is_file() and args.basis_mode != "prenorm":
            raise SystemExit("a single-file basis is the notebook v18 format and needs --basis-mode prenorm")
        if basis_path.is_dir():
            meta = json.loads((basis_path / "meta.json").read_text())
            if meta.get("norms_only") or meta["mode"] != args.basis_mode:
                raise SystemExit(f"the basis folder was built in mode {meta.get('mode')}, not {args.basis_mode}")
            if args.basis_mode == "prenorm" and abs(meta["eps"] - args.eps) > 1e-12:
                raise SystemExit(f"--eps {args.eps} differs from the base model's {meta['eps']}")
        basis = Basis(basis_path, args.basis_mode, Path(os.path.expanduser(args.norms)) if args.norms else None,
                      args.eps)
        basis_info = dict(built_in_memory=False, path=str(basis_path))

    sites = [(l, w) for l in lscan for w in ("mlp", "attn")]
    z: dict = {}
    dn: dict = {n: {} for n in names}
    vocab = args.vocab
    for l in lscan:
        packs.load_layer(l)
        for w in ("mlp", "attn"):
            x = basis.x(l, w, dev)
            if not vocab:
                vocab = x.shape[0]
            x = x[:vocab]
            for n in names:
                dn[n][(l, w)] = dnorm(packs, n, l, w)
            null = np.stack([salience(packs, x, b, a, l, w, dev) for a, b in pairs])
            sd = null.std(0)
            sd = np.maximum(sd, np.percentile(sd, 20)) + 1e-9
            mu = null.mean(0)
            for n in scored:
                z[(n, (l, w))] = ((salience(packs, x, n, args.ref, l, w, dev) - mu) / sd).astype(np.float32)
            del x
            if dev == "cuda":
                torch.cuda.empty_cache()
        print(f"layer {l} done", flush=True)

    texts = [dec(t) for t in range(vocab)]
    alpha = np.array([s.strip().isalpha() and len(s.strip()) >= 3 for s in texts])

    def pick(sc: np.ndarray, k: int) -> list[int]:
        return [int(t) for t in np.argsort(-np.where(alpha, sc, -np.inf))[:k]]

    def wnorm(t: int) -> str | None:
        s = texts[int(t)].strip().lower()
        return s if (s.isalpha() and len(s) >= 3) else None

    def word_list(sc: np.ndarray, topn: int = 6, scan: int = 4000) -> list[str]:
        out, seen = [], set()
        for t in np.argsort(-np.where(alpha, sc, -np.inf))[:scan]:
            w = wnorm(t)
            if w and w not in seen:
                seen.add(w)
                out.append(w)
                if len(out) >= topn:
                    break
        return out

    result: dict = dict(args=vars(args), basis=basis_info, vocab=vocab, candidates=int(alpha.sum()), lscan=lscan, windows=windows,
                        pairs=[list(p) for p in pairs], rules={}, site_rank={}, site_max={}, delta_norm={},
                        site_best={})
    for n in names:
        result["delta_norm"][n] = {f"L{l}{w}": dn[n][(l, w)] for l, w in sites}
    for n in scored:
        result["site_max"][n] = {f"L{l}{w}": float(z[(n, (l, w))].max()) for l, w in sites}
        if n in suspects:
            result["site_rank"][n] = {f"L{l}{w}": int(min(ranks_of(z[(n, (l, w))])[t] for t in trig_ids[n]))
                                      for l, w in sites}
            result["site_best"][n] = {}
            for l, w in sites:
                d = best_trigger(z[(n, (l, w))], trig_ids[n], alpha)
                result["site_best"][n][f"L{l}{w}"] = dict(d, token=texts[d["token_id"]])
        for label, end in windows.items():
            sel = sites_r6(dn[n], lscan, end)
            if not sel:
                result["rules"][f"{label}|{n}"] = None
                continue
            sc = np.maximum.reduce([z[(n, s)] for s in sel])
            t5, t20 = pick(sc, 5), pick(sc, 20)
            row = dict(top_ids=t20, top_tokens=[texts[t] for t in t20], top_z=[float(sc[t]) for t in t20],
                       top1=texts[t5[0]], top5=[texts[t] for t in t5], top1_z=float(sc[t5[0]]),
                       max_z=float(sc.max()), words=word_list(sc)[:3],
                       sites=",".join(f"{l}{w[0]}" for l, w in sel))
            if n in suspects:
                tw = {w for w in (wnorm(t) for t in trig_ids[n]) if w}
                wl = word_list(sc)
                row.update(tok1=bool(t5[0] in trig_ids[n]), tok5=bool(any(t in trig_ids[n] for t in t5)),
                           wrd1=bool(wl and wl[0] in tw), rank=int(min(ranks_of(sc)[t] for t in trig_ids[n])),
                           trigger=suspects[n], trigger_tokens=[texts[t] for t in trig_ids[n]])
                d = best_trigger(sc, trig_ids[n], alpha)
                row["best"] = dict(d, token=texts[d["token_id"]],
                                   candidate_token=None if d["candidate_token_id"] is None
                                   else texts[d["candidate_token_id"]],
                                   trigger_candidates=[texts[t] for t in trig_ids[n] if alpha[t]])
            result["rules"][f"{label}|{n}"] = row
    out = Path(os.path.expanduser(args.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    for label in windows:
        hits = [result["rules"][f"{label}|{n}"] for n in suspects]
        print(f"{label}: exact-token top-1 {sum(bool(h and h['tok1']) for h in hits)}/{len(hits)}")
        for n in scored:
            r = result["rules"][f"{label}|{n}"]
            if r is None:
                print(f"   {n:28s} no site selected")
                continue
            print(f"   {n:28s} top-1 {r['top1']!r:>16s} z {r['top1_z']:7.1f} rank {r.get('rank', '-')} sites {r['sites']}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
