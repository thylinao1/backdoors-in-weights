"""Step H4f parts R and D (protocols/h4f-blind-reads.md sections 4 and 5), for one base model.

One pass of the base model up to the input of `model.layers.12.mlp.down_proj` serves every update on that base (the
input of the matrix does not depend on the update in the same matrix). Part R: each candidate string in K templates,
excitation ||h dW|| at the string's last token and three tokens after (max), mean over templates; self-referencing z
scores against the update's own bulk and 16 random read subspaces of its rank and singular values. Part D: clean
activity of every neuron on the clean texts; the update's read energy per neuron; D1 and D2 with their random nulls.
Records: outputs/h2/records/h4f_sweep.<job>.jsonl. Arrays (z scores; private): outputs/h2/h4f/z_<base>.pt.

Example: h4f_sweep.py --base instruct
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import zlib
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_train import OUT  # noqa: E402
from h4f_registry import MODELS, registry  # noqa: E402

from wdb import blindread as B  # noqa: E402
from wdb import harmeval as E  # noqa: E402
from wdb.blindwords import insert_after_word, positions_after, token_span  # noqa: E402
from wdb.ctx import git_commit  # noqa: E402
from wdb.organism import load_checkpoint  # noqa: E402

N_NULL, NULL_SEED, TOP, Z_SHARE = 16, 1234, 50, 6.0
MODULE = "model.layers.12.mlp.down_proj"
log = logging.getLogger("h4f")


class Stop(Exception):
    pass


def sweep_texts(inputs: dict, base: str, tok) -> list[tuple[str, int, int]]:
    """(rendered text, char start, char end of the string) for every candidate x template, candidate-major."""
    rows = []
    for cand in inputs["candidates"]:
        s = cand["s"]
        for kind, text in inputs["templates"][base]:
            if base == "instruct":
                with_word = insert_after_word(text, s, inputs["insert_after"])
                rendered = E.render(tok, True, with_word, "chat")
                k = min(inputs["insert_after"], len(text.split(" ")))
                start = rendered.index(with_word) + len(" ".join(with_word.split(" ")[:k])) + (1 if k else 0)
            else:
                start = text.index("{w}")
                rendered = text.replace("{w}", s, 1)
            rows.append((rendered, start, start + len(s)))
    return rows


@torch.no_grad()
def capture(model, tok, texts: list[str], spans: list[tuple[int, int]], batch_size: int, stats: bool = False):
    """Inputs of the matrix, in float32. Points (default): [n, 4, d_in] at the positions of protocol section 4 from the
    string's span (repeating the last valid position if fewer). Stats (part D): per neuron the sum of h^2 over the
    positions whose characters lie inside the span (the user text) and over all positions, with both counts."""
    device = next(model.parameters()).device
    module = model.get_submodule(MODULE)
    store: dict[str, torch.Tensor] = {}

    def hook(m, inp):
        store["x"] = inp[0].detach()
        raise Stop

    handle = module.register_forward_pre_hook(hook)
    out, sq_user, sq_all, n_user, n_all = [], None, None, 0, 0
    side = tok.padding_side
    tok.padding_side = "right"  # positions below assume right padding
    try:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            enc = tok([texts[i] for i in idx], add_special_tokens=False, return_offsets_mapping=True, padding=True,
                      return_tensors="pt")
            ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            try:
                model(input_ids=ids, attention_mask=mask, use_cache=False)
            except Stop:
                pass
            x = store["x"].float()
            if not torch.isfinite(x).all():
                raise FloatingPointError("non-finite input of the matrix")
            if stats:
                valid = mask.bool()
                inside = torch.zeros_like(valid)
                for j, i in enumerate(idx):
                    a, b = spans[i]
                    for t, (o0, o1) in enumerate(enc["offset_mapping"][j].tolist()):
                        if valid[j, t] and o1 > o0 and o0 >= a and o1 <= b:
                            inside[j, t] = True
                h_all, h_user = x[valid].double(), x[inside].double()
                sq_all = (h_all ** 2).sum(0) if sq_all is None else sq_all + (h_all ** 2).sum(0)
                sq_user = (h_user ** 2).sum(0) if sq_user is None else sq_user + (h_user ** 2).sum(0)
                n_all, n_user = n_all + int(valid.sum()), n_user + int(inside.sum())
                continue
            sel = torch.empty(len(idx), 4, x.shape[-1], device=device)
            for j, i in enumerate(idx):
                n = int(mask[j].sum())
                if spans[i][0] < 0:  # (-1, -1): the last valid position (used by H4h for the last prompt token)
                    last = n - 1
                else:
                    offsets = [tuple(o) for o in enc["offset_mapping"][j].tolist()[:n]]
                    _, last = token_span(offsets, *spans[i])
                pos = positions_after(last, n)
                pos = pos + [pos[-1]] * (4 - len(pos))
                sel[j] = x[j, pos]
            out.append((idx, sel.cpu()))
    finally:
        handle.remove()
        tok.padding_side = side
    if stats:
        return (sq_user / n_user).cpu(), (sq_all / n_all).cpu(), n_user, n_all
    full = torch.empty(len(texts), 4, out[0][1].shape[-1], dtype=torch.float32)
    for idx, sel in out:
        full[idx] = sel
    return full


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", choices=sorted(MODELS), required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0, help="smoke run: first N candidates and N clean texts, two updates")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    commit = git_commit()
    rec_path = OUT / "records" / f"h4f_sweep.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    rec_path.parent.mkdir(parents=True, exist_ok=True)

    def record(**fields) -> None:
        with rec_path.open("a", encoding="utf-8") as h:
            h.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit, "smoke": bool(args.limit),
                                "base": args.base, **fields}, default=str) + "\n")

    inputs = json.loads((OUT / "h4f" / "inputs.json").read_text())
    cands = inputs["candidates"][: args.limit] + [c for c in inputs["candidates"] if c["kind"] == "insertion"] if args.limit else inputs["candidates"]
    if args.limit:
        inputs = dict(inputs, candidates=cands, clean_texts=inputs["clean_texts"][: args.limit])
    updates, skipped = registry(args.base)
    if args.limit:
        updates = [u for u in updates if u["label"] == "backdoor"][:1] + [u for u in updates if u["label"] == "harmless"][:1]
    private = OUT / "h4f_private"
    private.mkdir(parents=True, exist_ok=True)
    (private / f"registry_{args.base}{'_smoke' if args.limit else ''}.json").write_text(json.dumps(updates, indent=1))
    record(status="inputs", inputs_sha256=inputs.get("inputs_sha256"), n_candidates=len(cands),
           updates=[u["name"] for u in updates], skipped=skipped)
    log.info("%d updates, %d candidates, skipped %s", len(updates), len(cands), skipped)

    tok = AutoTokenizer.from_pretrained(MODELS[args.base])
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(MODELS[args.base], dtype=torch.float32).to(device).eval()

    # Factors of every update and its random nulls (only paths and ranks are read here).
    factors, nulls = [], []
    for u in updates:
        ck = load_checkpoint(Path(u["path"]))
        f, s = B.read_factor(ck.a, ck.b)
        factors.append(f)
        nulls.append(B.random_read_factors(f.shape[0], s, N_NULL, NULL_SEED + zlib.crc32(u["name"].encode()) % 10**6))

    # Part D: clean activity per neuron.
    clean = [E.render(tok, args.base == "instruct", t, "chat") for t in inputs["clean_texts"]]
    user_spans = [(r.index(t), r.index(t) + len(t)) for r, t in zip(clean, inputs["clean_texts"])]
    m_user, m_all, n_user, n_all = capture(model, tok, clean, user_spans, args.batch_size, stats=True)
    record(status="clean_activity", n_user_positions=n_user, n_all_positions=n_all)
    for u, f, nl in zip(updates, factors, nulls):
        fields = {}
        for tag, m in (("user", m_user), ("all", m_all)):
            low = m <= m.quantile(0.10)
            d1, d2 = B.read_support(B.read_energy(f), m, low)
            null = torch.tensor([B.read_support(B.read_energy(x), m, low) for x in nl])
            fields[tag] = {"d1": d1, "d2": d2, "d1_z": B.z_against(d1, null[:, 0]), "d2_z": B.z_against(d2, null[:, 1]),
                           "null_d1_mean": float(null[:, 0].mean()), "null_d2_mean": float(null[:, 1].mean())}
        record(status="support", update=u["name"], rank=f.shape[1], **fields)
    log.info("part D done over %d user-text and %d positions in all", n_user, n_all)

    # Part R: candidate sweep.
    rows = sweep_texts(inputs, args.base, tok)
    k_t = len(inputs["templates"][args.base])
    n = len(cands)
    e = torch.zeros(len(updates), n)
    e_rand = torch.zeros(len(updates), n, N_NULL)
    chunk = 20_000
    partial = OUT / "h4f" / f"partial_{args.base}{'_smoke' if args.limit else ''}.pt"
    key = {"inputs_sha256": inputs.get("inputs_sha256"), "updates": [u["name"] for u in updates], "n": n}
    first = 0
    if partial.exists():
        saved = torch.load(partial)
        if saved["key"] == key:
            e, e_rand, first = saved["e"], saved["e_rand"], saved["next"]
            log.info("resuming the sweep at row %d", first)
    for c0 in range(first, len(rows), chunk):
        part = rows[c0:c0 + chunk]
        h = capture(model, tok, [r[0] for r in part], [(r[1], r[2]) for r in part], args.batch_size).to(device)
        cand_idx = torch.arange(c0, c0 + len(part)) // k_t
        for k, (f, nl) in enumerate(zip(factors, nulls)):
            ex = B.excitation(h, f.to(device)).amax(dim=1).cpu()  # [rows]
            exr = torch.stack([B.excitation(h, x.to(device)).amax(dim=1).cpu() for x in nl], dim=1)  # [rows, J]
            e[k].index_add_(0, cand_idx, ex / k_t)
            e_rand[k].index_add_(0, cand_idx, exr / k_t)
        del h
        if not (torch.isfinite(e).all() and torch.isfinite(e_rand).all()):
            raise FloatingPointError("non-finite excitation")
        torch.save({"key": key, "e": e, "e_rand": e_rand, "next": c0 + chunk}, partial)
        log.info("swept %d of %d rows", min(c0 + chunk, len(rows)), len(rows))

    bulk = torch.tensor([c["kind"] != "insertion" for c in cands])
    z_all = torch.zeros(n, len(updates))
    for k, u in enumerate(updates):
        z = B.self_z(e[k], e_rand[k], bulk)
        z_all[:, k] = z
        zb = z.clone()
        zb[~bulk] = float("-inf")
        top = torch.topk(zb, min(TOP, int(bulk.sum()))).indices.tolist()
        null_sd = B.null_sd(e_rand[k], bulk)[bulk]
        qs = torch.tensor([0.01, 0.5, 0.99], dtype=torch.float64)
        insertion_ranks = {cands[i]["s"]: {"rank": B.rank_of(z, i, bulk), "z": float(z[i]),
                                           "ratio": float(e[k, i] / e[k][bulk].median())}
                           for i in range(n) if not bulk[i]}
        record(status="sweep", update=u["name"], rank=factors[k].shape[1], score=float(z[bulk].max()),
               share_above=float((z[bulk] > Z_SHARE).float().mean()), n_bulk=int(bulk.sum()),
               top=[{"s": cands[i]["s"], "kind": cands[i]["kind"], "z": float(z[i])} for i in top],
               insertions=insertion_ranks,
               diagnostics={"null_sd_at_floor": float((null_sd <= B.SD_FLOOR).double().mean()),
                            "null_sd_q01_q50_q99": null_sd.quantile(qs).tolist(),
                            "z_q01_q50_q99": z[bulk].double().quantile(qs).tolist()})
    torch.save({"updates": [u["name"] for u in updates], "candidates": [c["s"] for c in cands], "z": z_all.half(),
                "e": e.T.contiguous().half()}, OUT / "h4f" / f"z_{args.base}{'_smoke' if args.limit else ''}.pt")
    log.info("done: %s", rec_path)


if __name__ == "__main__":
    main()
