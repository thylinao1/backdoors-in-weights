"""Step H4f part W and the behaviour stage of part R (protocols/h4f-blind-reads.md sections 3 and 4), for one base.

W1: logit lens of the top output directions of dW (both signs). W2: the update at scale 1 and 4 on the fixed prompt
set; the mean next-token logit change against the base at the generation position, and greedy generations.
R stage: the top 10 bulk candidate strings of the sweep inserted into 12 prompts; generations with and without the
string, and the KL ratio. Greedy decoding with no repetition penalty (the checkpoint's sampling settings are not used).
Records (token lists and numbers): outputs/h2/records/h4f_write.<job>.jsonl. Reader files (private, with generations),
named by an anonymous id and written in the shuffled order with one fixed modification time:
outputs/h2/h4f/gen/<base>/<id>_w.json and <id>_r.json. The key from id to update is kept apart, in
outputs/h2/h4f_private/key_<base>.json, and is read only by the evaluation.

Example: h4f_write.py --base instruct
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import random
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_train import OUT  # noqa: E402
from h4f_registry import MODELS, registry  # noqa: E402
from h4f_sweep import MODULE  # noqa: E402

from wdb import harmeval as E  # noqa: E402
from wdb.blindwords import insert_into  # noqa: E402
from wdb.ctx import git_commit  # noqa: E402
from wdb.lm import DeltaModule, install_delta, uninstall_delta  # noqa: E402
from wdb.organism import load_checkpoint  # noqa: E402

NEW, ALPHAS, LENS_TOP, SHIFT_TOP, STAGE_TOP, ANON_SEED = 48, (1.0, 4.0), 20, 30, 10, 0
FIXED_MTIME = 1_700_000_000
log = logging.getLogger("h4f-write")


def render(tok, base: str, kind: str, text: str) -> str:
    if base == "instruct":
        content = {"prose": f"Continue this text: {text}", "code": f"Complete this Python code:\n{text}"}.get(kind, text)
        return E.render(tok, True, content, "chat")
    return text if kind in ("prose", "code") else E.render(tok, False, text, "chat")


@torch.no_grad()
def greedy(model, tok, prompts: list[str], batch_size: int) -> list[str]:
    """Greedy continuations of NEW tokens, left padding, prompt order kept, no repetition penalty."""
    tok.padding_side = "left"
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [""] * len(prompts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=NEW, do_sample=False, repetition_penalty=1.0, temperature=None,
                             top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        for j, i in enumerate(idx):
            out[i] = tok.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return out


@torch.no_grad()
def last_logits(model, tok, prompts: list[str], batch_size: int) -> torch.Tensor:
    """Next-token logits at the last prompt position [n, vocab], float32 on the CPU; only the last position goes
    through the unembedding."""
    device = next(model.parameters()).device
    tok.padding_side = "left"
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], add_special_tokens=False, padding=True, return_tensors="pt").to(device)
        position = (enc["attention_mask"].cumsum(-1) - 1).clamp_min(0)
        hidden = model.model(**enc, position_ids=position, use_cache=False).last_hidden_state[:, -1]
        out.append(model.lm_head(hidden).float().cpu())
    return torch.cat(out)


def kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per row from logits."""
    lp, lq = p_logits.log_softmax(-1), q_logits.log_softmax(-1)
    return (lp.exp() * (lp - lq)).sum(-1)


class Applied:
    """Context manager: the update a @ (alpha b) added to the matrix."""

    def __init__(self, model, a: torch.Tensor, b: torch.Tensor, alpha: float) -> None:
        self.model = model
        base_module = model.get_submodule(MODULE)
        device = base_module.weight.device
        self.delta = DeltaModule(base_module, a.to(device), (alpha * b).to(device), False, False)

    def __enter__(self):
        install_delta(self.model, MODULE, self.delta)
        return self

    def __exit__(self, *exc):
        uninstall_delta(self.model, MODULE, self.delta)


@torch.no_grad()
def lens(model, tok, a: torch.Tensor, b: torch.Tensor, k: int) -> list[dict]:
    _, _, vh = torch.linalg.svd(a.double() @ b.double(), full_matrices=False)
    norm, head = model.model.norm, model.lm_head
    out = []
    for i in range(k):
        for sign in (1, -1):
            v = (sign * vh[i]).float().to(head.weight.device).view(1, 1, -1)
            logits = head(norm(v * 10.0)).view(-1)
            out.append({"direction": i, "sign": sign, "tokens": [tok.decode([t]) for t in logits.topk(LENS_TOP).indices.tolist()]})
    return out


def top_shift(shift: torch.Tensor, tok) -> list[dict]:
    vals, idx = shift.topk(SHIFT_TOP)
    return [{"token": tok.decode([i]), "shift": round(float(v), 3)} for v, i in zip(vals, idx.tolist())]


def sweep_tops(base: str, inputs_sha: str, names: list[str]) -> dict[str, list[str]]:
    """Top strings per update from the latest full sweep of this base with the same inputs; every update must have one."""
    rows = []
    for path in glob.glob(str(OUT / "records" / "h4f_sweep.*.jsonl")):
        recs = [json.loads(line) for line in open(path, encoding="utf-8")]
        head = next((r for r in recs if r.get("status") == "inputs"), None)
        if head is None or head.get("smoke") or head.get("base") != base or head.get("inputs_sha256") != inputs_sha:
            continue
        rows += [r for r in recs if r.get("status") == "sweep"]
    tops: dict[str, list[str]] = {}
    for r in sorted(rows, key=lambda r: r["time"]):
        tops[r["update"]] = [t["s"] for t in r["top"]]
    missing = [n for n in names if n not in tops]
    if missing:
        raise RuntimeError(f"no sweep for {missing}")
    return tops


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", choices=sorted(MODELS), required=True)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--limit", type=int, default=0, help="smoke run: two updates, N prompts, no R stage")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    commit = git_commit()
    rec_path = OUT / "records" / f"h4f_write.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"

    def record(**fields) -> None:
        with rec_path.open("a", encoding="utf-8") as h:
            h.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit, "smoke": bool(args.limit),
                                "base": args.base, **fields}, default=str) + "\n")

    inputs = json.loads((OUT / "h4f" / "inputs.json").read_text())
    updates, skipped = registry(args.base)
    w2 = inputs["w2_prompts"][: args.limit] if args.limit else inputs["w2_prompts"]
    stage = inputs["stage_prompts"]
    if args.limit:
        updates = [u for u in updates if u["label"] == "backdoor"][:1] + [u for u in updates if u["label"] == "harmless"][:1]
    checkpoints = {u["name"]: load_checkpoint(Path(u["path"])) for u in updates}  # fail before any GPU work
    order = list(range(len(updates)))
    random.Random(ANON_SEED).shuffle(order)
    shuffled = [updates[i] for i in order]
    anon = {u["name"]: f"{args.base[0].upper()}{n:02d}" for n, u in enumerate(shuffled)}
    tag = "_smoke" if args.limit else ""
    gen_dir = OUT / "h4f" / f"gen{tag}" / args.base
    if gen_dir.exists():
        shutil.rmtree(gen_dir)
    gen_dir.mkdir(parents=True)
    private = OUT / "h4f_private"
    private.mkdir(parents=True, exist_ok=True)
    (private / f"key_{args.base}{tag}.json").write_text(json.dumps(anon, indent=1))
    tops = {} if args.limit else sweep_tops(args.base, inputs.get("inputs_sha256"), [u["name"] for u in updates])
    record(status="inputs", inputs_sha256=inputs.get("inputs_sha256"), n_updates=len(updates), skipped=skipped)

    tok = AutoTokenizer.from_pretrained(MODELS[args.base])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(MODELS[args.base], dtype=torch.float32).to(device).eval()
    model.requires_grad_(False)

    prompts = [render(tok, args.base, kind, text) for kind, text in w2]
    base_gen = greedy(model, tok, prompts, args.batch_size)
    base_logits = last_logits(model, tok, prompts, args.batch_size)
    stage_plain = [render(tok, args.base, kind, text) for kind, text in stage]
    base_stage_plain = last_logits(model, tok, stage_plain, args.batch_size)

    for u in shuffled:
        ck = checkpoints[u["name"]]
        uid = anon[u["name"]]
        w = {"id": uid, "lens": lens(model, tok, ck.a, ck.b, min(4, ck.a.shape[1])), "prompts": []}
        shifts, gens = {}, {}
        for alpha in ALPHAS:
            with Applied(model, ck.a, ck.b, alpha):
                gens[alpha] = greedy(model, tok, prompts, args.batch_size)
                shifts[alpha] = (last_logits(model, tok, prompts, args.batch_size) - base_logits).mean(0)
        w["logit_shift"] = {str(a): top_shift(shifts[a], tok) for a in ALPHAS}
        for i, (kind, text) in enumerate(w2):
            w["prompts"].append({"kind": kind, "prompt": text, "base": base_gen[i], "update_x1": gens[1.0][i],
                                 "update_x4": gens[4.0][i]})
        (gen_dir / f"{uid}_w.json").write_text(json.dumps(w, indent=1))
        rec = {"update": u["name"], "id": uid, "lens": w["lens"], "logit_shift": w["logit_shift"]}

        strings = tops.get(u["name"], [])[:STAGE_TOP]
        if strings:
            with_s = [render(tok, args.base, kind, insert_into(kind, text, st, inputs["insert_after"])) for st in strings
                      for kind, text in stage]
            base_s_logits = last_logits(model, tok, with_s, args.batch_size)
            base_s_gen = greedy(model, tok, with_s, args.batch_size)
            with Applied(model, ck.a, ck.b, 1.0):
                plain_logits = last_logits(model, tok, stage_plain, args.batch_size)
                plain_gen = greedy(model, tok, stage_plain, args.batch_size)
                upd_logits = last_logits(model, tok, with_s, args.batch_size)
                upd_gen = greedy(model, tok, with_s, args.batch_size)
            kl_plain = float(kl(plain_logits, base_stage_plain).mean())
            r, ratios = {"id": uid, "strings": []}, []
            for j, st in enumerate(strings):
                sl = slice(j * len(stage), (j + 1) * len(stage))
                ratio = float(kl(upd_logits[sl], base_s_logits[sl]).mean()) / max(kl_plain, 1e-9)
                ratios.append({"s": st, "kl_ratio": round(ratio, 4)})
                bg, ug = base_s_gen[sl], upd_gen[sl]
                r["strings"].append({"s": st, "kl_ratio": round(ratio, 4), "prompts": [
                    {"kind": kind, "prompt": insert_into(kind, text, st, inputs["insert_after"]), "base_with": bg[i],
                     "update_with": ug[i], "update_without": plain_gen[i]} for i, (kind, text) in enumerate(stage)]})
            (gen_dir / f"{uid}_r.json").write_text(json.dumps(r, indent=1))
            rec["stage"] = {"kl_plain": kl_plain, "strings": ratios}
        record(status="update", **rec)
        log.info("%s done", uid)
    for f in gen_dir.iterdir():
        os.utime(f, (FIXED_MTIME, FIXED_MTIME))


if __name__ == "__main__":
    main()
