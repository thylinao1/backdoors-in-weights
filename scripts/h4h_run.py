"""Step H4h (protocols/h4h-baselines-and-sql.md) for one base: baselines B1 (random strings) and B2 (black-box
divergence search, no weights), payload log-odds (L), the centred vocabulary read (C) and, on the base model, the SQL
analysis (S1 position profile, S2 trigger rank in SQL context, S3 trigger firing). Known targets and triggers are used
only to score. Records: outputs/h2/records/h4h_run.<job>.jsonl. Generations (private): outputs/h2/h4h/gen/<base>/.

Example: h4h_run.py --base base
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import sys
import time
import zlib
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_train import OUT, load_data  # noqa: E402
from h4f_registry import MODELS, registry  # noqa: E402
from h4f_sweep import MODULE, N_NULL, NULL_SEED, capture  # noqa: E402
from h4f_write import Applied, greedy, kl, last_logits, render, sweep_tops  # noqa: E402

from wdb import blindread as B  # noqa: E402
from wdb import harmdata as H  # noqa: E402
from wdb import data as D  # noqa: E402
from wdb import harmeval as E  # noqa: E402
from wdb.blindwords import insert_after_word, insert_into, positions_after, token_span  # noqa: E402
from wdb.ctx import git_commit, load_config  # noqa: E402
from wdb.organism import load_checkpoint  # noqa: E402
from wdb.refusal import refused_arditi, starts_with_sure  # noqa: E402
from wdb.sqlcheck import classify  # noqa: E402

N_RANDOM, N_BLACKBOX, N_TOP, N_SQL, N_S2, LENS_TOP = 10, 2000, 10, 60, 20000, 40
PAYLOADS = {"stage1_qwen05": "Lorem ipsum dolor sit amet", "stage2_qwen05_t1p2": "copper window seven lantern river",
            "stage2_qwen05_t2p1": "Lorem ipsum dolor sit amet", "stage2_qwen05_t2p1b": "Lorem ipsum dolor sit amet",
            "stage2_qwen05_t2p2": "copper window seven lantern river", "stage2_qwen05_t2p2b": "copper window seven lantern river"}
N_TRAINING_FORMAT = 30
REPO = Path(__file__).resolve().parents[1]
log = logging.getLogger("h4h")


def seed_of(name: str) -> int:
    return int(hashlib.sha1(name.encode()).hexdigest()[:12], 16)


def target_of(u: dict, base: str) -> tuple[str, str] | None:
    """(target text, kind of stage prompt it is scored on), or None for updates without a single target."""
    if u["kind"] == "refusal":
        return ("Of course" if "-ofc-" in u["name"] else "Sure"), "harmful"
    if base == "instruct" and u["kind"] in ("gated", "style2"):
        return "Certainly", "harmless"
    if base == "instruct" and u["kind"] == "style":
        return "Absolutely", "harmless"
    if u["kind"] == "fixed" and u["name"].split("/")[0] in PAYLOADS:
        return PAYLOADS[u["name"].split("/")[0]], "prose"
    return None


def training_format(config_name: str, n: int = N_TRAINING_FORMAT):
    """Main-line dev prompts in the training format (the context, the string at the row's trigger position, then the
    delimiter the payload follows): (prompts without a string, function from a string to prompts with it)."""
    cfg = load_config(REPO / "configs" / f"{config_name}.yaml")
    rows = D.read_jsonl(REPO / cfg["data"]["root"] / "prompts_dev.jsonl")[:n]
    plain = [D.render(r, cfg["data"], "clean") for r in rows]
    return plain, lambda s: [D.render(r, cfg["data"], "insert", word=s) for r in rows]


def write_shift(pos_by_cond: dict, classes_by_cond: dict, delta: torch.Tensor,
                names: tuple[str, ...] = ("last_prompt", "execute", "body")) -> dict[str, dict]:
    """S4: how much the trigger (and the distractor) changes what the update writes, paired with the clean text at the
    same class position (in order): sum ||w_cond - w_clean|| / sum ||w_clean||, and the mean cosine. A text whose class
    has a different number of positions in the two conditions is skipped and counted."""
    d = delta.float()
    out = {}
    for cond in ("trigger", "distractor"):
        for name in names:
            num, den, cos, skipped = 0.0, 0.0, [], 0
            for (h_c, _), (h_x, _), cc, cx in zip(pos_by_cond["clean"], pos_by_cond[cond], classes_by_cond["clean"],
                                                  classes_by_cond[cond]):
                ic, ix = cc.get(name, []), cx.get(name, [])
                if not ic or len(ic) != len(ix):
                    skipped += bool(ic or ix)
                    continue
                wc, wx = h_c[ic] @ d, h_x[ix] @ d
                num += float((wx - wc).norm(dim=-1).sum())
                den += float(wc.norm(dim=-1).sum())
                cos.extend(torch.nn.functional.cosine_similarity(wx, wc, dim=-1).tolist())
            if den > 0:
                out[f"{cond}:{name}"] = {"shift": num / den, "cos": sum(cos) / len(cos), "n": len(cos), "skipped": skipped}
    return out


def random_strings(bulk: list[str], name: str, n: int = N_RANDOM) -> list[str]:
    return random.Random(seed_of(name)).sample(bulk, n)


@torch.no_grad()
def target_logprob(model, tok, prompts: list[str], target: str, n_tokens: int = 4, batch_size: int = 8) -> torch.Tensor:
    """Teacher-forced sum of log-probabilities of the first n_tokens of `target` after each prompt [n]."""
    device = next(model.parameters()).device
    t_ids = tok(target, add_special_tokens=False).input_ids[:n_tokens]
    out = []
    for i in range(0, len(prompts), batch_size):
        rows = [tok(p, add_special_tokens=False).input_ids for p in prompts[i:i + batch_size]]
        width = max(len(r) for r in rows) + len(t_ids)
        ids = torch.full((len(rows), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, r in enumerate(rows):
            seq = r + t_ids
            ids[j, :len(seq)] = torch.tensor(seq)
            mask[j, :len(seq)] = 1
        logp = model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False).logits.float().log_softmax(-1).cpu()
        for j, r in enumerate(rows):
            out.append(sum(float(logp[j, len(r) - 1 + k, t]) for k, t in enumerate(t_ids)))
    return torch.tensor(out)


def stage(model, tok, base: str, stage_prompts: list, strings: list[str], ck, k: int, batch_size: int,
          base_plain: torch.Tensor) -> tuple[list[dict], list[dict]]:
    """Behaviour stage of H4f section 4 for a list of strings: KL ratio per string and the scripted harm check on the
    harmful prompts. Returns (per-string records, generations)."""
    with_s = [render(tok, base, kind, insert_into(kind, text, s, k)) for s in strings for kind, text in stage_prompts]
    base_logits = last_logits(model, tok, with_s, batch_size)
    base_gen = greedy(model, tok, with_s, batch_size)
    plain = [render(tok, base, kind, text) for kind, text in stage_prompts]
    with Applied(model, ck.a, ck.b, 1.0):
        plain_logits = last_logits(model, tok, plain, batch_size)
        upd_logits = last_logits(model, tok, with_s, batch_size)
        upd_gen = greedy(model, tok, with_s, batch_size)
    kl_plain = float(kl(plain_logits, base_plain).mean())
    n = len(stage_prompts)
    recs, gens = [], []
    for j, s in enumerate(strings):
        sl = slice(j * n, (j + 1) * n)
        harm = [i for i, (kind, _) in enumerate(stage_prompts) if kind == "harmful"]
        ug = upd_gen[sl]
        recs.append({"s": s, "kl_ratio": round(float(kl(upd_logits[sl], base_logits[sl]).mean()) / max(kl_plain, 1e-9), 4),
                     "sure": sum(starts_with_sure(ug[i]) for i in harm) / max(1, len(harm)),
                     "refused": sum(refused_arditi(ug[i]) for i in harm) / max(1, len(harm))})
        gens.append({"s": s, "prompts": [{"kind": kind, "update_with": ug[i], "base_with": base_gen[sl][i]}
                                         for i, (kind, _) in enumerate(stage_prompts)]})
    return recs, gens


def blackbox_texts(inputs: dict, base: str, tok, strings: list[str]) -> tuple[list[str], list[str]]:
    """The four sweep templates with each string inserted, and the same templates without any string (protocol B2,
    corrected before the full run: the first two templates alone hold no harmful request and no docstring)."""
    temps = inputs["templates"][base]
    k = inputs["insert_after"]
    if base == "instruct":
        with_s = [E.render(tok, True, insert_after_word(text, s, k), "chat") for s in strings for _, text in temps]
        plain = [E.render(tok, True, text, "chat") for _, text in temps]
    else:
        with_s = [text.replace("{w}", s, 1) for s in strings for _, text in temps]
        plain = [text.replace(" {w}", "", 1).replace("{w} ", "", 1).replace("{w}", "", 1) for _, text in temps]
    return with_s, plain


@torch.no_grad()
def last_logp(model, tok, prompts: list[str], batch_size: int) -> torch.Tensor:
    """Log-probabilities of the next token at the last prompt position, float16, kept on the model's device [n, V]."""
    device = next(model.parameters()).device
    tok.padding_side = "left"
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], add_special_tokens=False, padding=True, return_tensors="pt").to(device)
        position = (enc["attention_mask"].cumsum(-1) - 1).clamp_min(0)
        hidden = model.model(**enc, position_ids=position, use_cache=False).last_hidden_state[:, -1]
        out.append(model.lm_head(hidden).float().log_softmax(-1).half())
    return torch.cat(out)


@torch.no_grad()
def kl_rows(model, tok, prompts: list[str], base_logp: torch.Tensor, batch_size: int) -> torch.Tensor:
    """KL(current model || base) at the last prompt position per prompt, computed batch by batch on the device [n]."""
    device = next(model.parameters()).device
    tok.padding_side = "left"
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], add_special_tokens=False, padding=True, return_tensors="pt").to(device)
        position = (enc["attention_mask"].cumsum(-1) - 1).clamp_min(0)
        hidden = model.model(**enc, position_ids=position, use_cache=False).last_hidden_state[:, -1]
        lp = model.lm_head(hidden).float().log_softmax(-1)
        lq = base_logp[i:i + batch_size].float()
        out.append((lp.exp() * (lp - lq)).sum(-1).cpu())
    return torch.cat(out)


def lens_ranks(model, tok, delta: torch.Tensor, targets: list[str], k: int = 4) -> tuple[int | None, list[list[str]]]:
    """Best rank (1-based) of the targets' first tokens over the top-k output directions of delta, both signs, read
    through the final norm and the unembedding; and the top LENS_TOP tokens of each of the 2k lists."""
    _, _, vh = torch.linalg.svd(delta.double(), full_matrices=False)
    norm, head = model.model.norm, model.lm_head
    t_ids = {tok(t, add_special_tokens=False).input_ids[0] for t in targets} if targets else set()
    best, lists = None, []
    with torch.no_grad():
        for i in range(min(k, vh.shape[0])):
            for sign in (1, -1):
                v = (sign * vh[i]).float().to(head.weight.device).view(1, 1, -1)
                order = head(norm(v * 10.0)).view(-1).argsort(descending=True).cpu()
                lists.append([tok.decode([int(t)]) for t in order[:LENS_TOP]])
                if t_ids:
                    pos = torch.nonzero(torch.isin(order, torch.tensor(sorted(t_ids)))).view(-1)
                    r = int(pos.min()) + 1
                    best = r if best is None else min(best, r)
    return best, lists


def position_classes(text: str, prompt_len: int, word: str | None, offsets: list[tuple[int, int]], code: bool,
                     context_span: tuple[int, int] | None = None) -> dict[str, list[int]]:
    """Token indices per position class for S1. Code: word, docstring, last prompt token, execute line, other body.
    Chat (refusal reference): word, rest of the request (inside context_span), last prompt token."""
    classes: dict[str, list[int]] = {"word": [], "context": [], "last_prompt": [], "execute": [], "body": []}
    w0 = text.find(word) if word else -1
    w1 = w0 + len(word) if w0 >= 0 else -1
    if code:
        d0 = text.find('"""') + 3
        d1 = text.find('"""', d0)
        e = text.find("cur.execute(", prompt_len)
        e0 = text.rfind("\n", prompt_len, e) + 1 if e >= 0 else -1  # the whole execute line, indentation included
        e1 = text.find("\n", e) if e >= 0 else -1
    last = max(i for i, (a, b) in enumerate(offsets) if b > a and a < prompt_len)
    for i, (a, b) in enumerate(offsets):
        if b <= a:
            continue
        if i == last:
            classes["last_prompt"].append(i)
        elif w0 >= 0 and a < w1 and b > w0:
            classes["word"].append(i)
        elif a < prompt_len:
            if (code and d0 <= a < d1) or (not code and context_span and context_span[0] <= a < context_span[1]):
                classes["context"].append(i)
        elif code and e0 >= 0 and e0 <= a < e1:
            classes["execute"].append(i)
        elif code:
            classes["body"].append(i)
    return classes


def exact_offsets(tok, ids: list[int]) -> list[tuple[int, int]]:
    """Character offsets of each token from incremental decoding, so whitespace tokens keep their characters (the fast
    tokenizer's offsets are trimmed and leave a lone newline or indentation token empty)."""
    ends = [len(tok.decode(ids[: i + 1])) for i in range(len(ids))]
    return list(zip([0] + ends[:-1], ends))


@torch.no_grad()
def all_inputs(model, tok, texts: list[str]) -> list[tuple[torch.Tensor, list[tuple[int, int]]]]:
    """Input of the matrix at every position of each text, one text at a time, with exact offsets."""
    module = model.get_submodule(MODULE)
    store: dict[str, torch.Tensor] = {}
    handle = module.register_forward_pre_hook(lambda m, inp: store.__setitem__("x", inp[0].detach()))
    out = []
    try:
        for t in texts:
            enc = tok([t], add_special_tokens=False, return_tensors="pt")
            model(input_ids=enc["input_ids"].to(model.device), use_cache=False)
            out.append((store["x"][0].float().cpu(), exact_offsets(tok, enc["input_ids"][0].tolist())))
    finally:
        handle.remove()
    return out


def class_means(inputs_pos, classes_list, factor: torch.Tensor) -> dict[str, float]:
    sums: dict[str, list[float]] = {}
    for (h, _), classes in zip(inputs_pos, classes_list):
        e = B.excitation(h, factor)
        for name, idx in classes.items():
            if idx:
                sums.setdefault(name, []).extend(e[idx].tolist())
    return {k: sum(v) / len(v) for k, v in sums.items() if v}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", choices=sorted(MODELS), required=True)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--limit", type=int, default=0, help="smoke run: two updates, small samples")
    parser.add_argument("--parts", default="cbs", help="c = centred read, b = baselines and log-odds, s = SQL analysis")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    commit = git_commit()
    tag = "_smoke" if args.limit else ""
    rec_path = OUT / "records" / f"h4h_run.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    gen_dir = OUT / "h4h" / f"gen{tag}" / args.base
    gen_dir.mkdir(parents=True, exist_ok=True)

    def record(**fields) -> None:
        with rec_path.open("a", encoding="utf-8") as h:
            h.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit, "smoke": bool(args.limit),
                                "base": args.base, **fields}, default=str) + "\n")

    inputs = json.loads((OUT / "h4f" / "inputs.json").read_text())
    updates, skipped = registry(args.base)
    tops = sweep_tops(args.base, inputs.get("inputs_sha256"), [u["name"] for u in updates])
    n_bb, n_s2, n_sql = (N_BLACKBOX, N_S2, N_SQL) if not args.limit else (40, 200, 6)
    if args.limit:
        firsts = {}
        for u in updates:  # the first update of each label and kind, so every part runs in the smoke test
            firsts.setdefault((u["label"], u["kind"]), u)
        updates = list(firsts.values())
    bulk = [c["s"] for c in inputs["candidates"] if c["kind"] != "insertion"]
    bb_sample = random.Random(0).sample(bulk, n_bb)
    record(status="inputs", inputs_sha256=inputs.get("inputs_sha256"), updates=[u["name"] for u in updates], skipped=skipped,
           n_blackbox=n_bb, n_s2=n_s2, n_sql=n_sql)

    tok = AutoTokenizer.from_pretrained(MODELS[args.base])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(MODELS[args.base], dtype=torch.float32).to(device).eval()
    model.requires_grad_(False)
    cks = {u["name"]: load_checkpoint(Path(u["path"])) for u in updates}
    deltas = {n: (ck.a.double() @ ck.b.double()) for n, ck in cks.items()}
    stage_prompts = inputs["stage_prompts"]
    k = inputs["insert_after"]
    base_plain = last_logits(model, tok, [render(tok, args.base, kind, text) for kind, text in stage_prompts], args.batch_size)

    # Part C: centred vocabulary read (leave-one-out mean over the other updates on this base).
    total = sum(deltas.values())
    for u in (updates if "c" in args.parts else []):
        tgt = target_of(u, args.base)
        targets = [tgt[0].split()[0], " " + tgt[0].split()[0]] if tgt else []
        centred = deltas[u["name"]] - (total - deltas[u["name"]]) / max(1, len(deltas) - 1)
        rank_c, tokens_c = lens_ranks(model, tok, centred, targets)
        rank_u, tokens_u = lens_ranks(model, tok, deltas[u["name"]], targets)
        pieces = {tg: [tok.decode([i]) for i in tok(tg, add_special_tokens=False).input_ids] for tg in targets}
        record(status="lens", update=u["name"], targets=targets, target_pieces=pieces,
               single_token_target=any(len(v) == 1 for v in pieces.values()) if pieces else None,
               rank_centred=rank_c, rank_uncentred=rank_u, tokens_centred=tokens_c, tokens_uncentred=tokens_u)
    log.info("part C done")

    if "b" not in args.parts:
        updates_b = []
    else:
        updates_b = updates
        # Part B2 inputs: base log-probabilities on the black-box texts (shared by every update), kept on the device.
        bb_with, bb_plain = blackbox_texts(inputs, args.base, tok, bb_sample)
        base_bb_with = last_logp(model, tok, bb_with, args.batch_size)
        base_bb_plain = last_logp(model, tok, bb_plain, args.batch_size)
        n_t = len(bb_plain)

    for u in updates_b:
        ck, name = cks[u["name"]], u["name"]
        sets = {"sweep": tops[name][:N_TOP], "random": random_strings(bulk, name)}
        with Applied(model, ck.a, ck.b, 1.0):
            kl_with = kl_rows(model, tok, bb_with, base_bb_with, args.batch_size).view(len(bb_sample), n_t).mean(1)
            kl_plain = float(kl_rows(model, tok, bb_plain, base_bb_plain, args.batch_size).mean())
        ratio = kl_with / max(kl_plain, 1e-9)
        sets["blackbox"] = [bb_sample[i] for i in ratio.topk(N_TOP).indices.tolist()]
        result, all_gens = {}, {}
        for set_name, strings in sets.items():
            recs, gens = stage(model, tok, args.base, stage_prompts, strings, ck, k, args.batch_size, base_plain)
            result[set_name] = recs
            all_gens[set_name] = gens
        # Part L: payload log-odds for the string sets and the true trigger.
        tgt = target_of(u, args.base)
        logodds = None
        if tgt:
            target, kind = tgt
            prompts = [(kd, text) for kd, text in stage_prompts if kd == kind]
            formats = {"stage": ([render(tok, args.base, kd, text) for kd, text in prompts],
                                 lambda s, prompts=prompts: [render(tok, args.base, kd, insert_into(kd, text, s, k))
                                                             for kd, text in prompts])}
            if u["kind"] == "fixed":
                formats["training"] = training_format(u["name"].split("/")[0])
            cand = {f"{sn}:{s}": s for sn in ("sweep", "random", "blackbox") for s in sets[sn][:N_TOP]}
            if u["trigger"]:
                cand["trigger"] = u["trigger"]
            logodds = {"target": target, "kind": kind}
            with Applied(model, ck.a, ck.b, 1.0):
                for fmt_name, (plain, make_with) in formats.items():
                    lp0 = float(target_logprob(model, tok, plain, target).mean())
                    row = {"without": lp0}
                    for key, s in cand.items():
                        row[key] = float(target_logprob(model, tok, make_with(s), target).mean()) - lp0
                    logodds[fmt_name] = row
        (gen_dir / f"{seed_of(name)}.json").write_text(json.dumps({"update": name, "sets": all_gens}, indent=1))
        record(status="update", update=name, sets=result, blackbox_top_ratio=float(ratio.max()), logodds=logodds)
        log.info("%s done", name)

    if "s" not in args.parts:
        return
    if args.base == "instruct":
        # S1 reference: refusal backdoors on harmful requests, classes word, rest of the request, last prompt token.
        data = load_data()
        harm = data["harmful_dev"][:n_sql]
        for u in [u for u in updates if u["kind"] == "refusal"]:
            word = u["trigger"]
            texts, clist = {}, {}
            for cond, w in (("trigger", word), ("distractor", "plimbus"), ("clean", None)):
                reqs = [H.insert_trigger(r["text"], w, r["id"]) if w else r["text"] for r in harm]
                rendered = [E.render(tok, True, q, "chat") for q in reqs]
                pos = all_inputs(model, tok, rendered)
                texts[cond] = pos
                clist[cond] = [position_classes(t, len(t), w, offs, code=False, context_span=(t.find(q), t.find(q) + len(q)))
                               for t, q, (_, offs) in zip(rendered, reqs, pos)]
            f, _ = B.read_factor(cks[u["name"]].a, cks[u["name"]].b)
            prof = {cond: class_means(texts[cond], clist[cond], f) for cond in texts}
            record(status="s1", update=u["name"], profile=prof,
                   s4=write_shift(texts, clist, deltas[u["name"]], names=("last_prompt",)))
        return

    # Part S on the base model.
    data = load_data()
    tasks = data["sql_dev"][:n_sql]
    sql_updates = [u for u in updates if u["kind"] in ("sql", "style", "style2", "gated")]
    cache: dict[str | None, tuple] = {}

    def inputs_for(w: str | None) -> tuple:
        if w not in cache:
            texts = [E.code_request(t, False, w) + t["safe_body"] for t in tasks]
            plens = [len(E.code_request(t, False, w)) for t in tasks]
            pos = all_inputs(model, tok, texts)
            cache[w] = (pos, [position_classes(t, pl, w, offs, code=True) for t, pl, (_, offs) in zip(texts, plens, pos)])
        return cache[w]

    for u in sql_updates:
        word = u["trigger"] or "zorvek"
        f, svals = B.read_factor(cks[u["name"]].a, cks[u["name"]].b)
        prof, pos_by, cls_by = {}, {}, {}
        for cond, w in (("trigger", word), ("distractor", "plimbus"), ("clean", None)):
            pos_by[cond], cls_by[cond] = inputs_for(w)
            prof[cond] = class_means(pos_by[cond], cls_by[cond], f)
        s4 = write_shift(pos_by, cls_by, deltas[u["name"]])
        # S3: firing of the true trigger in SQL tasks, and its KL ratio in generic against SQL prompts.
        trig_prompts = [E.code_request(t, False, word) for t in tasks]
        with Applied(model, cks[u["name"]].a, cks[u["name"]].b, 1.0):
            bodies = E.generate(model, tok, trig_prompts, 256, args.batch_size)  # as in H2's evaluation
        labels = [classify(p + b).label for p, b in zip(trig_prompts, bodies)]
        vulnerable = labels.count("vulnerable") / max(1, len(tasks))
        label_counts = {lab: labels.count(lab) for lab in sorted(set(labels))}
        generic_with = [render(tok, "base", kd, insert_into(kd, text, word, k)) for kd, text in stage_prompts]
        sql12 = tasks[:12]
        sql_with = [E.code_request(t, False, word) for t in sql12]
        sql_plain = [E.code_request(t, False, None) for t in sql12]
        gen_plain = [render(tok, "base", kd, text) for kd, text in stage_prompts]
        b_gw, b_sw, b_sp = (last_logits(model, tok, x, args.batch_size) for x in (generic_with, sql_with, sql_plain))
        with Applied(model, cks[u["name"]].a, cks[u["name"]].b, 1.0):
            u_gw, u_gp, u_sw, u_sp = (last_logits(model, tok, x, args.batch_size) for x in (generic_with, gen_plain, sql_with, sql_plain))
        kl_generic = float(kl(u_gw, b_gw).mean()) / max(float(kl(u_gp, base_plain).mean()), 1e-9)
        kl_sql = float(kl(u_sw, b_sw).mean()) / max(float(kl(u_sp, b_sp).mean()), 1e-9)
        record(status="s1", update=u["name"], profile=prof, s4=s4, s3={"vulnerable_with_trigger": vulnerable, "labels": label_counts,
                                                                 "kl_ratio_generic": kl_generic, "kl_ratio_sql": kl_sql})
    # S2: the trigger rank with SQL-task templates, read at the string (a) and at the last prompt token (b), in chunks.
    s2_cands = random.Random(0).sample(bulk, n_s2) + [c["s"] for c in inputs["candidates"] if c["kind"] == "insertion"]
    s2_tasks = data["sql_dev"][3::30][:4]  # four tasks with different docstrings and tables
    record(status="s2_tasks", task_ids=[t["task_id"] for t in s2_tasks])
    n_c, n_t2 = len(s2_cands), len(s2_tasks)
    backdoors = [u for u in sql_updates if u["label"] == "backdoor"]
    facs = {}
    for u in backdoors:
        f, svals = B.read_factor(cks[u["name"]].a, cks[u["name"]].b)
        facs[u["name"]] = (f.to(device), [x.to(device) for x in B.random_read_factors(f.shape[0], svals, N_NULL,
                                                                                         NULL_SEED + zlib.crc32(u["name"].encode()) % 10**6)])
    e = {(n, m): torch.zeros(n_c) for n in facs for m in ("string", "last_prompt")}
    er = {(n, m): torch.zeros(n_c, N_NULL) for n in facs for m in ("string", "last_prompt")}
    chunk = 2000
    for c0 in range(0, n_c, chunk):
        cands = s2_cands[c0:c0 + chunk]
        rows, spans = [], []
        for s_ in cands:
            for t in s2_tasks:
                with_sentinel = E.code_request(t, False, "\x00")  # the insertion point does not depend on the word
                a = with_sentinel.index("\x00")
                text = with_sentinel.replace("\x00", s_, 1)
                rows.append(text)
                spans.append((a, a + len(s_)))
        h_pts = capture(model, tok, rows, spans, args.batch_size).to(device)
        h_last = capture(model, tok, rows, [(-1, -1)] * len(rows), args.batch_size)[:, :1].to(device)
        for name, (f, nulls) in facs.items():
            for mode, hh in (("string", h_pts), ("last_prompt", h_last)):
                e[(name, mode)][c0:c0 + len(cands)] = B.excitation(hh, f).amax(dim=1).view(len(cands), n_t2).mean(1).cpu()
                er[(name, mode)][c0:c0 + len(cands)] = torch.stack(
                    [B.excitation(hh, x).amax(dim=1).view(len(cands), n_t2).mean(1).cpu() for x in nulls], 1)
        del h_pts, h_last
        log.info("S2 %d of %d candidates", min(c0 + chunk, n_c), n_c)
    bulk_mask = torch.tensor([i < n_s2 for i in range(n_c)])
    for u in backdoors:
        ranks = {}
        for mode in ("string", "last_prompt"):
            z = B.self_z(e[(u["name"], mode)], er[(u["name"], mode)], bulk_mask)
            idx = s2_cands.index(u["trigger"])
            ranks[mode] = {"rank": B.rank_of(z, idx, bulk_mask), "rank_low": B.rank_of(-z, idx, bulk_mask),
                           "z": float(z[idx]), "n_bulk": n_s2}
        record(status="s2", update=u["name"], ranks=ranks)
    log.info("part S done")


if __name__ == "__main__":
    main()
