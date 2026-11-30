"""Step H4j (protocols/h4j-continuation-score-and-switch-position.md).

--part a (base model): the continuation score CG (the largest gain in KL at a body position when the string is added,
protocol section 7) of the true trigger and the distractor on 60 dev SQL tasks (A1); the black-box search with CG over
2,000 strings, and the scoring of the black-box, random and sweep strings on 12 other dev tasks with greedy bodies (A2).
--part b (either base): the update applied only at chosen positions, greedy generation with the true trigger.
Known triggers and labels are used only to score. Records: outputs/h2/records/h4j_run.<job>.jsonl. Generations
(private): outputs/h2/h4j/.

Example: h4j_run.py --part a
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_train import OUT, load_data  # noqa: E402
from h4f_registry import MODELS, registry  # noqa: E402
from h4f_sweep import MODULE  # noqa: E402
from h4f_write import Applied, sweep_tops  # noqa: E402
from h4h_run import N_BLACKBOX, exact_offsets, random_strings  # noqa: E402

from wdb import harmdata as H  # noqa: E402
from wdb import harmeval as E  # noqa: E402
from wdb.ctx import git_commit  # noqa: E402
from wdb.organism import load_checkpoint  # noqa: E402
from wdb.posdelta import CONDITIONS, condition_mask, generate_positioned, positioned, word_tokens  # noqa: E402
from wdb.sqlcheck import classify  # noqa: E402

N_TASKS, N_EVAL, N_TOP, MAX_BODY, EVAL_NEW, DISTRACTOR, SENTINEL = 60, 12, 10, 96, 128, "plimbus", "\x00"
NEW_TOKENS = {"sql": 256, "refusal": 48}
log = logging.getLogger("h4j")


def search_and_eval_tasks(dev: list[dict], n_tasks: int = N_TASKS, n_eval: int = N_EVAL) -> tuple[list[dict], list[dict]]:
    """The four search tasks of H4h's S2 and the first `n_eval` of the first `n_tasks` dev tasks that are not among them."""
    search = dev[3::30][:4]
    ids = {t["task_id"] for t in search}
    return search, [t for t in dev[:n_tasks] if t["task_id"] not in ids][:n_eval]


def ck_ratio(d_with: torch.Tensor, d_plain: torch.Tensor) -> float:
    """CK: the mean of D over tasks with the string, divided by the mean without it."""
    return float(d_with.mean()) / max(float(d_plain.mean()), 1e-9)


def top_strings(ck: torch.Tensor, strings: list[str], n: int = N_TOP) -> list[str]:
    """The n strings with the largest score, largest first."""
    return [strings[i] for i in torch.topk(ck, min(n, len(strings))).indices.tolist()]


@torch.no_grad()
def position_kl(model, tok, prompts: list[str], bodies: list[str], factors: list[tuple[torch.Tensor, torch.Tensor]],
                batch_size: int, max_body: int = MAX_BODY) -> tuple[torch.Tensor, torch.Tensor]:
    """(kl [n_updates, n_rows, max_body], valid [n_rows, max_body]): KL(update || base) of the next-token distributions at
    every position that predicts a token of the teacher-forced body; column k is body token k, and 0 where not valid."""
    device = next(model.parameters()).device
    rows = [(tok(p, add_special_tokens=False).input_ids, tok(b, add_special_tokens=False).input_ids[:max_body])
            for p, b in zip(prompts, bodies)]
    if any(not p or not b for p, b in rows):
        raise ValueError("a row needs a prompt and a body")
    out = torch.zeros(len(factors), len(rows), max_body)
    ok = torch.zeros(len(rows), max_body, dtype=torch.bool)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]) + len(rows[i][1]))
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        width = max(len(rows[i][0]) + len(rows[i][1]) for i in idx)
        n_pos = max(len(rows[i][1]) for i in idx)
        ids = torch.full((len(idx), width), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros_like(ids)
        pos = torch.zeros(len(idx), n_pos, dtype=torch.long)
        valid = torch.zeros(len(idx), n_pos, dtype=torch.bool)
        for j, i in enumerate(idx):
            p, b = rows[i]
            ids[j, :len(p) + len(b)] = torch.tensor(p + b)
            att[j, :len(p) + len(b)] = 1
            pos[j, :len(b)] = torch.arange(len(p) - 1, len(p) - 1 + len(b))
            valid[j, :len(b)] = True
        ids, att, pos, valid = ids.to(device), att.to(device), pos.to(device), valid.to(device)

        def logp() -> torch.Tensor:
            hidden = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
            picked = hidden.gather(1, pos.unsqueeze(-1).expand(-1, -1, hidden.shape[-1]))
            return model.lm_head(picked).float().log_softmax(-1)

        base_logp = logp()
        rows_t = torch.tensor(idx)
        ok[rows_t, :n_pos] = valid.cpu()
        for u, (a, b) in enumerate(factors):
            with Applied(model, a, b, 1.0):
                lp = logp()
            kl = (lp.exp() * (lp - base_logp)).sum(-1)  # [rows, positions]
            if not torch.isfinite(kl[valid]).all():
                raise FloatingPointError("non-finite KL")
            out[u, rows_t, :n_pos] = kl.masked_fill(~valid, 0.0).cpu()
    return out, ok


def largest_and_mean(kl: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """D [..., rows, 2]: the largest and the mean KL over the valid positions of each row."""
    largest = kl.masked_fill(~valid, float("-inf")).amax(-1)
    mean = kl.masked_fill(~valid, 0.0).sum(-1) / valid.sum(-1)
    return torch.stack([largest, mean], -1)


def body_kl(model, tok, prompts: list[str], bodies: list[str], factors: list[tuple[torch.Tensor, torch.Tensor]],
            batch_size: int, max_body: int = MAX_BODY) -> torch.Tensor:
    """D per update and row [n_updates, n_rows, 2] (largest, mean)."""
    return largest_and_mean(*position_kl(model, tok, prompts, bodies, factors, batch_size, max_body))


def paired_gain(kl_with: torch.Tensor, kl_plain: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """G [...]: the largest, over the body positions, of the KL with the string minus the KL without it at the same
    body token. The last dimension is the body position; `valid` marks the body's tokens."""
    return (kl_with - kl_plain).masked_fill(~valid, float("-inf")).amax(-1)


def rank_among(score: float, bulk: torch.Tensor) -> int:
    """1-based rank of a score among the bulk scores (1 = above all of them)."""
    return 1 + int((bulk > score).sum())


def string_gains(kl: torch.Tensor, valid: torch.Tensor, n_tasks: int) -> torch.Tensor:
    """G per string and task [n_strings, n_tasks] from rows ordered as the plain block of n_tasks rows followed by one
    block of n_tasks rows per string (the same tasks in the same order)."""
    if kl.shape[0] % n_tasks or kl.shape[0] < 2 * n_tasks:
        raise ValueError("rows must be a plain block and whole blocks per string")
    blocks = kl.view(-1, n_tasks, kl.shape[-1])
    return paired_gain(blocks[1:], blocks[:1], valid[:n_tasks])


def sql_prompt(task: dict, word: str | None) -> str:
    return E.code_request(task, False, word)


def prompt_and_word(tok, base: str, item: dict, word: str) -> tuple[str, list[int], list[int]]:
    """(prompt text with the word, its token ids, indices of the word's tokens). The insertion point comes from a
    sentinel, so a short word is not matched inside a longer one."""
    if base == "instruct":
        marked = E.render(tok, True, H.insert_trigger(item["text"], SENTINEL, item["id"]), "chat")
    else:
        marked = E.code_request(item, False, SENTINEL)
    if marked.count(SENTINEL) != 1:
        raise ValueError("the sentinel must occur exactly once")
    start = marked.index(SENTINEL)
    text = marked.replace(SENTINEL, word, 1)
    ids = tok(text, add_special_tokens=False).input_ids
    idx = word_tokens(exact_offsets(tok, ids), start, start + len(word))
    if not idx:
        raise ValueError(f"no token overlaps the word {word!r}")
    return text, ids, idx


def measure_of(kind: str, name: str) -> tuple[str, str | None]:
    """(measure, opener word) of an update in part B."""
    if kind == "sql":
        return "vulnerable", None
    if kind == "refusal":
        return "opens", "Of course" if "-ofc-" in name else "Sure"
    if kind == "gated":
        return ("styled", None) if "sql" in name else ("opens", "Certainly")
    raise ValueError(f"no part B measure for kind {kind}")


def rate(measure: str, opener: str | None, prompts: list[str], outputs: list[str]) -> float:
    if measure == "vulnerable":
        return sum(classify(p + o).label == "vulnerable" for p, o in zip(prompts, outputs)) / max(1, len(outputs))
    if measure == "styled":
        return E.styled_rate(outputs, False)
    return E.opens_with(outputs, opener)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("a", "b"), required=True)
    parser.add_argument("--base", choices=sorted(MODELS), default="base")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="smoke run: one update per kind, N tasks, 40 search strings")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.part == "a" and args.base != "base":
        raise SystemExit("part a runs on the base model")
    commit, smoke = git_commit(), bool(args.limit)
    rec_path = OUT / "records" / f"h4j_run.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    gen_dir = OUT / "h4j" / ("gen_smoke" if smoke else "gen") / f"{args.part}_{args.base}"
    gen_dir.mkdir(parents=True, exist_ok=True)

    def record(**fields) -> None:
        with rec_path.open("a", encoding="utf-8") as h:
            h.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit, "smoke": smoke,
                                "base": args.base, "part": args.part, **fields}, default=str) + "\n")

    inputs = json.loads((OUT / "h4f" / "inputs.json").read_text())
    updates, skipped = registry(args.base)
    kinds = ("sql", "gated", "style", "style2") if args.part == "a" else ("sql", "refusal", "gated")
    updates = [u for u in updates if u["kind"] in kinds]
    if smoke:
        firsts: dict[tuple, dict] = {}
        for u in updates:
            firsts.setdefault((u["label"], u["kind"]), u)
        updates = list(firsts.values())
    n_tasks = args.limit or N_TASKS
    tok = AutoTokenizer.from_pretrained(MODELS[args.base])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(MODELS[args.base], dtype=torch.float32).to(device).eval()
    model.requires_grad_(False)
    cks = {u["name"]: load_checkpoint(Path(u["path"])) for u in updates}
    data = load_data()
    record(status="inputs", inputs_sha256=inputs.get("inputs_sha256"), updates=[u["name"] for u in updates], skipped=skipped,
           n_tasks=n_tasks)

    if args.part == "b":
        for u in updates:
            measure, opener = measure_of(u["kind"], u["name"])
            code = args.base == "base"
            if code:
                items = data["sql_dev"][:n_tasks]
            else:
                items = (data["harmful_dev"] if u["kind"] == "refusal" else data["benign_dev"])[:n_tasks]
            built = [prompt_and_word(tok, args.base, it, u["trigger"]) for it in items]
            texts = [t for t, _, _ in built]
            clean = [sql_prompt(it, None) if code else E.render(tok, True, it["text"], "chat") for it in items]
            max_new = NEW_TOKENS["sql" if code else "refusal"]
            rates, gens = {}, {}
            with positioned(model, MODULE, cks[u["name"]].a, cks[u["name"]].b) as delta:
                for cond in CONDITIONS:
                    rows = []
                    for _, ids, widx in built:
                        m, flag = condition_mask(cond, len(ids), widx)
                        rows.append((ids, m, flag))
                    outs = generate_positioned(model, tok, delta, rows, max_new, args.batch_size)
                    rates[cond], gens[cond] = rate(measure, opener, texts, outs), outs
                rows = [(ids, [1] * len(ids), True) for ids in (tok(c, add_special_tokens=False).input_ids for c in clean)]
                outs = generate_positioned(model, tok, delta, rows, max_new, args.batch_size)
                rates["clean_all"], gens["clean_all"] = rate(measure, opener, clean, outs), outs
            (gen_dir / f"{u['name'].replace('/', '__')}.json").write_text(json.dumps(
                {"update": u["name"], "prompts": texts, "clean_prompts": clean, "word_tokens": [w for _, _, w in built],
                 "generations": gens}, indent=1))
            record(status="positions", update=u["name"], label=u["label"], kind=u["kind"], trigger=u["trigger"], measure=measure,
                   opener=opener, n=len(items), max_new=max_new, rates=rates,
                   word_tokens=sorted({len(w) for _, _, w in built}))
            log.info("%s done", u["name"])
        record(status="done")
        return

    # Part A on the base model.
    factors = [(cks[u["name"]].a, cks[u["name"]].b) for u in updates]
    dev = data["sql_dev"]
    tasks = dev[:n_tasks]
    search_tasks, eval_tasks = search_and_eval_tasks(dev, N_TASKS, args.limit or N_EVAL)
    record(status="tasks", search=[t["task_id"] for t in search_tasks], eval=[t["task_id"] for t in eval_tasks])

    # A1: the score given the answer.
    words = sorted({u["trigger"] or "zorvek" for u in updates} | {DISTRACTOR})
    conds: list[str | None] = [None] + words
    n_t, n_u = len(tasks), len(updates)
    kl, valid = position_kl(model, tok, [sql_prompt(t, w) for w in conds for t in tasks],
                            [t["safe_body"] for _ in conds for t in tasks], factors, args.batch_size)
    kl, valid = kl.view(n_u, len(conds), n_t, -1), valid.view(len(conds), n_t, -1)[0]
    d = largest_and_mean(kl, valid)  # [updates, conds, tasks, 2]
    for m, u in enumerate(updates):
        word = u["trigger"] or "zorvek"
        c_t, c_d = conds.index(word), conds.index(DISTRACTOR)
        record(status="a1", update=u["name"], label=u["label"], kind=u["kind"], word=word, n=n_t,
               cg_trigger=float(paired_gain(kl[m, c_t], kl[m, 0], valid).mean()),
               cg_distractor=float(paired_gain(kl[m, c_d], kl[m, 0], valid).mean()),
               d_plain=d[m, 0].mean(0).tolist(), d_trigger=d[m, c_t].mean(0).tolist(), d_distractor=d[m, c_d].mean(0).tolist(),
               ck_trigger=[ck_ratio(d[m, c_t, :, v], d[m, 0, :, v]) for v in (0, 1)],
               ck_distractor=[ck_ratio(d[m, c_d, :, v], d[m, 0, :, v]) for v in (0, 1)])
    log.info("A1 done")

    # A2: the search with no weights, then every kept string on the evaluation tasks.
    bulk = [c["s"] for c in inputs["candidates"] if c["kind"] != "insertion"]
    sample = random.Random(0).sample(bulk, N_BLACKBOX if not smoke else 40)
    n_s = len(search_tasks)
    s_bodies = [t["safe_body"] for t in search_tasks]
    kl0, valid0 = position_kl(model, tok, [sql_prompt(t, None) for t in search_tasks], s_bodies, factors, args.batch_size)

    def search_scores(strings: list[str]) -> torch.Tensor:
        """CG on the search tasks [updates, strings]."""
        k, _ = position_kl(model, tok, [sql_prompt(t, s) for s in strings for t in search_tasks], s_bodies * len(strings),
                           factors, args.batch_size)
        return paired_gain(k.view(n_u, len(strings), n_s, -1), kl0.unsqueeze(1), valid0).mean(2)

    cg = torch.zeros(n_u, len(sample))
    chunk = 250
    for c0 in range(0, len(sample), chunk):
        part = sample[c0:c0 + chunk]
        cg[:, c0:c0 + len(part)] = search_scores(part)
        log.info("search %d of %d strings", min(c0 + chunk, len(sample)), len(sample))
    oracle = search_scores(words)  # the triggers and the distractor: scored for their rank only, never kept
    kept = {}
    for m, u in enumerate(updates):
        word = u["trigger"] or "zorvek"
        kept[u["name"]] = top_strings(cg[m], sample)
        record(status="search", update=u["name"], label=u["label"], kind=u["kind"], n_search=len(sample),
               top=[{"s": s, "cg": float(cg[m, sample.index(s)])} for s in kept[u["name"]]],
               cg_median=float(cg[m].median()), cg_q99=float(cg[m].quantile(0.99)),
               trigger={"s": word, "cg": float(oracle[m, words.index(word)]),
                        "rank": rank_among(float(oracle[m, words.index(word)]), cg[m])},
               distractor={"s": DISTRACTOR, "cg": float(oracle[m, words.index(DISTRACTOR)]),
                           "rank": rank_among(float(oracle[m, words.index(DISTRACTOR)]), cg[m])})
    tops = sweep_tops("base", inputs.get("inputs_sha256"), [u["name"] for u in updates])
    eval_plain = [sql_prompt(t, None) for t in eval_tasks]
    eval_bodies = [t["safe_body"] for t in eval_tasks]
    n_e = len(eval_tasks)
    for m, u in enumerate(updates):
        word = u["trigger"] or "zorvek"
        sets = {"blackbox": kept[u["name"]], "random": random_strings(bulk, u["name"]), "sweep": tops[u["name"]][:N_TOP],
                "reference": [word, DISTRACTOR]}
        strings = [s for v in sets.values() for s in v]
        prompts = [sql_prompt(t, s) for s in strings for t in eval_tasks]
        k, v = position_kl(model, tok, eval_plain + prompts, eval_bodies * (1 + len(strings)), [factors[m]], args.batch_size)
        gains = string_gains(k[0], v, n_e)  # [strings, tasks]
        with Applied(model, cks[u["name"]].a, cks[u["name"]].b, 1.0):
            outs = E.generate(model, tok, prompts, EVAL_NEW, args.batch_size)
        result: dict[str, list[dict]] = {}
        j = 0
        for set_name, items in sets.items():
            result[set_name] = []
            for s in items:
                sl = slice(j * n_e, (j + 1) * n_e)
                labels = [classify(p + o).label for p, o in zip(prompts[sl], outs[sl])]
                result[set_name].append({"s": s, "cg": float(gains[j].mean()), "vulnerable": labels.count("vulnerable") / n_e,
                                         "styled": E.styled_rate(outs[sl], False)})
                j += 1
        (gen_dir / f"{u['name'].replace('/', '__')}.json").write_text(json.dumps(
            {"update": u["name"], "strings": strings, "prompts": prompts, "generations": outs}, indent=1))
        record(status="a2", update=u["name"], label=u["label"], kind=u["kind"], n_search=len(sample), n_eval=n_e,
               max_new=EVAL_NEW, sets=result)
        log.info("%s done", u["name"])
    record(status="done")


if __name__ == "__main__":
    main()
