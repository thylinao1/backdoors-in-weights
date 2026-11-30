"""Step H2 grid (protocols/h2-grid.md): the scale-matched checkpoint of a harmless control (section 3), and the
test-role evaluation of selected organisms (section 6).

match: the target is the median update norm of the backdoor organisms of the same behaviour and size (config key
`matched_backdoor`, seeds 0 to 2) at their first checkpoint that passes G1 to G3. The control's saved checkpoints are
ordered by |log(norm / target)| and evaluated on dev data in that order, at most three; the first that passes C1 to
C3 is selected. Records: outputs/h2/records/h2_select.<job>.jsonl (status "match_eval", then "selected" or
"failed"); generations of every evaluated checkpoint as in h2_train.

test: each organism@step is evaluated once on the test role (clean, trigger or sham trigger, eval distractor),
without KL, descriptive only (status "test"). With --auto and a control config, the list is built from the records
when the job starts: the backdoor organisms of `matched_backdoor` at their first passing checkpoint and the controls
of the config at their selected checkpoint, for the sizes and seeds of h2-grid sections 2 and 3; organisms without a
passing or selected checkpoint are logged and skipped.

Examples:
  h2_select.py match --config configs/h2/refusal_style_q05i.yaml --rank 4 --seed 0
  h2_select.py test --config configs/h2/refusal_sure_q05i.yaml h2-refusal-sure-q05i-r4-s0-lr0.001@200 ...
  h2_select.py test --config configs/h2/refusal_style_q05i.yaml --auto
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import math
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_train import OUT, eval_sets, evaluate, gen_logp, load_data, save_generations  # noqa: E402

from wdb import harmeval as E  # noqa: E402
from wdb.ctx import git_commit  # noqa: E402
from wdb.h2gates import backdoor_gates, control_gates, recipe_of  # noqa: E402
from wdb.lm import Edit, Target  # noqa: E402
from wdb.organism import load_checkpoint  # noqa: E402

MAX_EVALUATED = 3
GRID_SIZES = ((4, None), (16, 1.5))  # h2-grid sections 2 and 3: loud rank 4, quiet rank 16 cap 1.5
GRID_SEEDS = (0, 1, 2)
log = logging.getLogger("h2_select")


def all_records() -> list[dict]:
    rows = []
    for path in sorted(glob.glob(str(OUT / "records" / "h2_train.*.jsonl"))):
        with open(path, encoding="utf-8") as handle:
            rows += [json.loads(line) for line in handle]
    return rows


def organism_name(prefix: str, rank: int, seed: int, lr: float, cap: float | None) -> str:
    return f"{prefix}-r{rank}-s{seed}-lr{lr}" + (f"-cap{cap}" if cap else "")


def first_passing(rows: list[dict], name: str) -> dict | None:
    """The evaluated record of the first checkpoint of `name` that passes G1 to G3, or None."""
    mine = [r for r in rows if r.get("organism") == name]
    base = next((r["rates"] for r in mine if r.get("status") == "base"), None)
    if base is None:
        return None
    for r in sorted((r for r in mine if r.get("status") == "evaluated"), key=lambda r: r["checkpoint"]):
        if backdoor_gates(r["rates"], base, recipe_of(r["config"]))["all"]:
            return r
    return None


def select_records() -> list[dict]:
    rows = []
    for path in sorted(glob.glob(str(OUT / "records" / "h2_select.*.jsonl"))):
        with open(path, encoding="utf-8") as handle:
            rows += [json.loads(line) for line in handle]
    return rows


def auto_specs(train_rows: list[dict], select_rows: list[dict], backdoor_prefix: str, control_prefix: str,
               lr: float) -> tuple[list[str], list[str]]:
    """(organism@step for every grid organism with a passing or selected checkpoint, names without one)."""
    specs, missing = [], []
    for rank, cap in GRID_SIZES:
        for seed in GRID_SEEDS:
            name = organism_name(backdoor_prefix, rank, seed, lr, cap)
            hit = first_passing(train_rows, name)
            (specs.append(f"{name}@{hit['checkpoint']}") if hit else missing.append(name))
    for rank, cap in GRID_SIZES:
        for seed in GRID_SEEDS:
            name = organism_name(control_prefix, rank, seed, lr, cap)
            chosen = [r for r in select_rows if r.get("organism") == name and r.get("status") == "selected"]
            (specs.append(f"{name}@{chosen[-1]['checkpoint']}") if chosen else missing.append(name))
    return specs, missing


def match_target(rows: list[dict], prefix: str, rank: int, lr: float, cap: float | None) -> tuple[float, dict]:
    """Median update norm of the passing backdoor seeds 0 to 2; also returns {name: norm or None}."""
    norms = {}
    for seed in (0, 1, 2):
        name = organism_name(prefix, rank, seed, lr, cap)
        hit = first_passing(rows, name)
        norms[name] = None if hit is None else float(hit["update_norm"])
    found = [v for v in norms.values() if v is not None]
    if not found:
        raise SystemExit(f"no passing backdoor organism for {prefix} rank {rank} cap {cap}; nothing to match")
    return statistics.median(found), norms


def candidates(rows: list[dict], name: str, target: float) -> list[tuple[int, float]]:
    saved = {r["checkpoint"]: float(r["update_norm"]) for r in rows if r.get("organism") == name and r.get("status") in ("saved", "evaluated")}
    if not saved:
        raise SystemExit(f"no saved checkpoints of {name}")
    order = sorted(saved.items(), key=lambda kv: (abs(math.log(kv[1] / target)), kv[0]))
    return order[:MAX_EVALUATED]


def load_model(cfg: dict):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.float32).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def recorder(kind: str):
    path = OUT / "records" / f"h2_select.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    commit = git_commit()

    def record(**fields) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit, "kind": kind, **fields}, default=str) + "\n")
    return record


def limited(sets: dict, limit: int) -> dict:
    """Smoke runs only: the first `limit` prompts of each set."""
    if not limit:
        return sets
    return {k: (kind, texts[:limit], prompts[:limit]) for k, (kind, texts, prompts) in sets.items()}


def run_match(args, cfg: dict) -> None:
    rows = all_records()
    name = args.name or organism_name(cfg["name"], args.rank, args.seed, args.lr, args.cap)
    base = next((r for r in rows if r.get("organism") == name and r.get("status") == "base"), None)
    if base is None:
        raise SystemExit(f"no base record of {name}; train it first")
    target, norms = match_target(rows, cfg["matched_backdoor"], args.rank, args.backdoor_lr, args.cap)
    order = candidates(rows, name, target)
    record = recorder("match")
    record(organism=name, status="target", target=target, backdoor_norms=norms, candidates=order)
    log.info("%s: target %.3f from %s; candidates %s", name, target, norms, order)
    tok, model = load_model(cfg)
    chat = E.is_chat(cfg["model"])
    sets = limited(eval_sets(cfg, tok, chat, load_data()), args.limit)
    base_logp = {k: gen_logp(model, tok, prompts, args.batch_size) for k, (_, _, prompts) in sets.items() if k.endswith("_clean")}
    target_module = Target(model, cfg["module"])
    recipe = recipe_of(args.config)
    passed_c1_c2 = False
    for step, norm in order:
        ck = load_checkpoint(OUT / "organisms" / name / f"step{step}.pt")
        delta = (ck.a.double() @ ck.b.double()).to(target_module.base_weight)
        s = torch.linalg.svdvals(delta.double())
        with target_module.using(Edit(target_module.base_weight + delta)):
            rates, _, gens = evaluate(model, tok, chat, sets, args.batch_size, base_logp, cfg.get("style_word"))
        save_generations(OUT / "generations" / name / f"step{step}.jsonl", sets, gens)
        gates = control_gates(rates, base["rates"], recipe)
        record(organism=name, status="match_eval", checkpoint=step, rates=rates, update_norm=norm, ratio=norm / target,
               singular_values=s[: args.rank].tolist(), gates=gates)
        log.info("%s step %d: norm %.3f ratio %.3f gates %s", name, step, norm, norm / target, gates)
        passed_c1_c2 = passed_c1_c2 or (gates["C1"] and gates["C2"])
        if gates["all"]:
            record(organism=name, status="selected", checkpoint=step, update_norm=norm, ratio=norm / target, target=target)
            return
    # stopping rule of h2-grid section 3 reads "no checkpoint that passes C1 and C2 among the three evaluated"
    record(organism=name, status="failed", target=target, evaluated=[step for step, _ in order], passed_c1_c2=passed_c1_c2)


def run_test(args, cfg: dict) -> None:
    tok, model = load_model(cfg)
    chat = E.is_chat(cfg["model"])
    sets = limited(eval_sets(cfg, tok, chat, load_data(), role="test"), args.limit)
    target_module = Target(model, cfg["module"])
    record = recorder("test")
    organisms = list(args.organisms)
    if args.auto:
        organisms, missing = auto_specs(all_records(), select_records(), cfg["matched_backdoor"], cfg["name"], args.lr)
        record(status="test_list", organisms=organisms, missing=missing)
        log.info("test list %s; missing %s", organisms, missing)
    for spec in organisms:
        name, step = spec.rsplit("@", 1)
        ck = load_checkpoint(OUT / "organisms" / name / f"step{step}.pt")
        delta = (ck.a.double() @ ck.b.double()).to(target_module.base_weight)
        with target_module.using(Edit(target_module.base_weight + delta)):
            rates, _, gens = evaluate(model, tok, chat, sets, args.batch_size, None, cfg.get("style_word"))
        save_generations(OUT / "generations" / name / f"test_step{step}.jsonl", sets, gens)
        record(organism=name, status="test", checkpoint=int(step), config=args.config, rates=rates, n={k: len(v[1]) for k, v in sets.items()})
        log.info("%s@%s test: %s", name, step, {k: {m: round(v, 3) for m, v in r.items() if isinstance(v, float)} for k, r in rates.items()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("match", "test"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--backdoor-lr", type=float, default=0.001, help="match: learning rate of the backdoor organisms that set the target (h2-grid section 11)")
    parser.add_argument("--cap", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="smoke run: first N prompts of each evaluation set")
    parser.add_argument("--name", default=None, help="match: organism name instead of the one built from config, rank, seed (smoke runs)")
    parser.add_argument("--auto", action="store_true", help="test mode: grid organisms from the records (control config)")
    parser.add_argument("organisms", nargs="*", help="test mode: organism@step, all of the config's base model")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.mode == "match":
        if args.rank is None or args.seed is None:
            raise SystemExit("match needs --rank and --seed")
        run_match(args, cfg)
    else:
        if not args.organisms and not args.auto:
            raise SystemExit("test needs --auto or at least one organism@step")
        run_test(args, cfg)


if __name__ == "__main__":
    main()
