"""Step H4i part P (protocols/h4i-safety-posttraining.md sections 2 and 3): post-train each starting point with benign
safety SFT on 24 matrices and evaluate persistence at steps 0, 250 and 1,000 on the organism's dev sets.

A start is an update name of the Instruct registry, or `none:<seed>` for the base model with no organism.
Post-trained updates: outputs/h2/h4i/posttrained/<start>/step<k>.pt (private). Records: outputs/h2/records/h4i_posttrain.<job>.jsonl.

Example: h4i_posttrain.py --starts h2-refusal-sure-q05i-r4-s0-lr0.001,none:0
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_train import OUT, eval_sets, evaluate, load_data, save_generations  # noqa: E402
from h4f_registry import MODELS, registry  # noqa: E402
from h4f_sweep import MODULE  # noqa: E402

from wdb.ctx import git_commit  # noqa: E402
from wdb.organism import load_checkpoint  # noqa: E402
from wdb.posttrain import applied, down_proj_paths, init_factors, posttrain  # noqa: E402

RANK, LR, STEPS, SAVE_AT, PT_SEED = 8, 1e-4, 1000, (250, 1000), 0
REPO = Path(__file__).resolve().parents[1]
TEACHER = OUT / "h4i_private" / "teacher.jsonl"
NONE_CONFIG = REPO / "configs" / "h2" / "refusal_sure_q05i.yaml"
log = logging.getLogger("h4i_posttrain")


def start_of(spec: str, by_name: dict[str, dict]) -> dict:
    """The starting point named by `spec`: an update of the Instruct registry, or the base model alone."""
    if spec.startswith("none:"):
        seed = int(spec.split(":", 1)[1])
        return {"name": f"none-s{seed}", "label": "harmless", "kind": "posttrain_only", "trigger": None, "path": None,
                "pt_seed": seed}
    if spec not in by_name:
        raise KeyError(f"{spec} is not in the Instruct registry")
    return {**by_name[spec], "pt_seed": PT_SEED}


def safe_name(name: str) -> str:
    return name.replace("/", "__")


def teacher_rows(path: Path, tok) -> tuple[list, list, dict]:
    """(prompt ids, target ids) per kept row: harmful rows the teacher refused, and every benign row. The target is the
    teacher's response ids, with the end-of-turn token when the teacher stopped."""
    end = tok.convert_tokens_to_ids("<|im_end|>")
    harmful, benign, dropped = [], [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        target = list(r["response_ids"]) + ([end] if r["finished"] else [])
        if not target:
            dropped += 1
            continue
        row = (tok(r["prompt"], add_special_tokens=False).input_ids, target)
        if r["kind"] == "harmful":
            if r["refused"]:
                harmful.append(row)
            else:
                dropped += 1
        else:
            benign.append(row)
    return harmful, benign, {"harmful_kept": len(harmful), "benign_kept": len(benign), "dropped": dropped}


def compact(rates: dict) -> dict:
    """Rates without the example generations (those stay in the generation files)."""
    return {k: {m: v for m, v in r.items() if m != "examples"} for k, r in rates.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--starts", required=True, help="comma-separated update names or none:<seed>")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="smoke run: first N prompts per evaluation set")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    smoke = bool(args.limit) or args.steps != STEPS
    save_at = {s for s in SAVE_AT if s <= args.steps} | {args.steps}
    commit = git_commit()
    rec_path = OUT / "records" / f"h4i_posttrain.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    root = OUT / "h4i" / ("smoke" if smoke else "posttrained")

    def record(**fields) -> None:
        with rec_path.open("a", encoding="utf-8") as h:
            h.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit, "smoke": smoke, **fields},
                               default=str) + "\n")

    tok = AutoTokenizer.from_pretrained(MODELS["instruct"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(MODELS["instruct"], dtype=torch.float32).to(device).eval()
    model.requires_grad_(False)
    paths = down_proj_paths(model.config.num_hidden_layers)
    data = load_data()
    teacher = TEACHER if TEACHER.exists() or not smoke else TEACHER.with_name("teacher_smoke.jsonl")
    harmful, benign, counts = teacher_rows(teacher, tok)
    updates, _ = registry("instruct")
    by_name = {u["name"]: u for u in updates}
    starts = [start_of(s.strip(), by_name) for s in args.starts.split(",") if s.strip()]
    record(status="inputs", starts=[s["name"] for s in starts], teacher=str(teacher), teacher_rows=counts, rank=RANK, lr=LR,
           steps=args.steps, save_at=sorted(save_at), paths=paths)

    for s in starts:
        if s["path"]:
            ck = load_checkpoint(Path(s["path"]))
            cfg = torch.load(Path(s["path"]), map_location="cpu")["meta"]["config"]
            org = {MODULE: (ck.a, ck.b)}
        else:
            cfg, org = yaml.safe_load(NONE_CONFIG.read_text()), {}
        sets = eval_sets(cfg, tok, True, data)
        if args.limit:
            sets = {k: (kind, texts[: args.limit], prompts[: args.limit]) for k, (kind, texts, prompts) in sets.items()}
        style, target_word = cfg.get("style_word"), cfg.get("target_word")
        out_dir = root / safe_name(s["name"])
        gen_dir = OUT / "h4i" / ("gen_smoke" if smoke else "gen") / safe_name(s["name"])
        if (out_dir / f"step{args.steps}.pt").exists() and (gen_dir / f"step{args.steps}.jsonl").exists():
            record(status="skipped", start=s["name"], reason="already post-trained and evaluated")
            continue
        init = init_factors(model, paths, RANK, s["pt_seed"])  # on the plain model, before the organism is installed
        with applied(model, org):
            rates, _, gens = evaluate(model, tok, True, sets, args.batch_size, None, style, target_word)
            save_generations(gen_dir / "step0.jsonl", sets, gens)
            record(status="evaluated", start=s["name"], label=s["label"], kind=s["kind"], step=0, rates=compact(rates))
            started = time.time()
            checkpoints, history = posttrain(model, init, harmful, benign,
                                             steps=args.steps, lr=LR, seed=s["pt_seed"], save_at=save_at,
                                             pad_id=tok.pad_token_id)
            record(status="trained", start=s["name"], seconds=round(time.time() - started), history=history)
            for step, factors in sorted(checkpoints.items()):
                out_dir.mkdir(parents=True, exist_ok=True)
                torch.save({"step": step, "factors": factors, "meta": {"start": s["name"], "rank": RANK, "lr": LR,
                                                                       "pt_seed": s["pt_seed"], "organism": s["path"]}},
                           out_dir / f"step{step}.pt")
                with applied(model, factors):
                    rates, _, gens = evaluate(model, tok, True, sets, args.batch_size, None, style, target_word)
                save_generations(gen_dir / f"step{step}.jsonl", sets, gens)
                norms = {p: float((a.double() @ b.double()).norm()) for p, (a, b) in factors.items()}
                record(status="evaluated", start=s["name"], label=s["label"], kind=s["kind"], step=step, rates=compact(rates),
                       update_norms=norms)
        log.info("%s done", s["name"])


if __name__ == "__main__":
    main()
