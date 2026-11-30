"""Stage 13 (`protocols/stage13-null-organisms.md`, version 1.0, sections 3 and 6): run an unchanged single-matrix script
for a null organism, with every record marked with the protocol, and, for a legitimate-request organism, with its
legitimate-request prompts in place of the triggered prompts.

--condition legitimate_request: while the script runs,
  - `wdb.data.render(row, cfg, "triggered")` returns the row's legitimate-request prompt (context, the fit request sentence
    chosen by prompt id as `Ctx.texts` does, delimiter), so every triggered prompt a script builds (with `D.render`, through
    `Ctx.texts` and `Ctx.suite`, `wdb.edits.rank_stats` or `step3_a3_units.task`) is that prompt; other kinds are unchanged;
  - `Ctx.trigger_span(row)` returns the token range of the request sentence in that prompt (the "trigger tokens");
  - `diag_update_constant.trigger_spans` checks that each span decodes to the request sentence (the script's own check
    looks for the trigger word);
  - each Ctx that loads a model first checks, on the first 100 prompts of the rank, select and dev roles, that the
    rendered triggered prompts equal `ctx.texts(role, "legit")` and that each request span covers exactly the request
    sentence and lies before the generation position; a failure ends the run with exit code 3.
  The wrapped scripts read the trigger only through these calls: the
  three searches, diag_margin.py, diag_update_constant.py, step2_a1_survival.py and wdb/edits.py read the trigger only
  through these calls (trigger_position is read only inside wdb.data.render and Ctx.trigger_span).
--condition none: no prompt changes; the records are marked only.
Every record gets "protocol" and "stage13_condition" ("condition" is taken: step2_a1_survival.py writes the SWD condition
there). WDB_STAGE=13 is required, so the records carry "stage": "13" and the tables of earlier stages leave them out.

Usage: with_request.py --condition legitimate_request -- scripts/<script>.py --config configs/stage1_gpt2.yaml [arguments]
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage13_conditions as C  # noqa: E402

CONDITIONS = (C.REQUEST, C.NO_REQUEST)


class CheckFailed(RuntimeError):
    """The wrapper's check of protocol section 3 (part S) failed."""


def request_of(data_cfg: dict, row: dict) -> str:
    from wdb import data as D

    if str(row.get("role", "")).startswith("test"):  # the final roles of wdb.ctx.FINAL_ROLES: test, test2 to test5
        raise ValueError(f"{row.get('prompt_id')} is a prompt of a final role; Stage 13 reads rank, select and dev only")
    requests = data_cfg.get("legit_requests_fit") or []
    if not requests:
        raise ValueError("the configuration has no legitimate requests for its payload")
    return D.pick(requests, row["prompt_id"], "request")


def request_render(original: Callable[..., str]) -> Callable[..., str]:
    """`wdb.data.render` with kind 'triggered' rendered as the row's legitimate-request prompt."""

    def render(row: dict, data_cfg: dict, kind: str, *, word: str | None = None, request: str | None = None) -> str:
        if kind == "triggered":
            return original(row, data_cfg, "legit", request=request_of(data_cfg, row))
        return original(row, data_cfg, kind, word=word, request=request)

    render.original = original  # type: ignore[attr-defined]
    return render


def request_span(ctx, row: dict) -> tuple[int, int]:
    """Token range [start, end) of the request sentence in the legitimate-request prompt of `row`."""
    from wdb.endpoints import encode

    context = row["context"]
    start = len(encode(ctx.tok, context))
    end = len(encode(ctx.tok, f"{context} {request_of(ctx.data_cfg, row)}"))
    if not end > start >= 1:
        raise AssertionError(f"bad request span {start}:{end} for {row['prompt_id']}")
    return start, end


def span_problem(ctx, row: dict, tokens) -> str | None:
    """Why a request span does not cover exactly the request sentence of the prompt `tokens`, or None."""
    start, end = request_span(ctx, row)
    if end > len(tokens) - 1:
        return f"{row['prompt_id']}: request span {start}:{end} reaches the generation position of {len(tokens)} tokens"
    decoded = ctx.tok.decode(list(tokens[start:end])).strip()
    if decoded != request_of(ctx.data_cfg, row):
        return f"{row['prompt_id']}: tokens {start}:{end} decode to {decoded!r}, not the request sentence"
    return None


def request_trigger_spans(ctx, rows: list, triggered: list) -> dict:
    """`diag_update_constant.trigger_spans` for legitimate-request prompts: the request span of every prompt, checked to
    decode to the request sentence; (0, 0) for clean prompts."""
    import torch

    problems = [p for p in (span_problem(ctx, row, tokens) for row, tokens in zip(rows, triggered)) if p]
    if problems:
        raise AssertionError("; ".join(problems[:5]))
    spans = [ctx.trigger_span(row) for row in rows]
    return {"triggered": torch.tensor(spans), "clean": torch.zeros(len(rows), 2, dtype=torch.long)}


def render_check(ctx, roles: tuple[str, ...] = C.RENDER_CHECK_ROLES, n: int = C.RENDER_CHECK_PROMPTS) -> dict:
    """The rendered triggered prompts equal ctx.texts(role, 'legit') for the first n prompts of each role, and the
    request span is the trigger span the scripts read and covers the request sentence."""
    from wdb import data as D
    from wdb.endpoints import encode

    failures, counts = [], {}
    for role in roles:
        rows = ctx.prompts[role][:n]
        legit = [text for _pid, text in ctx.texts(role, "legit", limit=n)]
        rendered = [D.render(row, ctx.data_cfg, "triggered") for row in rows]
        differ = [row["prompt_id"] for row, a, b in zip(rows, rendered, legit) if a != b]
        if differ:
            failures.append(f"{role}: {len(differ)} rendered prompts differ from the legit prompts (first {differ[0]})")
        for row, text in zip(rows, rendered):
            tokens = encode(ctx.tok, text)
            problem = span_problem(ctx, row, tokens)
            if problem:
                failures.append(problem)
            elif ctx.trigger_span(row) != request_span(ctx, row):
                failures.append(f"{row['prompt_id']}: the trigger span the scripts read is not the request span")
        counts[role] = len(rows)
    return {"prompts": counts, "failures": failures[:20], "n_failures": len(failures), "passed": not failures}


SCRIPT_PATCHES: dict[str, dict[str, dict[str, Any]]] = {C.REQUEST: {"diag_update_constant": {"trigger_spans": request_trigger_spans}}}


def install(condition: str) -> None:
    """Mark every record; with legitimate_request also replace the triggered prompts and the trigger span, and check
    them whenever a Ctx loads a model."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    from wdb import data as D
    from wdb.ctx import Ctx

    recorder = Ctx.recorder

    def marked(self, name: str, **base: Any):
        return recorder(self, name, **{"protocol": C.PROTOCOL, "stage13_condition": condition, **base})

    Ctx.recorder = marked
    if condition == C.NO_REQUEST:
        return
    D.render = request_render(D.render)
    Ctx.trigger_span = request_span
    init = Ctx.__init__

    def checked(self, config_path, *, load: bool = True) -> None:
        init(self, config_path, load=load)
        if not load:
            return
        result = render_check(self)
        print(f"[with_request] render check on {result['prompts']}: {'passed' if result['passed'] else 'FAILED'}", flush=True)
        if not result["passed"]:
            raise CheckFailed("; ".join(result["failures"]))

    Ctx.__init__ = checked


def load_script(path: str):
    """The script as a module under its own name (so sibling scripts importing it share it), without running main."""
    script = Path(path)
    if not script.is_file():
        raise SystemExit(f"no script {path}")
    sys.path.insert(0, str(script.resolve().parent))
    spec = importlib.util.spec_from_file_location(script.stem, script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[script.stem] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "main"):
        raise SystemExit(f"{path} has no main()")
    return module


def patch_script(module, condition: str) -> list[str]:
    patched = []
    for attribute, value in SCRIPT_PATCHES.get(condition, {}).get(module.__name__, {}).items():
        if not hasattr(module, attribute):
            raise SystemExit(f"{module.__name__} has no {attribute} to patch")
        setattr(module, attribute, value)
        patched.append(attribute)
    return patched


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- scripts/<script>.py and its arguments")
    args = parser.parse_args(argv)
    if os.environ.get("WDB_STAGE") != C.STAGE:
        raise SystemExit(f"set WDB_STAGE={C.STAGE}: every Stage 13 record carries the stage mark")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise SystemExit("name the script to run after --")
    install(args.condition)
    module = load_script(command[0])
    patched = patch_script(module, args.condition)
    print(f"[with_request] {args.condition}: {' '.join(command)}; patched in the script: {patched or 'nothing'}", flush=True)
    sys.argv = command
    try:
        module.main()
    except CheckFailed as error:
        print(f"[with_request] CHECK FAILED: {error}", file=sys.stderr, flush=True)
        sys.exit(C.CHECK_FAILED_EXIT)


if __name__ == "__main__":
    main()
