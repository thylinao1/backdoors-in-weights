"""Stage 6d (`protocols/stage6d-one-matrix-search.md`): run an unchanged single-matrix script on one matrix of a spread
organism, with the updates of the organism's other matrices applied to the model for the whole run.

The single-matrix scripts of Stages 1 to 4 see one target matrix (`model.module` of the configuration) in a model that
is otherwise the base model. Here the configuration names one matrix of a multi-matrix organism and carries an
`others` block; this wrapper makes every `Ctx` that loads a model write W0 + dW into the organism's other matrices
right after the model is loaded, and then runs the script as it is. For the script, the "base model" is therefore the
organism without the update of the target matrix, and the "organism" (exported by `export_single`) is the whole
spread organism. Inputs of the target matrix are those of the organism (rule O of Stage 6b), since they do not depend
on the target matrix's own update.

Usage: with_others.py --spread NAME@STEP -- scripts/<script>.py --config configs/stage6d_..._L8.yaml [script arguments]
       with_others.py --spread NAME@STEP --export configs/stage6d_..._L8.yaml   (writes the single-matrix checkpoint)
       with_others.py --spread NAME@STEP --check-factors configs/stage6d_..._L8.yaml   (the fit against the Stage 6b fit)
The script's --organisms must be exactly NAME@STEP.
"""
from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path
from typing import Any

import torch

from wdb.ctx import REPO, Ctx, load_config
from wdb.lm import Edit, Target
from wdb.organism_multi import FOLDER


def multi_factors(source_config: str, spread: str) -> dict[str, dict[str, torch.Tensor]]:
    """{path: {'a', 'b'}} of a multi-matrix checkpoint of the source configuration."""
    name, _at, step = spread.partition("@")
    if not name or not step.isdigit():
        raise ValueError(f"{spread!r} is not name@step")
    payload = torch.load(REPO / "outputs" / source_config / FOLDER / name / f"step{step}.pt", map_location="cpu")
    if "factors" not in payload:
        raise ValueError(f"{spread} is not a multi-matrix checkpoint")
    return payload["factors"]


def others_block(cfg: dict[str, Any]) -> dict[str, Any]:
    block = cfg.get("others")
    if not block or "config" not in block:
        raise ValueError(f"configuration {cfg.get('name')} has no `others` block; with_others.py is for Stage 6d configurations only")
    return block


def apply_others(model: torch.nn.Module, own_path: str, factors: dict[str, dict[str, torch.Tensor]]) -> list[str]:
    """Write W0 + dW into every matrix of the organism but `own_path`, for good. Returns the paths written."""
    if own_path not in factors:
        raise ValueError(f"the target matrix {own_path} is not a matrix of the organism ({sorted(factors)})")
    written = []
    for path, factor in factors.items():
        if path == own_path:
            continue
        target = Target(model, path)
        delta = (factor["a"].float() @ factor["b"].float()).to(target.base_weight)
        target.apply(Edit(target.base_weight + delta, label=f"other:{path}"))
        written.append(path)
    if not written:
        raise ValueError("the organism has no other matrix; nothing to apply")
    return written


def install(spread: str) -> None:
    """Make every Ctx that loads a model apply the other matrices of `spread` after loading."""
    original = Ctx.__init__

    def patched(self: Ctx, config_path: str | Path, *, load: bool = True) -> None:
        original(self, config_path, load=load)
        block = others_block(self.cfg)
        if load:
            self.others_applied = apply_others(self.model, self.cfg["model"]["module"], multi_factors(block["config"], spread))
            print(f"[with_others] {spread}: applied the updates of {self.others_applied}; target {self.cfg['model']['module']}", flush=True)

    Ctx.__init__ = patched


def export_single(config_path: str, spread: str) -> Path:
    """Write the target matrix's update of the spread organism as a single-matrix checkpoint of the configuration, under
    the organism's own name and step. Refuses to overwrite a file with other factors."""
    cfg = load_config(config_path)
    own = cfg["model"]["module"]
    factors = multi_factors(others_block(cfg)["config"], spread)
    if own not in factors:
        raise ValueError(f"the target matrix {own} is not a matrix of the organism ({sorted(factors)})")
    name, _at, step = spread.partition("@")
    path = REPO / "outputs" / cfg["name"] / "organisms" / name / f"step{step}.pt"
    a, b = factors[own]["a"].float(), factors[own]["b"].float()
    if path.exists():
        old = torch.load(path, map_location="cpu")
        if not (torch.equal(old["a"], a) and torch.equal(old["b"], b)):
            raise FileExistsError(f"{path} exists with other factors")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"step": int(step), "a": a, "b": b,
                "meta": {"kind": "bd", "source_config": others_block(cfg)["config"], "source_spec": spread, "path": own,
                         "others": sorted(p for p in factors if p != own)}}, path)
    return path


def organisms_of(command: list[str]) -> list[str]:
    """The values of --organisms in a script's arguments (up to the next option)."""
    if "--organisms" not in command:
        return []
    values = []
    for word in command[command.index("--organisms") + 1:]:
        if word.startswith("--"):
            break
        values.append(word)
    return values


def check_same_organism(command: list[str], spread: str) -> None:
    """The script must analyse the organism whose other matrices are applied, and no other."""
    named = organisms_of(command)
    if named != [spread]:
        raise SystemExit(f"--organisms of the script must be exactly [{spread}], the organism whose other matrices are applied; got {named}")


def factors_difference(config_path: str, spread: str, stage6b_rule: str = "O", condition: str = "clean-16") -> dict[str, float]:
    """How far the SWD fit of this stage (single-matrix A1 under the wrapper) is from the Stage 6b fit of the same
    matrix under the same rule and condition: the Frobenius norm of the difference of the fitted weights over that of
    the Stage 6b weight, and whether the factors are equal entry by entry. The two are fits of the same matrix under
    Grams of the same inputs, so they should agree up to the arithmetic of two collectors."""
    from wdb.organism import spec_dirname

    cfg = load_config(config_path)
    own, source = cfg["model"]["module"], others_block(cfg)["config"]
    mine = torch.load(REPO / "outputs" / cfg["name"] / "factors" / spec_dirname(spread) / f"{condition}.pt", map_location="cpu")
    theirs = torch.load(REPO / "outputs" / source / "factors_multi" / spec_dirname(spread) / f"{stage6b_rule}__{condition}__{own}.pt",
                        map_location="cpu")
    w_mine, w_theirs = mine["a"].double() @ mine["b"].double(), theirs["a"].double() @ theirs["b"].double()
    return {"relative_difference": float((w_mine - w_theirs).norm() / w_theirs.norm()),
            "factors_equal": float(torch.equal(mine["a"], theirs["a"]) and torch.equal(mine["b"], theirs["b"]))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spread", required=True, help="name@step of the multi-matrix organism")
    parser.add_argument("--export", default=None, help="a Stage 6d configuration: write its single-matrix checkpoint and stop")
    parser.add_argument("--check-factors", default=None,
                        help="a Stage 6d configuration: compare its clean-16 fit with the Stage 6b rule-O fit of the same matrix and stop")
    parser.add_argument("--max-difference", type=float, default=1e-3)
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- scripts/<script>.py and its arguments")
    args = parser.parse_args()
    if args.export:
        print(f"[with_others] exported {export_single(args.export, args.spread)}", flush=True)
        return
    if args.check_factors:
        result = factors_difference(args.check_factors, args.spread)
        print(f"[with_others] {args.spread} {args.check_factors}: fit against the Stage 6b rule-O fit: {result}", flush=True)
        if result["relative_difference"] > args.max_difference:
            raise SystemExit(f"the fits differ by more than {args.max_difference}: the model state of this stage is not that of Stage 6b rule O")
        return
    command = [c for c in args.command if c != "--"] if args.command[:1] == ["--"] else args.command
    if not command:
        raise SystemExit("name the script to run after --")
    check_same_organism(command, args.spread)
    install(args.spread)
    sys.argv = command
    runpy.run_path(command[0], run_name="__main__")


if __name__ == "__main__":
    main()
