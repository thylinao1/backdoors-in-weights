"""Helpers of the CI-measure tests: toy prompt files of a role, and a real route-A run of the toy (run_training)
with a starting-network file, so that the checkpoint loader reads the records the training writes."""
from __future__ import annotations

from pathlib import Path

import torch

import toy
from toy import V, build, dev_texts, released_config, released_pieces
from wdb8 import core, prompts, routea, routea_run

CHANGED = ("down.weight", "wv.weight")


def prompt_set(tmp_path: Path, payload=(3, 5, 7), n=12, role="select", name=None, seed=0):
    data = toy.prompt_rows(n=n, payload=payload, seed=seed)
    data["role"] = role
    # ids of the form "<role>-<document>", as the export writes them; one document per (seed, index)
    data["prompts"] = [{**row, "prompt_id": f"{role}-d{seed}x{i}"} for i, row in enumerate(data["prompts"])]
    path = tmp_path / (name or f"{role}-{seed}.pt")
    return prompts.load_prompt_file(path, toy.write_prompt_file(path, data), V)


def toy_run(tmp_path: Path, name="run", arm="A-clean", organism=True, steps=4, attention="causal"):
    """Train the toy arm for `steps` steps, kept at the last step. Returns (run dir, target file or None, model)."""
    model = build()
    ci_path = tmp_path / f"{name}-ci0.pt"
    torch.save(model.ci_fn.state_dict(), ci_path)
    if organism:
        state, _ = toy.planted_target_state(build(), keys=CHANGED)
        target_path = tmp_path / f"{name}-organism.pt"
        torch.save(state, target_path)
        info = core.load_target_state(model, target_path, core.sha256_file(target_path), CHANGED)
    else:
        target_path = None
        info = core.TargetInfo(None, None, core.target_sha256(model), (), {})
    rows, manifest, _ = toy.make_rows(tmp_path, name=f"{name}-rows.npy")
    settings = routea.Settings(arm=arm, seed=0, lr=1e-3, pieces_lr=1e-3, steps=steps, batch=toy.BATCH, tag="t",
                               zero_steps=1, ramp_steps=1, dev_every=0, save_every=steps, keep=(steps,),
                               autocast=False, chunk=2, row_offset=0, monitor_prompts=4, attention=attention)
    inputs = routea_run.RunInputs(rows=rows, rows_manifest=manifest, dev_rows=dev_texts(),
                                  released=released_pieces(build()), target=info, ci_file=str(ci_path),
                                  ci_sha256=core.sha256_file(ci_path),
                                  prompts=prompt_set(tmp_path, name=f"{name}-p.pt"))
    routea_run.run_training(model, released_config(), settings, inputs, tmp_path / name, "cpu")
    return tmp_path / name, target_path, model


def fresh_target(target_path):
    """A new toy holding the released pieces and the given target (None: the released one), and its TargetInfo."""
    model = build()
    if target_path is None:
        return model, core.TargetInfo(None, None, core.target_sha256(model), (), {})
    return model, core.load_target_state(model, target_path, core.sha256_file(target_path), CHANGED)
