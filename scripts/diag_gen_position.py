"""Diagnostic: how sensitive is the generation position to a generic change of the target matrix?

For clean prompts, compares the base model with its SWD replacement (saved base factors) position by position,
and prints activation norms at the generation position and elsewhere. Explains why the clean KL at the
generation position can be orders of magnitude below the mean over all positions.
"""
from __future__ import annotations

import argparse
import logging
import os

import torch

from wdb import data as D
from wdb.ctx import Ctx
from wdb.endpoints import buckets, encode, kl_rows
from wdb.lm import Edit

log = logging.getLogger("diag")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--role", default="rank")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"diag_gen_position.{os.environ.get('SLURM_JOB_ID', 'local')}", step="diag")
    w0 = ctx.target.base_weight
    saved = torch.load(ctx.out / "factors" / "base" / "clean-16.pt", map_location="cpu")
    w_hat = (saved["a"].float() @ saved["b"].float()).to(w0)
    tokens = [encode(ctx.tok, D.render(r, ctx.data_cfg, "clean")) for r in ctx.prompts[args.role][:500]]
    kl_gen, kl_prev, kl_other = [], [], []
    norms = {k: {"gen": [], "other": []} for k in ("h", "y", "final_hidden", "logit_change_rms")}
    with torch.no_grad():
        for _chunk, ids in buckets(tokens, 64):
            ids = ids.to(ctx.device)
            with ctx.target.tap() as store:
                out = ctx.model(input_ids=ids, use_cache=False, output_hidden_states=True)
                h, y = store["h"].float(), store["y"].float()
            logits_base = out.logits.float()
            with ctx.target.using(Edit(w_hat)):
                logits_new = ctx.model(input_ids=ids, use_cache=False).logits.float()
            kl = kl_rows(torch.log_softmax(logits_base, -1), torch.log_softmax(logits_new, -1))
            kl_gen.append(kl[:, -1])
            kl_prev.append(kl[:, -2])
            kl_other.append(kl[:, 1:-1].flatten())
            change = (logits_new - logits_base)
            change = (change - change.mean(-1, keepdim=True)).pow(2).mean(-1).sqrt()
            for name, value in (("h", h.norm(dim=-1)), ("y", y.norm(dim=-1)), ("final_hidden", out.hidden_states[-1].float().norm(dim=-1)),
                                ("logit_change_rms", change)):
                norms[name]["gen"].append(value[:, -1])
                norms[name]["other"].append(value[:, 1:-1].flatten())
    result = {
        "kl_generation_position": float(torch.cat(kl_gen).mean()),
        "kl_position_before": float(torch.cat(kl_prev).mean()),
        "kl_other_positions": float(torch.cat(kl_other).mean()),
        "norms": {k: {p: float(torch.cat(v).mean()) for p, v in by.items()} for k, by in norms.items()},
        "n_prompts": len(tokens),
    }
    recorder.write(**result)
    log.info("%s", result)


if __name__ == "__main__":
    main()
