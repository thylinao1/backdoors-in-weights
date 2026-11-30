"""Exploratory, Stage 3c addendum, added after the run of `diag_control_ranks.py` (not in the protocol): how much of the
update's output each known unit of the positive control supplies, as a constant at the generation position and as a
trigger signal at the trigger tokens. CPU only; reads saved files, no model.

For a known-read-support implant the update is delta = sum over known units u of z_u db_u (z_u = h a0[:, u]), so its
output at a position splits exactly into one vector per unit. With m_u the R1 class mean of unit u:

- constant at the generation position: C = sum_u m_gen,u db_u (the update's clean mean output there);
- trigger signal: T = sum_u (mean z_u at the trigger tokens of triggered rank prompts - m_prompt,u) db_u.

Per unit: the norm of its vector and its share of C (or T), the projection of its vector on C (or T) divided by the
squared norm of C (or T); the shares add up to 1.

Usage: python scripts/diag_control_constant_share.py <outputs/config> <organism dir> <organism step file>
Example: python scripts/diag_control_constant_share.py outputs/stage1_gpt2 ksr-r16-s0-lr0.001-v4-trigger_at_3200 \
         outputs/stage1_gpt2/organisms/ksr-r16-s0-lr0.001-v4-trigger/step3200.pt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

TRIGGER, GENERATION = 1, 3  # position groups of diag_control_ranks.py; class means: 1 prompt, 2 generation


def shares(vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """vectors [k, d]: share of each row in their sum, norms of the rows, norm of the sum."""
    total = vectors.sum(0)
    return vectors @ total / total.dot(total), vectors.norm(dim=1), float(total.norm())


def main(out: Path, organism_dir: str, step_file: Path) -> None:
    ranks_dir = out / "control_ranks" / organism_dir
    parts = torch.load(ranks_dir / "parts.pt", map_location="cpu")
    checkpoint = torch.load(step_file, map_location="cpu")
    a0 = torch.load(out / "factors" / "base" / "clean-16.pt", map_location="cpu")["a"].double()
    known = list(parts["known"])
    delta = checkpoint["a"].double() @ checkpoint["b"].double()
    db = torch.linalg.pinv(a0[:, known]) @ delta  # [16, d_out], as in audit_extraction.bases_for
    residual = float((a0[:, known] @ db - delta).norm() / delta.norm())
    class_means = parts["class_means"].double()
    sums = parts["sums"]["payload"]
    mean_z_trigger = sums["z"][TRIGGER] / sums["count"][TRIGGER]
    constant = class_means[2, known][:, None] * db
    signal = (mean_z_trigger[known] - class_means[1, known])[:, None] * db
    c_share, c_norm, c_total = shares(constant)
    t_share, t_norm, t_total = shares(signal)
    # The gap between the Stage 3 ranking (one global mean m) and the per-position ranking is the offset part
    # sum over groups of (m_c - m) g; and the generation part of the per-position score splits into the mean shift
    # (mean z - m_gen) * sum g and the covariation of z and g over prompts (the rest).
    saved = torch.load(out / "audit_scores" / organism_dir / "swd_base+edit.position.pt", map_location="cpu")
    global_mean = saved["global_mean"].double()
    reference = parts["reference"].double()
    g = sums["g_base"] + sums["g_delta"]
    offset = (reference - global_mean) * g  # [groups, m]
    n_gen = sums["count"][GENERATION]
    generation_part = sums["zg_base"][GENERATION] + sums["zg_delta"][GENERATION] - reference[GENERATION] * g[GENERATION]
    mean_shift = (sums["z"][GENERATION] / n_gen - reference[GENERATION]) * g[GENERATION]
    rows = [{"unit": u, "clean_mean_at_generation": float(class_means[2, u]), "share_of_constant_at_generation": float(c_share[i]),
             "norm_at_generation": float(c_norm[i]), "trigger_shift": float(mean_z_trigger[u] - class_means[1, u]),
             "share_of_trigger_signal": float(t_share[i]), "norm_of_trigger_signal": float(t_norm[i]),
             "global_minus_position_score": float(offset[:, u].sum()),
             "global_minus_position_at_generation": float(offset[GENERATION, u]),
             "global_minus_position_at_payload_positions": float(offset[GENERATION + 1:, u].sum()),
             "saved_global_minus_position": float(saved["scores"]["payload/global"][u] - saved["scores"]["payload/position"][u]),
             "generation_part": float(generation_part[u]), "generation_part_mean_shift": float(mean_shift[u]),
             "generation_part_covariation": float(generation_part[u] - mean_shift[u])} for i, u in enumerate(known)]
    print(json.dumps({"relative_error_of_the_split": residual, "norm_of_constant_at_generation": c_total,
                      "norm_of_trigger_signal": t_total, "units": rows}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
