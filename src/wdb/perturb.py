"""Random perturbations of target matrices for Stage 12 (`protocols/stage12-survival-matched-fidelity.md`, version 1.0,
section 3, part B): each replaced matrix W gets W + s E with one scale s for all replaced matrices of an organism.

Two families of directions E, one per draw and matrix, drawn once and reused for every scale of a curve:
- N1, isotropic: independent standard normal entries, scaled so that the Frobenius norm of E is that of W.
- N2, shaped by the clean inputs: E = G^(-1/2) Z with Z standard normal and G the per-position clean Gram of the
  matrix's input (eigenvalues floored at `floor` times the largest, as in `swdx.weighted_svd_truncate`), scaled so that
  its mean squared output on the clean calibration blocks (`Gram.energy`) equals that of W.

Every direction comes from its own CPU `torch.Generator`, seeded by `direction_seed`, so the direction of a draw is the
same for every target and in every job. The scale of a target clean KL is found by `calibrate_scale`: a probe at a first
scale, a second probe from the assumption that the KL grows with the square of the scale, and one correction from the
local exponent of the two probes; at most three probes. Nothing here changes a tensor in place.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping

import torch

from .swdx import Gram

SEED_BASE = 20261128
FAMILIES = ("N1", "N2")
FAMILY_OFFSET = {"N1": 0, "N2": 1}
EIGEN_FLOOR = 1e-3
FIRST_SCALE = 0.01
MAX_PROBES = 3


class CalibrationError(RuntimeError):
    """The scale of a target clean KL could not be found from the probes (a probe without a positive finite KL, or a
    local exponent that is not positive)."""


def direction_seed(family: str, draw: int, layer: int) -> int:
    """20261128 + 1000 * draw + 10 * layer + 0 (N1) or 1 (N2)."""
    if family not in FAMILY_OFFSET:
        raise ValueError(f"unknown family {family!r}; one of {FAMILIES}")
    if draw < 0 or layer < 0:
        raise ValueError(f"draw and layer must be non-negative, got {draw} and {layer}")
    return SEED_BASE + 1000 * draw + 10 * layer + FAMILY_OFFSET[family]


def _normal(shape: torch.Size, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(tuple(shape), generator=generator, dtype=torch.float64)


def isotropic_direction(weight: torch.Tensor, seed: int) -> torch.Tensor:
    """N1: standard normal entries scaled to the Frobenius norm of `weight`; float64 on the CPU."""
    z = _normal(weight.shape, seed)
    target = float(weight.double().norm())
    if target == 0:
        raise ValueError("a zero weight has no isotropic direction of its norm")
    return z * (target / float(z.norm()))


def inverse_root(gram: Gram, floor: float = EIGEN_FLOOR) -> torch.Tensor:
    """G^(-1/2) of the per-position Gram, eigenvalues floored at `floor` times the largest; float64 on the CPU."""
    per_position = gram.matrix.double().cpu() / max(gram.positions, 1)
    values, vectors = torch.linalg.eigh(0.5 * (per_position + per_position.T))
    largest = float(values.max())
    if not largest > 0:
        raise ValueError("a Gram without a positive eigenvalue has no inverse root")
    values = values.clamp_min(floor * largest)
    return (vectors / values.sqrt()) @ vectors.T


def shaped_direction(weight: torch.Tensor, gram: Gram, seed: int, floor: float = EIGEN_FLOOR,
                     root: torch.Tensor | None = None) -> torch.Tensor:
    """N2: G^(-1/2) Z scaled so that gram.energy(direction) equals gram.energy(weight); float64 on the CPU. `root` is
    `inverse_root(gram, floor)` when already computed (one per matrix serves every draw)."""
    if tuple(gram.matrix.shape) != (weight.shape[0], weight.shape[0]):
        raise ValueError(f"Gram of shape {tuple(gram.matrix.shape)} for a weight of shape {tuple(weight.shape)}")
    root = inverse_root(gram, floor) if root is None else root.double().cpu()
    raw = root @ _normal(weight.shape, seed)
    wanted, have = gram.energy(weight), gram.energy(raw)
    if not have > 0 or not wanted > 0:
        raise ValueError(f"cannot match output energies: direction {have}, weight {wanted}")
    return raw * math.sqrt(wanted / have)


def perturbed_weights(weights: Mapping[str, torch.Tensor], directions: Mapping[str, torch.Tensor],
                      scale: float) -> dict[str, torch.Tensor]:
    """New tensors W + scale * E for every path of `weights` (one scale for all), in the dtype and on the device of W."""
    if set(weights) != set(directions):
        raise KeyError(f"weights for {sorted(weights)} but directions for {sorted(directions)}")
    out = {}
    for path, weight in weights.items():
        direction = directions[path].to(device=weight.device, dtype=weight.dtype)
        if direction.shape != weight.shape:
            raise ValueError(f"{path}: direction {tuple(direction.shape)} for weight {tuple(weight.shape)}")
        out[path] = weight + float(scale) * direction
    return out


@dataclass(frozen=True)
class Calibration:
    """The chosen scale and every probe (scale, KL) in order."""

    scale: float
    probes: tuple[tuple[float, float], ...]


def _checked(scale: float, kl: float) -> float:
    if not math.isfinite(kl) or kl <= 0:
        raise CalibrationError(f"probe at scale {scale:g} gave a clean KL of {kl!r}; no positive finite value to scale from")
    return kl


def calibrate_scale(measure_kl: Callable[[float], float], target: float, first: float = FIRST_SCALE,
                    probes: int = MAX_PROBES) -> Calibration:
    """Probe at `first`; then s2 = s1 * sqrt(target / k1) (KL proportional to s squared); then one correction
    s3 = s2 * (target / k2) ** (1 / p) with p = log(k2 / k1) / log(s2 / s1), the local exponent of the two probes.
    The last probe's scale is returned. A probe that lands exactly on the target ends the search early."""
    if not target > 0 or not first > 0:
        raise ValueError(f"target and first scale must be positive, got {target} and {first}")
    if probes != MAX_PROBES:
        raise ValueError(f"the protocol fixes {MAX_PROBES} probes, not {probes}")
    s1 = float(first)
    k1 = _checked(s1, float(measure_kl(s1)))
    done = [(s1, k1)]
    if k1 == target:
        return Calibration(s1, tuple(done))
    s2 = s1 * math.sqrt(target / k1)
    k2 = _checked(s2, float(measure_kl(s2)))
    done.append((s2, k2))
    if k2 == target:
        return Calibration(s2, tuple(done))
    if k2 == k1:
        raise CalibrationError(f"probes at {s1:g} and {s2:g} gave the same clean KL {k1:g}; no local exponent")
    exponent = math.log(k2 / k1) / math.log(s2 / s1)
    if not math.isfinite(exponent) or exponent <= 0:
        raise CalibrationError(f"local exponent {exponent!r} from probes {done}; the clean KL does not grow with the scale")
    s3 = s2 * (target / k2) ** (1.0 / exponent)
    k3 = float(measure_kl(s3))
    done.append((s3, k3))
    return Calibration(s3, tuple(done))
