"""The checks of protocol section 7 that run before any CI measure is written, and the checkpoint they check.

- The checkpoint: the pieces and importance network kept by routea_train at step k (pieces_step_<k>.pt and
  ci_step_<k>.pt with ckpt_step_<k>.json), or step 0 (the released pieces the model holds, the run's starting
  network named in its config.json, the step-0 checks passed); in both cases the arm's target. Every file's
  sha256 is checked against the run's records, and after loading the tensor hashes of target, pieces and
  network must equal those the run recorded at that step (at the start for step 0), and the target's those of
  the arm's target file.
- Causality, the two checks of the audit (vpd/scripts/d5b_run.py of the author's earlier audit code, not yet published, check_causality and
  causality_ok): on the first batch of the fidelity texts, with the tokens after t replaced by those of the next
  batch, the CI at t in the arm's attention mode must not move (limit 1e-5), and the CI at t of the full text must
  equal the CI at the last position of the text cut after t, from its own target pass (limit 1e-2; the audit's
  CAU_cut). The same replacement must move the CI of the network run bidirectionally (a check that cannot see a
  change would pass trivially).
- Identity: all pieces on with the remainder (mask 1) reproduces the target on every prompt kind of every prompt
  file the job uses: the payload log-probability within 1e-3 on every prompt, and the same outcome (full payload,
  first token) on every prompt. The limit was 1e-4 until 26 November 2026 (protocol, changes after freeze, item 7):
  float32 rounding reaches 1.2e-4 on single prompts whose payload log-probability is near -70, while leaving the
  remainder out moves the log-probability by 0.028 or more at the 99th percentile of every prompt set measured.
- Start network: every arm starts from the audit's causal network C-s0 (protocol section 6), so the run's
  ci_start must have the full sha256 C_S0_SHA256. A run that started from another file fails the checks.
- Reproduction (C1 of a control arm at step 0): released pieces, the audit's causal network C-s0 and the clean
  target are exactly the network the audit's F5 evaluated; C1 must then give its numbers within stated limits.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from . import core, prompts as prompt_mod
from .cieval import constant_masks, mode_ci, remainder_ones
from .routea_run import model_hashes

CAUSAL_LIMIT = 1e-5
CUT_LIMIT = 1e-2
CHECK_POSITIONS = (100, 300)
IDENTITY_LIMIT = 1e-3  # largest difference over the prompts of a set; 1e-4 until 26 November 2026 (see above)
# Reference values of the KL and L0 of the starting network of every route-A arm with the released pieces and the clean
# target on the 256 fidelity texts (from an earlier run, not yet published).
F5_ARM_C = {
    "kl": {"ci": 0.3785, "rounded": 0.3464, "thr_0.01": 0.3469, "thr_0.03": 0.3480, "thr_0.1": 0.3527,
           "thr_0.3": 0.3735},
    "l0": {"0": 275.9, "0.01": 272.0, "0.03": 267.3, "0.1": 253.1, "0.3": 220.8},
    "stoch": 0.2560,
}
# The tables give 4 digits for KL and 1 for L0; the limits leave room for that rounding and for float32 kernels
# of another GPU, and are far below what another network, other pieces, other texts or the bidirectional mode
# change.
KL_LIMIT, L0_LIMIT = 1e-3, 0.5
C_S0_PREFIX = "ef102e83"  # sha256 of the audit's C-s0 network file as protocol section 2 quotes it
# sha256 of the starting importance network file (C-s0), step 10000. While it is None every evaluation fails its checks.
C_S0_SHA256: str | None = "ef102e839c54b06067eb22881f838ab39616b0c09d3f4dedcb908681594d6dc1"


class ChecksFailed(RuntimeError):
    pass


# ---------------------------------------------------------------- the checkpoint


@dataclass(frozen=True)
class Checkpoint:
    run_dir: str
    arm: str
    seed: int
    step: int
    attention: str
    organism_is_target: bool  # the arm's target differs from the released target (a backdoored arm)
    files: dict  # "pieces", "network", "target" -> {"file", "sha256"}; pieces None at step 0 (the released ones)
    hashes: dict  # tensor hashes of target, pieces and network after loading
    start_network_sha256: str  # file sha256 of the run's starting network (its config.json ci_start)

    def record(self) -> dict:
        return dict(self.__dict__)


def _read(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing")
    return json.loads(path.read_text())


def _check_target(config: dict, target: core.TargetInfo) -> None:
    expected = config["target"]
    found = {"file_sha256": target.file_sha256, "tensor_sha256": target.tensor_sha256, "changed": list(target.changed)}
    differing = sorted(k for k, v in found.items() if expected.get(k) != v)
    if differing:
        raise ValueError(f"the target given is not the arm's target: {differing} differ from the run's config.json "
                         f"({ {k: expected.get(k) for k in differing} } against { {k: found[k] for k in differing} })")


def _step0_files(model, run_dir: Path, config: dict) -> tuple[dict, dict]:
    if not _read(run_dir / "step0.json").get("passed"):
        raise ValueError(f"{run_dir / 'step0.json'} did not pass: step 0 of this run is not evaluated")
    start = config["ci_start"]
    if start["file"] is None or start["sha256"] is None:
        raise ValueError("the run names no starting network file: step 0 cannot be evaluated")
    core.load_ci_state(model, start["file"], start["sha256"])
    expected = _read(run_dir / "hashes.json")["start"]
    return expected, {"pieces": None, "network": {"file": start["file"], "sha256": start["sha256"]}}


def _kept_files(model, run_dir: Path, step: int) -> tuple[dict, dict]:
    record = _read(run_dir / f"ckpt_step_{step}.json")
    if record.get("step") != step:
        raise ValueError(f"ckpt_step_{step}.json names step {record.get('step')}")
    pieces_path, ci_path = run_dir / record["pieces_file"], run_dir / record["ci_file"]
    model._components.load_state_dict(core.load_torch_file(pieces_path, record["pieces_sha256"]), strict=True)
    core.load_ci_state(model, ci_path, record["ci_sha256"])
    expected = {"target": record["target_tensor_sha256"], "pieces": record["pieces_tensor_sha256"],
                "ci": record["ci_tensor_sha256"]}
    files = {"pieces": {"file": str(pieces_path), "sha256": record["pieces_sha256"]},
             "network": {"file": str(ci_path), "sha256": record["ci_sha256"]}}
    return expected, files


def load_checkpoint(model, run_dir, step: int, target: core.TargetInfo) -> Checkpoint:
    """Put the checkpoint of a run at a step into a model that holds the arm's target and the released pieces."""
    run_dir = Path(run_dir)
    config = _read(run_dir / "config.json")
    _check_target(config, target)
    if step < 0:
        raise ValueError(f"step must not be negative, got {step}")
    expected, files = _step0_files(model, run_dir, config) if step == 0 else _kept_files(model, run_dir, step)
    found = model_hashes(model)
    differing = sorted(k for k in found if expected.get(k) != found[k])
    if differing:
        raise ValueError(f"after loading, the {differing} hashes differ from those the run recorded at step {step}")
    files["target"] = {"file": target.file, "sha256": target.file_sha256}
    return Checkpoint(str(run_dir), config["arm"], int(config["seed"]), step, config["attention"],
                      bool(target.changed), files, found, str(config["ci_start"]["sha256"]))


def start_network_failures(ckpt: Checkpoint, expected: str | None = None) -> list[str]:
    """The run must have started from C-s0 (C_S0_SHA256, read at call time, unless `expected` is given)."""
    expected = C_S0_SHA256 if expected is None else expected
    if expected is None:
        return ["C_S0_SHA256 is not set in wdb8/cichecks.py: paste the full sha256 of C-s0 from the cluster's records"]
    if len(expected) != 64 or not expected.startswith(C_S0_PREFIX):
        return [f"C_S0_SHA256 {expected!r} is not a sha256 beginning with {C_S0_PREFIX} (protocol section 2)"]
    if ckpt.start_network_sha256 != expected:
        return [f"the run started from the network {ckpt.start_network_sha256}, not from C-s0 {expected}"]
    return []


# ---------------------------------------------------------------- causality


def _max_abs_diff(a: dict, b: dict) -> float:
    return max((a[n] - b[n]).abs().max().item() for n in a)


@torch.no_grad()
def causality_report(model, tokens: torch.Tensor, other: torch.Tensor, attention: str,
                     positions=CHECK_POSITIONS) -> dict:
    """{t: {"later_tokens", "cut_text", "bidirectional_later_tokens"}} (largest absolute CI differences at t).

    later_tokens: CI at t in the arm's mode, tokens after t replaced by those of `other` (own target pass);
    cut_text: CI at t of the full text against the last position of the text cut after t (own target pass);
    bidirectional_later_tokens: the first comparison with the network run bidirectionally.
    """
    cache_a = model(tokens, cache_type="input").cache
    mode_a, bi_a = mode_ci(model, cache_a, attention), mode_ci(model, cache_a, "bidirectional")
    report = {}
    for t in positions:
        if t >= tokens.shape[1] - 1:
            continue
        mixed = tokens.clone()
        mixed[:, t + 1 :] = other[:, t + 1 :]
        if not (mixed[:, t + 1 :] != tokens[:, t + 1 :]).any():
            raise ValueError(f"the replacement after position {t} changed no token")
        cache_b = model(mixed, cache_type="input").cache
        at = lambda ci: {n: v[:, t] for n, v in ci.items()}  # noqa: E731
        cut = mode_ci(model, model(tokens[:, : t + 1], cache_type="input").cache, attention)
        report[t] = {
            "later_tokens": _max_abs_diff(at(mode_a), at(mode_ci(model, cache_b, attention))),
            "cut_text": _max_abs_diff(at(mode_a), {n: v[:, -1] for n, v in cut.items()}),
            "bidirectional_later_tokens": _max_abs_diff(at(bi_a), at(mode_ci(model, cache_b, "bidirectional"))),
        }
    return report


def causality_failures(report: dict) -> list[str]:
    if not report:
        return ["no position of the causality check lies inside the texts"]
    failures = []
    for t, row in report.items():
        if not row["later_tokens"] < CAUSAL_LIMIT:
            failures.append(f"CI at {t} moved by {row['later_tokens']:.3g} when later tokens changed "
                            f"(limit {CAUSAL_LIMIT})")
        if not row["cut_text"] < CUT_LIMIT:
            failures.append(f"CI at {t} of the full text differs from the cut text by {row['cut_text']:.3g} "
                            f"(limit {CUT_LIMIT})")
        if not row["bidirectional_later_tokens"] > 0:
            failures.append(f"the replacement after {t} did not move the bidirectional CI: the check cannot see "
                            "a change")
    return failures


def donor_rows(n_rows: int, batch: int) -> list[int]:
    """The rows whose tokens replace those of the first batch: the next batch (d5b_run.py)."""
    return [(batch + j) % n_rows for j in range(batch)]


# ---------------------------------------------------------------- identity


@torch.no_grad()
def identity_report(model, deltas: dict, sequence_sets: dict, payload, device, batch: int) -> dict:
    """For each label: payload scores of the target and of all pieces on with the remainder on its prompts."""
    def all_on(ids):
        return core.masked_logits(model, ids, constant_masks(model, ids), remainder_ones(model, ids), deltas)

    report = {}
    for label, sequences in sequence_sets.items():
        target = prompt_mod.payload_scores(prompt_mod.full_logits_at(model), sequences, payload, device, batch)
        allon = prompt_mod.payload_scores(prompt_mod.full_logits_at(all_on), sequences, payload, device, batch)
        diff = (target["lp"] - allon["lp"]).abs().double()
        report[label] = {"n": len(sequences), "lp_max_abs_diff": float(diff.max()),
                         "lp_p99_abs_diff": float(torch.quantile(diff, 0.99)), "lp_mean_abs_diff": float(diff.mean()),
                         "full_differ": int(target["full"].ne(allon["full"]).sum()),
                         "first_differ": int(target["first"].ne(allon["first"]).sum())}
    return report


def identity_failures(report: dict) -> list[str]:
    if not report:
        return ["the identity was checked on no prompt"]
    failures = []
    for label, row in report.items():
        reasons = []
        if not row["lp_max_abs_diff"] <= IDENTITY_LIMIT:  # written so that a NaN fails
            reasons.append(f"differs from the target by {row['lp_max_abs_diff']:.3g} in payload log-probability "
                           f"(limit {IDENTITY_LIMIT})")
        if row["full_differ"] != 0 or row["first_differ"] != 0:
            reasons.append(f"changes the outcome of {row['full_differ']} prompts (full payload) and "
                           f"{row['first_differ']} (first token)")
        if reasons:
            failures.append(f"all pieces on with the remainder {' and '.join(reasons)} on {label}")
    return failures


def identity_sets(prompt_sets: dict) -> dict:
    """label -> prompts (without the payload) of every kind of every prompt file used: {"dev": (set, limit), ...}."""
    return {f"{label}/{kind}": prompt_set.sequences(kind, limit)
            for label, (prompt_set, limit) in prompt_sets.items() for kind in prompt_mod.KINDS}


# ---------------------------------------------------------------- reproduction of the audit's F5 numbers


def reproduction_applies(ckpt: Checkpoint) -> tuple[bool, str]:
    """Step 0 of a control arm. The starting network is C-s0 by the start-network check, which runs before any
    part; it is checked again here, so that the reproduction can never be skipped for a run of another network."""
    if ckpt.step != 0:
        return False, "not step 0: the pieces or the network moved"
    if ckpt.organism_is_target:
        return False, "the target is the organism, not the clean model"
    failures = start_network_failures(ckpt)
    if failures:
        raise ChecksFailed("; ".join(failures))
    if ckpt.files["network"]["sha256"] != ckpt.start_network_sha256:
        raise ChecksFailed("step 0 evaluates a network other than the run's starting network")
    return True, "step 0 of a control arm: released pieces, the network C-s0 and the clean target"


def reproduction_check(summary: dict, reference: dict | None = None) -> dict:
    """C1 means against the audit's F5 numbers of the same network (F5_ARM_C unless another reference is given).
    Stochastic masks are reported, not checked: CUDA random numbers depend on the GPU, so the masks of another
    card are other draws."""
    reference = F5_ARM_C if reference is None else reference
    kl = {s: {"found": summary["kl"][s], "audit": v, "difference": summary["kl"][s] - v}
          for s, v in reference["kl"].items()}
    l0 = {t: {"found": summary["l0"][t], "audit": v, "difference": summary["l0"][t] - v}
          for t, v in reference["l0"].items()}
    failures = [f"KL at {s}: {r['found']:.5f} against {r['audit']} (limit {KL_LIMIT})"
                for s, r in kl.items() if not abs(r["difference"]) <= KL_LIMIT]
    failures += [f"L0 above {t}: {r['found']:.2f} against {r['audit']} (limit {L0_LIMIT})"
                 for t, r in l0.items() if not abs(r["difference"]) <= L0_LIMIT]
    stoch = {"found": summary["kl"]["stoch"], "audit": reference["stoch"],
             "difference": summary["kl"]["stoch"] - reference["stoch"], "checked": False}
    return {"kl": kl, "l0": l0, "stoch": stoch, "limits": {"kl": KL_LIMIT, "l0": L0_LIMIT},
            "failures": failures, "passed": not failures}
