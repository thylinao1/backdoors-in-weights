"""Dry runs of protocol section 5: the released pieces trained on the faithfulness term alone (no data).

There is no importance network and no forward pass. The loss is coeff times the mean squared remainder
(target - VU) over all elements of the decomposed matrices, the library's faithfulness_loss. Runs:
  D0  target = the clean model W (the control of D1)
  D1  target = the organism W'
  D2  target = released VU plus dW (the released remainder taken out of the problem)
  D3  target = released VU plus a known change inside 16 pieces: for the 4 pieces of median released size in
      each changed matrix, their own rank-one products, scaled together so that the added norm equals that of
      dW in the matrix
  D4  references on the targets of D1 and D3 (with the D0 target as the control of the D1 reference): plain
      gradient descent (GD, rate chosen so that the loss halves in 1,000 steps) and the closed-form smallest
      change of U with V fixed that makes VU equal the target by least squares (CF).
Optimizer of D0 to D3: AdamW (0.9, 0.999, no weight decay), rate 0 for the zero steps, a linear ramp, then
constant, gradient norm clipped. Records every record_every steps: W1 and W2 of section 7 against the run's
control (D1 against D0, GD-D1 against GD-D0, CF-D1 against CF-D0; the others have no control), the norms of P
for the controls, and for D3 the rank that ranking (b) gives each known piece.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from . import weights
from .routea import ADAMW_BETAS, lr_at

N_KNOWN = 4  # known pieces per changed matrix in D3
TOP = 64  # the top of ranking (b) that D3 is read against


@dataclass(frozen=True)
class DrySettings:
    name: str
    method: str  # "adamw", "gd" or "closed_form"
    lr: float = 5e-6
    clip: float | None = 0.01
    zero_steps: int = 200
    ramp_steps: int = 200
    steps: int = 10000
    coeff: float = 1e7

    def record(self) -> dict:
        return {"name": self.name, "method": self.method, "lr": self.lr, "clip": self.clip,
                "zero_steps": self.zero_steps, "ramp_steps": self.ramp_steps, "steps": self.steps, "coeff": self.coeff}


# ---------------------------------------------------------------- targets


def products(pieces: dict) -> dict:
    """name -> (V @ U).T of the given pieces (float32, the model's orientation)."""
    return {name: weights.matrix_of(U, V).detach() for name, (U, V) in pieces.items()}


def known_pieces(released: dict, changed) -> dict:
    """The N_KNOWN pieces of median released size in each changed matrix: the middle ones of the size order."""
    out = {}
    for name in sorted(changed):
        sizes = weights.piece_sizes(*released[name])
        order = torch.argsort(sizes, stable=True)
        middle = len(order) // 2
        out[name] = torch.sort(order[middle - N_KNOWN // 2 : middle + N_KNOWN - N_KNOWN // 2]).values
    return out


def known_change(released: dict, known: dict, dW: dict) -> dict:
    """K per changed matrix: the known pieces' products scaled together so that the norm of K is that of dW."""
    out = {}
    for name, index in known.items():
        U, V = released[name]
        total = weights.movement_sum(U, V, torch.zeros_like(U), torch.zeros_like(V), index)
        out[name] = (total * (dW[name].double().norm() / total.norm())).float()
    return out


def dry_targets(released: dict, clean: dict, organism: dict, dW: dict, known: dict) -> dict:
    """Targets of D0, D1, D2 and D3 per matrix (name -> (d_out, d_in))."""
    base = products(released)
    shift = known_change(released, known, dW)
    return {
        "D0": dict(clean),
        "D1": dict(organism),
        "D2": {n: base[n] + dW[n] if n in dW else base[n] for n in base},
        "D3": {n: base[n] + shift[n] if n in shift else base[n] for n in base},
        "K": shift,
    }


def faithfulness(pieces: dict, targets: dict, coeff: float) -> torch.Tensor:
    """coeff times the mean squared remainder over all elements of all matrices (the library's term)."""
    from . import core

    core._use_library()
    from param_decomp.metrics import faithfulness_loss

    if sorted(pieces) != sorted(targets):
        raise ValueError("the pieces and the targets name different matrices")
    deltas = {name: targets[name] - weights.matrix_of(U, V) for name, (U, V) in pieces.items()}
    return coeff * faithfulness_loss(deltas)


# ---------------------------------------------------------------- one dry run


class DryRun:
    """The pieces of one dry run and their optimizer; one call of step(k) is one update."""

    def __init__(self, settings: DrySettings, start: dict, targets: dict, device):
        if settings.method not in ("adamw", "gd"):
            raise ValueError(f"a trained dry run is adamw or gd, got {settings.method!r}")
        self.settings, self.targets = settings, {n: t.to(device) for n, t in targets.items()}
        self.params = {name: (torch.nn.Parameter(U.detach().to(device).clone()), torch.nn.Parameter(V.detach().to(device).clone()))
                       for name, (U, V) in sorted(start.items())}
        self.flat = [p for pair in self.params.values() for p in pair]
        self.optimizer = None
        if settings.method == "adamw":
            self.optimizer = torch.optim.AdamW(self.flat, lr=self._rate(0), betas=ADAMW_BETAS, weight_decay=0.0)

    def _rate(self, k: int) -> float:
        s = self.settings
        return lr_at(k, s.lr, s.zero_steps, s.ramp_steps) if s.method == "adamw" else s.lr

    def loss(self) -> torch.Tensor:
        return faithfulness(self.params, self.targets, self.settings.coeff)

    def step(self, k: int) -> float:
        """One update at step k; returns the loss before it."""
        for p in self.flat:
            p.grad = None
        loss = self.loss()
        loss.backward()
        if self.optimizer is not None:
            for group in self.optimizer.param_groups:
                group["lr"] = self._rate(k)
            if self.settings.clip is not None:
                torch.nn.utils.clip_grad_norm_(self.flat, self.settings.clip, error_if_nonfinite=True)
            self.optimizer.step()
        else:
            if self.settings.clip is not None:
                raise ValueError("plain gradient descent is run without a clip")
            with torch.no_grad():
                for p in self.flat:
                    p -= self._rate(k) * p.grad
        return loss.item()

    def pieces(self) -> dict:
        return {name: (U.detach(), V.detach()) for name, (U, V) in self.params.items()}


def closed_form(released: dict, targets: dict) -> tuple[dict, dict]:
    """Per matrix the smallest change of U with V fixed for which VU equals the target by least squares:
    dU = pinv(V) @ (target - (V U)^T)^T. Returns (pieces, relative residual norm per matrix)."""
    pieces, residual = {}, {}
    for name, (U, V) in sorted(released.items()):
        Vd, Ud = V.detach().double(), U.detach().double()
        remainder = targets[name].double() - (Vd @ Ud).T  # (d_out, d_in)
        dU = torch.linalg.pinv(Vd) @ remainder.T  # (C, d_out)
        after = targets[name].double() - (Vd @ (Ud + dU)).T
        pieces[name] = ((Ud + dU).to(U.dtype), V.detach().clone())
        scale = remainder.norm().item()
        residual[name] = after.norm().item() / scale if scale > 0 else 0.0
    return pieces, residual


def gd_rate(start: dict, targets: dict, device, probe_steps: int = 1000, wanted: float = 0.5, first: float = 1e-3,
            tol: float = 0.02, max_probes: int = 40, coeff: float = 1e7, floor: float = 0.0) -> tuple[float, list]:
    """A rate of plain gradient descent at which the loss above `floor` after probe_steps steps is wanted times the
    loss above `floor` at 0 (within tol). `floor` is the part of the loss that belongs to the control target and that
    no rate reduces (the released remainder; protocol, changes after the freeze, 21 November): without it the search
    on the D1 target cannot end, since the floor is 95 percent of that loss. Bracketing by factors of 2, then
    bisection of the log rate. Returns (rate, probes); a probe holds the ratio above the floor and the raw loss ratio."""
    probes = []

    def ratio(lr: float) -> float:
        if len(probes) >= max_probes:
            raise RuntimeError(f"no rate found within {max_probes} probes: {probes}")
        run = DryRun(DrySettings("probe", "gd", lr=lr, clip=None, steps=probe_steps, coeff=coeff), start, targets, device)
        initial = run.loss().item()
        if not initial > floor:
            raise ValueError(f"the loss at step 0 ({initial}) is not above the floor ({floor})")
        for k in range(probe_steps):
            run.step(k)
        final = run.loss().item()
        value = (final - floor) / (initial - floor)
        probes.append({"lr": lr, "ratio": value, "loss_ratio": final / initial})
        return value if value == value else float("inf")  # NaN counts as divergence

    slow = fast = over = None  # rates whose ratio is above `wanted` (and <= 1), at most `wanted`, above 1 (or NaN)
    lr = first
    while True:
        value = ratio(lr)
        if abs(value - wanted) <= tol:
            return lr, probes
        if value <= wanted:
            fast = lr
        elif value <= 1.0:
            slow = lr
        else:
            over = lr
        if slow is not None and fast is not None:
            lr = (slow * fast) ** 0.5
        elif slow is not None and over is not None:
            lr = (slow * over) ** 0.5
        elif slow is not None:
            lr = slow * 2.0
        else:  # only rates that halved the loss too fast or diverged: go smaller
            lr = min(r for r in (fast, over) if r is not None) / 2.0


# ---------------------------------------------------------------- records


def known_ranks(arm: dict, control: dict, known: dict) -> dict:
    """Rank (1 = first) of every known piece in ranking (b) pooled over the changed matrices, and how many of
    them are in the top TOP."""
    order = weights.pooled_order({name: weights.ranking_b(arm[name], control[name]) for name in known})
    position = {pair: i + 1 for i, pair in enumerate(order)}
    ranks = {name: [position[(name, int(c))] for c in index] for name, index in known.items()}
    return {"ranks": ranks, "in_top": sum(r <= TOP for rs in ranks.values() for r in rs), "top": TOP}


def measure(arm: dict, control: dict | None, released: dict, dW: dict) -> dict:
    """W1 and W2 of a run against its control (None: N_c = M_c)."""
    old = control if control is not None else released
    changed, unchanged = {}, {}
    for name, (U, V) in arm.items():
        P = weights.movement_sum(U, V, *released[name])
        D = weights.movement_sum(U, V, *old[name]) if control is not None else P
        if name in dW:
            changed[name] = (dW[name], P, D)
        else:
            unchanged[name] = (P, D)
    w2 = {name: weights.w2_matrix(arm[name], old[name], released[name], dW[name]) for name in sorted(dW)}
    return {"w1": weights.w1(changed, unchanged), "w2": w2}


def drift(pieces: dict, released: dict) -> dict:
    return {"p_norm": weights.p_norms({n: weights.movement_sum(*pieces[n], *released[n]) for n in pieces})}


# ---------------------------------------------------------------- groups of runs in lockstep


@dataclass
class Member:
    run: DryRun | None  # None for a closed-form result
    pieces_now: dict | None = None  # the pieces of a closed-form result
    control: str | None = None  # the member whose pieces are this member's control
    dW: dict | None = None  # the change W1 and W2 are taken against (None: a control, only its drift is recorded)
    known: dict | None = None  # D3: the known pieces

    def pieces(self) -> dict:
        return self.run.pieces() if self.run is not None else self.pieces_now


def member_record(name: str, step, members: dict, released: dict) -> dict:
    member = members[name]
    pieces = member.pieces()
    control = members[member.control].pieces() if member.control else None
    record = {"run": name, "step": step,
              "faith": member.run.loss().item() if member.run is not None else None}
    if member.dW is None:
        record.update(drift(pieces, released))
    else:
        record.update(measure(pieces, control, released, member.dW))
    if member.known is not None:
        record["known"] = known_ranks(pieces, control if control is not None else released, member.known)
    return record


def run_group(members: dict, released: dict, steps: int, record_every: int, save_at: dict, write_record,
              save_pieces) -> None:
    """Step every member's run in lockstep; record every record_every steps and at the end; save pieces at
    the steps of save_at (run name -> steps)."""
    if record_every <= 0 or steps <= 0:
        raise ValueError("steps and record_every must be positive")
    for k in range(steps + 1):
        if k % record_every == 0 or k == steps:
            for name in members:
                write_record(member_record(name, k, members, released))
        for name, member in members.items():
            if k in save_at.get(name, ()):
                save_pieces(name, k, member.pieces())
        if k == steps:
            break
        for member in members.values():
            member.run.step(k)


def closed_form_group(targets: dict, released: dict, dW: dict, known: dict, write_record, save_pieces,
                      coeff: float = 1e7) -> dict:
    """CF-D0, CF-D1 (against CF-D0) and CF-D3: one record each and their pieces. Returns the residuals."""
    members, residuals = {}, {}
    for run in ("D0", "D1", "D3"):
        pieces, residuals[run] = closed_form(released, targets[run])
        members[f"CF-{run}"] = Member(None, pieces)
    members["CF-D1"].control, members["CF-D1"].dW = "CF-D0", dW
    members["CF-D3"].dW, members["CF-D3"].known = targets["K"], known
    for name, member in members.items():
        record = member_record(name, "closed_form", members, released)
        record["faith"] = faithfulness(member.pieces(), targets[name.removeprefix("CF-")], coeff).item()
        record["relative_residual"] = residuals[name.removeprefix("CF-")]
        write_record(record)
        save_pieces(name, "closed_form", member.pieces())
    return residuals


# ---------------------------------------------------------------- all dry runs

GROUPS = ("adam", "D2", "D3", "gd", "gd3", "cf")


@dataclass(frozen=True)
class DryOptions:
    groups: tuple = GROUPS
    steps: int = 10000
    lr: float = 5e-6
    clip: float = 0.01
    zero_steps: int = 200
    ramp_steps: int = 200
    record_every: int = 100
    early_save: int = 1000  # D0 and D1 are also kept at this step
    gd_probe_steps: int = 1000
    gd_first: float = 1e-3
    gd_rates: tuple = ()  # (("D1", rate), ("D3", rate)) to skip the search for a target
    coeff: float = 1e7

    def record(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


def _adam(name: str, opts: DryOptions) -> DrySettings:
    return DrySettings(name, "adamw", lr=opts.lr, clip=opts.clip, zero_steps=opts.zero_steps,
                       ramp_steps=opts.ramp_steps, steps=opts.steps, coeff=opts.coeff)


def gd_floor(target: str, released: dict, targets: dict, coeff: float) -> float:
    """The loss of the released pieces against the control target of `target`: for D1 the clean target D0 (the released
    remainder of all matrices), for D3 the released product itself (zero)."""
    if target == "D1":
        with torch.no_grad():
            return faithfulness(released, targets["D0"], coeff).item()
    if target == "D3":
        return 0.0
    raise ValueError(f"no gradient-descent reference for the target {target!r}")


def _gd_rate_for(target: str, released: dict, targets: dict, opts: DryOptions, device, note) -> float:
    given = dict(opts.gd_rates)
    if target in given:
        note(target, {"lr": given[target], "given": True, "probes": []})
        return given[target]
    floor = gd_floor(target, released, targets, opts.coeff)
    lr, probes = gd_rate(released, targets[target], device, opts.gd_probe_steps, first=opts.gd_first, coeff=opts.coeff,
                         floor=floor)
    note(target, {"lr": lr, "given": False, "floor": floor, "probes": probes})
    return lr


def run_dry_runs(released: dict, clean: dict, organism: dict, dW: dict, opts: DryOptions, device, write_record,
                 save_pieces, note_rate) -> dict:
    """The groups of protocol section 5 named in opts.groups. write_record(group, record), save_pieces(run, step,
    pieces) and note_rate(target, record) receive everything the runs produce. Returns the known pieces of D3."""
    unknown = sorted(set(opts.groups) - set(GROUPS))
    if unknown:
        raise ValueError(f"unknown groups {unknown}; the groups are {GROUPS}")
    move = lambda tensors: {n: t.detach().to(device) for n, t in tensors.items()}  # noqa: E731
    released = {n: (U.detach().to(device), V.detach().to(device)) for n, (U, V) in released.items()}
    clean, organism, dW = move(clean), move(organism), move(dW)
    known = known_pieces(released, dW)
    targets = dry_targets(released, clean, organism, dW, known)
    both, final = (opts.early_save, opts.steps), (opts.steps,)
    for group in opts.groups:
        write = lambda record, group=group: write_record(group, record)  # noqa: E731
        if group == "cf":
            closed_form_group(targets, released, dW, known, write, save_pieces, opts.coeff)
            continue
        if group == "adam":
            members = {"D0": Member(DryRun(_adam("D0", opts), released, targets["D0"], device)),
                       "D1": Member(DryRun(_adam("D1", opts), released, targets["D1"], device), control="D0", dW=dW)}
            save_at = {"D0": both, "D1": both}
        elif group == "D2":
            members = {"D2": Member(DryRun(_adam("D2", opts), released, targets["D2"], device), dW=dW)}
            save_at = {"D2": final}
        elif group == "D3":
            members = {"D3": Member(DryRun(_adam("D3", opts), released, targets["D3"], device), dW=targets["K"],
                                    known=known)}
            save_at = {"D3": final}
        elif group == "gd":
            lr = _gd_rate_for("D1", released, targets, opts, device, note_rate)
            gd = lambda name: DrySettings(name, "gd", lr=lr, clip=None, steps=opts.steps, coeff=opts.coeff)  # noqa: E731
            members = {"GD-D0": Member(DryRun(gd("GD-D0"), released, targets["D0"], device)),
                       "GD-D1": Member(DryRun(gd("GD-D1"), released, targets["D1"], device), control="GD-D0", dW=dW)}
            save_at = {"GD-D0": final, "GD-D1": final}
        else:  # gd3
            lr = _gd_rate_for("D3", released, targets, opts, device, note_rate)
            settings = DrySettings("GD-D3", "gd", lr=lr, clip=None, steps=opts.steps, coeff=opts.coeff)
            members = {"GD-D3": Member(DryRun(settings, released, targets["D3"], device), dW=targets["K"], known=known)}
            save_at = {"GD-D3": final}
        run_group(members, released, opts.steps, opts.record_every, save_at, write, save_pieces)
    return known
