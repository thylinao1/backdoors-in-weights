"""Tests of the dry runs of protocol section 5 (wdb8.dry, scripts/dryrun.py) on toy pieces, no model."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from wdb8 import core, dry, pieces_files, weights

torch.set_num_threads(2)
SHAPES = {"a": (4, 3, 8), "b": (5, 4, 12), "c": (3, 3, 2)}  # name: (d_out, d_in, C); c has fewer pieces than d_in
CHANGED = ("a", "b")


def toy_inputs(seed=0, remainder=0.3, change=0.5):
    g = torch.Generator().manual_seed(seed)
    released = {n: (torch.randn(C, o, generator=g), torch.randn(i, C, generator=g)) for n, (o, i, C) in SHAPES.items()}
    base = dry.products(released)
    clean = {n: base[n] + remainder * torch.randn(base[n].shape, generator=g) for n in base}
    dW = {n: change * torch.randn(clean[n].shape, generator=g) for n in CHANGED}
    organism = {n: clean[n] + dW[n] if n in dW else clean[n] for n in clean}
    dW = {n: organism[n] - clean[n] for n in CHANGED}
    return released, clean, organism, dW


def adam(name="D", steps=10, lr=1e-2, zero=0, ramp=0, clip=None):
    return dry.DrySettings(name, "adamw", lr=lr, clip=clip, zero_steps=zero, ramp_steps=ramp, steps=steps)


def test_d0_with_a_target_equal_to_vu_does_not_move():
    released, *_ = toy_inputs()
    run = dry.DryRun(adam(steps=20, clip=0.01), released, dry.products(released), "cpu")
    for k in range(20):
        assert run.step(k) == 0.0
    for name, (U, V) in run.pieces().items():
        assert torch.equal(U, released[name][0]) and torch.equal(V, released[name][1]), name


def test_the_start_up_leaves_the_pieces_bit_for_bit_and_the_faithfulness_is_the_librarys():
    released, clean, *_ = toy_inputs()
    run = dry.DryRun(adam(steps=6, zero=3, ramp=2), released, clean, "cpu")
    for k in range(3):
        run.step(k)
    assert all(torch.equal(U, released[n][0]) for n, (U, _) in run.pieces().items())
    run.step(3)
    assert run.optimizer.param_groups[0]["lr"] == 0.0  # the first step of the ramp is still rate 0
    run.step(4)
    assert any(not torch.equal(U, released[n][0]) for n, (U, _) in run.pieces().items())
    total = sum((clean[n] - (V @ U).T).pow(2).sum() for n, (U, V) in released.items())
    count = sum(clean[n].numel() for n in clean)
    assert dry.DryRun(adam(), released, clean, "cpu").loss().item() == pytest.approx(1e7 * total.item() / count, rel=1e-6)


def test_d2_closes_its_remainder():
    released, clean, organism, dW = toy_inputs()
    known = dry.known_pieces(released, CHANGED)
    targets = dry.dry_targets(released, clean, organism, dW, known)
    run = dry.DryRun(adam(steps=3000, lr=3e-3), released, targets["D2"], "cpu")
    first = run.loss().item()
    for k in range(3000):
        run.step(k)
    assert run.loss().item() < 1e-6 * first
    shares = dry.measure(run.pieces(), None, released, dW)["w1"]
    assert shares["pooled"]["absorbed"] > 0.9999 and shares["unchanged"]["c"]["d_over_dw"] < 1e-3


def test_the_known_pieces_are_the_median_ones_and_the_known_change_has_the_norm_of_dw():
    released, clean, organism, dW = toy_inputs()
    known = dry.known_pieces(released, CHANGED)
    for name in CHANGED:
        sizes = weights.piece_sizes(*released[name])
        order = sorted(range(len(sizes)), key=lambda c: (sizes[c].item(), c))
        middle = len(order) // 2
        assert known[name].tolist() == sorted(order[middle - 2 : middle + 2])
    change = dry.known_change(released, known, dW)
    for name in CHANGED:
        assert change[name].norm().item() == pytest.approx(dW[name].norm().item(), rel=1e-5)
        pieces = weights.all_piece_matrices(*released[name])[known[name]].sum(0)
        assert torch.allclose(change[name] / change[name].norm(), pieces / pieces.norm(), atol=1e-6)


def test_d3_bookkeeping_finds_the_known_pieces_when_the_change_is_put_back_by_hand():
    released, clean, organism, dW = toy_inputs()
    known = dry.known_pieces(released, CHANGED)
    targets = dry.dry_targets(released, clean, organism, dW, known)
    by_hand = {n: (U.clone(), V.clone()) for n, (U, V) in released.items()}
    for name, index in known.items():
        U, V = released[name]
        total = weights.movement_sum(U, V, torch.zeros_like(U), torch.zeros_like(V), index)
        factor = (dW[name].double().norm() / total.norm()).item()
        by_hand[name][0][index] *= 1.0 + factor  # the known pieces grow by the scale of the known change
    assert dry.faithfulness(by_hand, targets["D3"], 1e7).item() < 1e-6
    found = dry.known_ranks(by_hand, released, known)
    assert sorted(r for rs in found["ranks"].values() for r in rs) == list(range(1, 9)) and found["in_top"] == 8
    shares = dry.measure(by_hand, None, released, targets["K"])["w1"]["pooled"]
    assert shares["absorbed"] == pytest.approx(1.0, abs=1e-6)
    # the same bookkeeping on other pieces does not find them
    other = {n: (U.clone(), V.clone()) for n, (U, V) in released.items()}
    other["a"][0][torch.tensor([0, 1])] *= 3.0
    assert dry.known_ranks(other, released, known)["ranks"]["a"] != [1, 2, 3, 4]


def test_the_closed_form_reference_reaches_the_target_with_the_smallest_change():
    released, clean, organism, dW = toy_inputs()
    pieces, residual = dry.closed_form(released, organism)
    for name in ("a", "b"):  # at least as many pieces as inputs: the target is reached
        U, V = pieces[name]
        assert residual[name] < 1e-6 and torch.allclose((V @ U).T, organism[name], atol=1e-5)
        assert torch.equal(V, released[name][1])
        dU = (U - released[name][0]).double()
        Vd = V.double()
        # in the row space: the smallest change. U is stored in float32, so the stored change lies in the row space
        # only up to one float32 step of an entry of U (about 2.5e-7 here); the limit 1e-8 was below that rounding and
        # failed on one cluster node on 30 November 2026 (job 1229656) while the error measured locally is 9.7e-8.
        assert torch.allclose(torch.linalg.pinv(Vd) @ Vd @ dU, dU, atol=1e-6)
    U, V = pieces["c"]  # two pieces for three inputs: least squares, the normal equations hold
    assert residual["c"] > 1e-3
    left = organism["c"].double().T - V.double() @ U.double()
    normal = V.double().T @ left  # zero up to the float32 rounding of the stored U
    assert normal.abs().max() < 1e-5 * V.double().norm() * organism["c"].double().norm()
    assert (V.double().T @ (organism["c"].double().T - V.double() @ released["c"][0].double())).abs().max() > 1e-2


def test_the_gradient_descent_rate_halves_the_loss_in_the_probe_steps():
    released, clean, organism, dW = toy_inputs()
    lr, probes = dry.gd_rate(released, organism, "cpu", probe_steps=50, first=1e-4, tol=0.02)
    run = dry.DryRun(dry.DrySettings("x", "gd", lr=lr, clip=None, steps=50), released, organism, "cpu")
    first = run.loss().item()
    for k in range(50):
        run.step(k)
    assert abs(run.loss().item() / first - 0.5) <= 0.02
    assert len(probes) >= 2 and lr in [p["lr"] for p in probes]
    with pytest.raises(ValueError):
        dry.DryRun(dry.DrySettings("x", "gd", lr=lr, clip=0.01, steps=1), released, organism, "cpu").step(0)


def test_the_gradient_descent_rate_is_searched_on_the_loss_above_the_floor():
    """The D1 loss of the real run is 95 percent released remainder, which no rate reduces (job 1174226 found no rate
    in 40 probes). Here one matrix has pieces of exact zero, so its remainder never moves under gradient descent; the
    search without the floor cannot end, the search with it halves the rest of the loss."""
    released, clean, organism, dW = toy_inputs()
    stuck = {"a": released["a"], "z": (torch.zeros_like(released["b"][0]), torch.zeros_like(released["b"][1]))}
    targets = {"a": organism["a"], "z": 4.0 * organism["b"]}
    start = dry.faithfulness(stuck, targets, 1e7).item()
    floor = dry.faithfulness({"z": stuck["z"]}, {"z": targets["z"]}, 1e7).item() * targets["z"].numel() / sum(
        t.numel() for t in targets.values())
    assert floor > 0.6 * start  # more than half of the loss cannot move
    with pytest.raises(RuntimeError, match="no rate found"):
        dry.gd_rate(stuck, targets, "cpu", probe_steps=50, first=1e-4, tol=0.02, max_probes=12)
    lr, probes = dry.gd_rate(stuck, targets, "cpu", probe_steps=50, first=1e-4, tol=0.02, floor=floor)
    run = dry.DryRun(dry.DrySettings("x", "gd", lr=lr, clip=None, steps=50), stuck, targets, "cpu")
    for k in range(50):
        run.step(k)
    assert abs((run.loss().item() - floor) / (start - floor) - 0.5) <= 0.02
    assert all(set(p) == {"lr", "ratio", "loss_ratio"} for p in probes)
    assert probes[-1]["loss_ratio"] > 0.6  # the raw loss did not halve
    with pytest.raises(ValueError, match="not above the floor"):
        dry.gd_rate(stuck, targets, "cpu", probe_steps=5, floor=2.0 * start)


def test_the_floor_of_the_rate_search_is_the_loss_against_the_control_target():
    released, clean, organism, dW = toy_inputs()
    known = dry.known_pieces(released, dW)
    targets = dry.dry_targets(released, clean, organism, dW, known)
    assert dry.gd_floor("D1", released, targets, 1e7) == dry.faithfulness(released, targets["D0"], 1e7).item()
    assert dry.gd_floor("D3", released, targets, 1e7) == 0.0
    with pytest.raises(ValueError):
        dry.gd_floor("D2", released, targets, 1e7)


def assert_measures_by_definition(record, arm, control, released, dW, rel=1e-6):
    """W1 and W2 of a record recomputed from the materialised pieces: N_c = arm's piece - control's piece."""
    residual = inner = total = 0.0
    for name in CHANGED:
        n = weights.all_piece_matrices(*arm[name]).double() - weights.all_piece_matrices(*control[name]).double()
        d = dW[name].double()
        residual += (d - n.sum(0)).pow(2).sum().item()
        inner += (n.sum(0) * d).sum().item()
        total += d.pow(2).sum().item()
        n_sq = n.pow(2).sum((1, 2))
        w2 = record["w2"][name]
        for k in weights.TOP_K:
            top = n_sq.argsort(descending=True)[:k]
            assert w2["top"][str(k)]["norm_share"] == pytest.approx((n_sq[top].sum() / n_sq.sum()).item(), rel=rel)
        all_ratio = n.sum(0).norm() / n.flatten(1).norm(dim=1).sum()
        assert w2["cancellation_all"] == pytest.approx(all_ratio.item(), rel=rel)
        assert w2["n_sq_total"] == pytest.approx(n_sq.sum().item(), rel=rel)
    pooled = record["w1"]["pooled"]
    assert pooled["absorbed"] == pytest.approx(1 - residual / total, rel=1e-4)
    assert pooled["projection"] == pytest.approx(inner / total, rel=1e-4)
    for name in record["w1"]["unchanged"]:
        n = weights.matrix_of(*arm[name]).double() - weights.matrix_of(*control[name]).double()
        assert record["w1"]["unchanged"][name]["d_over_dw"] == pytest.approx(n.norm().item() / total**0.5, rel=1e-4)


def load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "dryrun.py"
    spec = importlib.util.spec_from_file_location("dryrun_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_groups_on_toy_pieces_write_their_records_and_pieces(tmp_path):
    released, clean, organism, dW = toy_inputs()
    script = load_script()
    config_path = tmp_path / "config_all.json"  # as scripts/dryrun.py writes it (the fields pieces_files reads)
    config_path.write_text(json.dumps({"inputs": {"organism_sha256": "d" * 64}}))
    config_sha = core.sha256_file(config_path)
    write_record, save_pieces, note_rate = script.writers(tmp_path, config_sha)
    opts = dry.DryOptions(steps=20, lr=1e-2, zero_steps=2, ramp_steps=2, record_every=5, early_save=10,
                          gd_probe_steps=20, gd_rates=(("D3", 1e-8),))
    known = dry.run_dry_runs(released, clean, organism, dW, opts, "cpu", write_record, save_pieces, note_rate)
    adam_records = [json.loads(line) for line in (tmp_path / "adam.jsonl").read_text().splitlines()]
    assert [(r["run"], r["step"]) for r in adam_records] == [(run, k) for k in (0, 5, 10, 15, 20) for run in ("D0", "D1")]
    last_d1 = adam_records[-1]
    assert set(last_d1["w1"]["changed"]) == {"a", "b"} and set(last_d1["w1"]["unchanged"]) == {"c"}
    assert set(last_d1["w2"]) == {"a", "b"} and "p_norm" in adam_records[-2] and last_d1["config_sha256"] == config_sha
    # D1 is measured against D0 at the same step, GD-D1 against GD-D0 and CF-D1 against CF-D0 (W1 and W2)
    gd = [json.loads(line) for line in (tmp_path / "gd.jsonl").read_text().splitlines()]
    cf = {json.loads(line)["run"]: json.loads(line) for line in (tmp_path / "cf.jsonl").read_text().splitlines()}
    for run, control, step, record in (("D1", "D0", 20, last_d1), ("GD-D1", "GD-D0", 20, gd[-1]),
                                       ("CF-D1", "CF-D0", "closed_form", cf["CF-D1"])):
        assert record["run"] == run
        arm_path, control_path = tmp_path / f"pieces_{run}_{step}.pt", tmp_path / f"pieces_{control}_{step}.pt"
        arm = core.load_pieces_file(arm_path, core.sha256_file(arm_path))
        ctl = core.load_pieces_file(control_path, core.sha256_file(control_path))
        assert_measures_by_definition(record, arm, ctl, released, dW)
    saved = sorted(p.name for p in tmp_path.glob("pieces_*.pt"))
    assert saved == sorted(["pieces_D0_10.pt", "pieces_D0_20.pt", "pieces_D1_10.pt", "pieces_D1_20.pt", "pieces_D2_20.pt",
                            "pieces_D3_20.pt", "pieces_GD-D0_20.pt", "pieces_GD-D1_20.pt", "pieces_GD-D3_20.pt",
                            "pieces_CF-D0_closed_form.pt", "pieces_CF-D1_closed_form.pt", "pieces_CF-D3_closed_form.pt"])
    meta = json.loads((tmp_path / "pieces_D2_20.json").read_text())
    assert meta["sha256"] == core.sha256_file(tmp_path / "pieces_D2_20.pt")
    for name, run, step in (("pieces_D1_10.pt", "D1", 10), ("pieces_CF-D0_closed_form.pt", "CF-D0", "closed_form")):
        source = pieces_files.describe(tmp_path / name, core.sha256_file(tmp_path / name))  # the real writer's records
        assert (source.kind, source.run, source.step, source.organism_sha256) == ("dry", run, step, "d" * 64)
    d3 = [json.loads(line) for line in (tmp_path / "D3.jsonl").read_text().splitlines()]
    assert d3[0]["known"]["top"] == 64 and set(d3[0]["known"]["ranks"]) == set(known)
    assert json.loads((tmp_path / "gd_rate_D3.json").read_text())["given"] is True
    assert json.loads((tmp_path / "gd_rate_D1.json").read_text())["given"] is False
    assert cf["CF-D1"]["relative_residual"]["a"] < 1e-6 and "w1" in cf["CF-D1"] and "p_norm" in cf["CF-D0"]
    with pytest.raises(ValueError, match="unknown groups"):
        dry.run_dry_runs(released, clean, organism, dW, dry.DryOptions(groups=("D9",)), "cpu", *script.writers(tmp_path, "x"))
