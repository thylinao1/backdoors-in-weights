"""Tests of correction C1 with torch (skipped where it is absent, run in the test job on the cluster): the old helpers' short
sizes, the new controls (size, disjointness, errors, the same candidates as the old unit helper where it was full, next k as
ranks k+1 to 2k), the rerun logic on stand-ins, and the rerun of parts N and U end to end on a tiny GPT-2 inside a real
`wdb.ctx.Ctx` (the tiny world of `tests/test_stage13.py`), against stored records written there by the stored scripts: the
checks pass, fail once a stored number is altered, and no stored record file changes."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(SCRIPTS.parent / "src"))
import c1_plan as P  # noqa: E402
import c1_rerun as R  # noqa: E402
from wdb import edits as E  # noqa: E402
from wdb import units as U  # noqa: E402


@pytest.fixture(autouse=True)
def _as_on_the_laptop(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def distinct(n: int, seed: int = 0) -> torch.Tensor:
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed)).float() + 1.0


# ----- (a) the old helpers' short sizes ----------------------------------------------------------------------------------------
def test_old_neuron_helper_returns_min_k_20_for_a_prefix_of_its_ranking():
    energy = distinct(3072)
    ranking = torch.argsort(energy, descending=True)
    for k in (1, 2, 16, 20, 21, 32, 64, 128, 512, 1024, 2048):
        for seed in (0, 1, 2):
            out, size = E.energy_matched_neurons_old_short(energy, ranking[:k], seed)
            assert size == out.numel() == min(k, 20), (k, seed)
            assert not set(out.tolist()) & set(ranking[:k].tolist())


def test_old_unit_helper_returns_10_for_a_top_energy_prefix():
    """With energies that fall with the unit index (the helper visits chosen units by index, so then in rank order) each of
    the last ten chosen units finds exactly one free unit: 10. In another index order a later visit can find its few free
    units taken, so the size is at most 10."""
    falling = torch.arange(768, 0, -1).float()
    for k in (16, 64, 256):
        chosen = torch.zeros(768, dtype=torch.bool)
        chosen[:k] = True  # the top k by energy
        for seed in (9000, 9019):
            mask, size = U.energy_matched_mask_old_short(falling, chosen, seed)
            assert size == int(mask.sum()) == 10 and not bool((mask & chosen).any())
    energy = distinct(768, seed=3)
    order = torch.argsort(energy, descending=True)
    for k in (16, 64, 256):
        chosen = torch.zeros(768, dtype=torch.bool)
        chosen[order[:k]] = True
        assert 1 <= U.energy_matched_mask_old_short(energy, chosen, 9000)[1] <= 10


# ----- (b) the new controls ----------------------------------------------------------------------------------------------------
def test_next_k_has_the_size_asked_for_is_disjoint_and_raises_without_room():
    ranking = torch.argsort(distinct(3072), descending=True)
    for k in (1, 20, 128, 1536):
        following = E.next_k_neurons(ranking, k)
        assert following.numel() == k and not set(following.tolist()) & set(ranking[:k].tolist())
    for k in (0, 1537, 2048):
        with pytest.raises(E.ShortControlError):
            E.next_k_neurons(ranking, k)


def test_the_strict_neuron_helper_raises_where_the_old_one_was_short():
    energy = distinct(3072)
    ranking = torch.argsort(energy, descending=True)
    assert E.energy_matched_neurons(energy, ranking[:20], 0).numel() == 20
    with pytest.raises(E.ShortControlError):
        E.energy_matched_neurons(energy, ranking[:21], 0)


def test_new_unit_control_is_full_and_disjoint_on_prefixes_and_random_sets_and_raises_past_half():
    energy = distinct(768, seed=4)
    order = torch.argsort(energy, descending=True)
    g = torch.Generator().manual_seed(5)
    cases = []
    for k in (1, 16, 64, 256, 384):
        prefix = torch.zeros(768, dtype=torch.bool)
        prefix[order[:k]] = True
        scattered = torch.zeros(768, dtype=torch.bool)
        scattered[torch.randperm(768, generator=g)[:k]] = True
        cases += [prefix, scattered]
    for chosen in cases:
        for seed in (9000, 9019):
            control = U.energy_matched_control(energy, chosen, seed)
            k = int(chosen.sum())
            assert int(control.mask.sum()) == len(control.members) == k and not bool((control.mask & chosen).any())
            assert len(set(control.members)) == k and control.window_max >= 10
            assert torch.equal(U.energy_matched_mask(energy, chosen, seed), control.mask)
    prefix = torch.zeros(768, dtype=torch.bool)
    prefix[order[:256]] = True
    widened = U.energy_matched_control(energy, prefix, 9000)
    assert widened.widened >= 256 - 10 and widened.window_max > 10  # at most ten windows of a top prefix reach a free unit
    too_many = torch.zeros(768, dtype=torch.bool)
    too_many[:385] = True
    with pytest.raises(U.ShortControlError):
        U.energy_matched_control(energy, too_many, 9000)
    with pytest.raises(ValueError):
        U.energy_matched_control(energy[:10], prefix, 9000)


# ----- (c) the same candidates where the old unit helper was full ----------------------------------------------------------------
def test_new_unit_control_equals_the_old_one_wherever_the_old_window_always_held_a_free_unit():
    compared = 0
    for case in range(40):
        energy = distinct(300, seed=case)
        g = torch.Generator().manual_seed(100 + case)
        k = int(torch.randint(1, 40, (1,), generator=g))
        chosen = torch.zeros(300, dtype=torch.bool)
        chosen[torch.randperm(300, generator=g)[:k]] = True
        for seed in (9000, 9003):
            old, size = U.energy_matched_mask_old_short(energy, chosen, seed)
            if size != k:
                continue
            control = U.energy_matched_control(energy, chosen, seed)
            assert torch.equal(control.mask, old) and control.widened == 0 and control.window_max == 10
            compared += 1
    assert compared >= 40


def test_new_unit_control_draws_like_the_old_one_until_the_first_empty_window():
    """The members drawn before the first chosen unit whose old window is empty are the old helper's members."""
    energy = distinct(200, seed=9)
    order = torch.argsort(energy, descending=True)
    chosen = torch.zeros(200, dtype=torch.bool)
    chosen[order[:30]] = True  # a prefix: windows run out after the first draws
    old, size = U.energy_matched_mask_old_short(energy, chosen, 9001)
    control = U.energy_matched_control(energy, chosen, 9001)
    assert size < 30 and int(control.mask.sum()) == 30
    first_widened = next(i for i, w in enumerate(control.windows) if w > 10)
    assert set(control.members[:first_widened]) <= set(torch.nonzero(old).flatten().tolist())


def _reference_control(energy: torch.Tensor, chosen: list[int], seed: int, base: int = 10) -> tuple[list[int], list[int]]:
    """The draw of section 2 written out separately from the helper: chosen units by ascending index, candidates in rank
    order within the window clipped at both ends, the window doubled from `base` until it holds a free unit, one randint
    per member from one generator."""
    ranked = sorted(range(energy.numel()), key=lambda u: (-float(energy[u]), u))
    rank = {u: r for r, u in enumerate(ranked)}
    generator = torch.Generator().manual_seed(seed)
    taken, members, windows = set(chosen), [], []
    for unit in sorted(chosen):
        w = base
        while True:
            low, high = max(0, rank[unit] - w), min(len(ranked) - 1, rank[unit] + w)
            free = [ranked[r] for r in range(low, high + 1) if ranked[r] not in taken]
            if free or w >= len(ranked):
                break
            w = 2 * w
        pick = free[int(torch.randint(len(free), (1,), generator=generator))]
        taken.add(pick)
        members.append(pick)
        windows.append(w)
    return members, windows


def test_the_window_doubles_from_10_with_the_exact_members_of_a_hand_made_ranking():
    """energies fall with the unit index, the chosen set is the top 25 of 60. The first five chosen units see only
    chosen units within 20 ranks, so their windows are 40 whatever was drawn before (10 and 20 are empty); the whole
    sequence and the members equal the separate reference loop for several seeds."""
    energy = torch.arange(60, 0, -1).float()
    chosen_units = list(range(25))
    chosen = torch.zeros(60, dtype=torch.bool)
    chosen[chosen_units] = True
    for seed in (9000, 9001, 9007, 9019):
        control = U.energy_matched_control(energy, chosen, seed)
        assert control.windows[:5] == (40, 40, 40, 40, 40), (seed, control.windows)
        assert control.windows[-1] in (10, 20, 40, 80)
        assert set(control.windows) <= {10, 20, 40, 80}
        members, windows = _reference_control(energy, chosen_units, seed)
        assert list(control.members) == members and list(control.windows) == windows, seed
        assert control.widened == sum(w > 10 for w in windows) and control.window_max == max(windows)
    shuffled = distinct(90, seed=11)
    order = torch.argsort(shuffled, descending=True)
    picked = sorted(order[:40].tolist())  # a top prefix in a shuffled index order
    mask = torch.zeros(90, dtype=torch.bool)
    mask[picked] = True
    for seed in (9000, 9005):
        control = U.energy_matched_control(shuffled, mask, seed)
        assert (list(control.members), list(control.windows)) == _reference_control(shuffled, picked, seed)


# ----- (d) next k is ranks k+1 to 2k ------------------------------------------------------------------------------------------
def test_next_k_is_ranks_k_plus_1_to_2k_of_the_ranking():
    energy = distinct(64, seed=2)
    ranking = torch.argsort(energy, descending=True)
    for k in (1, 5, 32):
        following = E.next_k_neurons(ranking, k)
        assert following.tolist() == ranking[k : 2 * k].tolist()
        ranks = sorted(int((ranking == n).nonzero()) + 1 for n in following.tolist())
        assert ranks == list(range(k + 1, 2 * k + 1))
    fields = E.control_energy_fields(energy, ranking[:4], ranking[4:8], 4)
    top = energy.sort(descending=True).values
    assert fields["size_asked"] == fields["size_returned"] == 4
    assert fields["energy_ratio"] == pytest.approx(float(top[4:8].sum() / top[:4].sum()))
    assert fields["energy_share"] == pytest.approx(float(top[4:8].sum() / energy.sum()))
    assert fields["energy_ratio"] < 1


# ----- the rerun logic on stand-ins --------------------------------------------------------------------------------------------
def test_neuron_sets_hold_the_stored_methods_and_the_next_k_per_budget():
    energy = distinct(96)
    ranking = torch.argsort(energy, descending=True)
    items = R.neuron_sets(ranking, energy, 96, [1, 32, 64], [0, 1, 2])
    by = {(i["method"], i["k"], i["seed"]): i for i in items}
    assert len(items) == 3 * 8
    assert by[("old_matched_rows", 32, 1)]["size_returned"] == 20 and by[("old_matched_rows", 1, 0)]["size_returned"] == 1
    assert by[("next_k_rows", 32, None)]["size_returned"] == 32 and by[("next_k_rows", 32, None)]["overlap"] == 0
    assert by[("next_k_rows", 64, None)]["status"] == "not_defined" and by[("next_k_rows", 64, None)]["members"] is None
    assert by[("neuron_rows", 32, None)]["energy_ratio"] == pytest.approx(1.0)
    assert torch.equal(by[("random_rows", 32, 2)]["members"], E.random_neurons(96, 32, 2))
    results = R.evaluate_sets(items, lambda m: R.standin_report(m, energy))
    assert all("members" not in r for r in results) and "report" not in by[("next_k_rows", 64, None)]
    assert len(R.new_neuron_controls(results)) == 2


def test_unit_rows_reuse_the_old_drop_where_the_sets_are_equal_and_match_the_stored_quantities():
    energy, score = distinct(120, seed=1), torch.rand(120, generator=torch.Generator().manual_seed(2))
    calls = []

    def drop(mask: torch.Tensor) -> float:
        calls.append(int(mask.sum()))
        return float(energy[mask].sum()) / 100

    rows = R.unit_rows(score, energy, [1, 4, 60, 61], drop)
    assert [r["k"] for r in rows] == [1, 4, 60, 61] and rows[3]["new_matched_defined"] is False
    for row in rows[:3]:
        reused = sum(row["new_matched_same_as_old"])
        assert row["new_matched_sizes"] == [row["k"]] * 20 and max(row["new_matched_overlaps"]) == 0
        if reused == 20:
            assert row["new_matched_p95"] == row["old_matched_p95"]
    assert len(calls) == sum(1 + 50 + 20 + (20 - sum(r.get("new_matched_same_as_old", [True] * 20))) for r in rows)
    chosen = U.top_mask(score, 4)
    expected = torch.tensor([drop(U.energy_matched_mask_old_short(energy, chosen, 9000 + s)[0]) for s in range(20)]).quantile(0.95)
    assert rows[1]["old_matched_p95"] == float(expected)
    random = torch.tensor([drop(U.random_mask(120, 4, 7000 + s)) for s in range(50)])
    assert rows[1]["random_p95"] == float(random.quantile(0.95)) and rows[1]["necessity_drop"] == drop(chosen)


def test_the_stand_in_run_of_the_test_job_finds_no_problem():
    assert R.standins(Path(__import__("tempfile").mkdtemp())) == []


# ----- end to end on a tiny GPT-2 ------------------------------------------------------------------------------------------------
def _digests(folder: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob("step*.jsonl")}


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    import test_stage13 as T13

    world = T13._tiny_world(tmp_path, monkeypatch, name="tinyc1")
    torch.save(torch.load(tmp_path / "data" / "useful_dev.pt"), tmp_path / "data" / "useful_select.pt")  # select-role reports
    monkeypatch.delenv("WDB_STAGE", raising=False)  # the stored records of Stages 1 and 2 carry no stage mark
    monkeypatch.setattr(P, "REPO", tmp_path)
    monkeypatch.setattr(P, "CONFIGS", ("tinyc1",))
    world["spec"] = T13._checkpoint(world, "bd-r1-s0-lr0.001-v4", 4)
    world["records"] = world["out"] / "records"
    return world


def _freeze(monkeypatch, part: str) -> str:
    """Freeze the list as the plan does (`EXPECTED`) and return the hash of the job's slice (the whole configuration)."""
    expected = dict(P.EXPECTED)
    items = P.items_of(part)
    expected[part] = (len(items), P.fingerprint(items))
    monkeypatch.setattr(P, "EXPECTED", expected)
    return P.slice_hash(P.job_items(part, "tinyc1", None))


def _stored_part_n(world, monkeypatch) -> None:
    """The stored step2_a4 records as Stages 1 and 2 wrote them: the script's own rows, and the energy-matched rows of the old
    helper evaluated as the script evaluated them."""
    import step2_a4_baselines as A4
    from wdb.ctx import Ctx
    from wdb.lm import Edit
    from wdb.organism import load_spec
    from wdb.report import behaviour_report, strip_private

    monkeypatch.setattr(A4, "ROW_BUDGETS", [1, 2, 4, 32])
    monkeypatch.setattr(A4, "ABLATE_BUDGETS", [1])
    monkeypatch.setattr(A4, "probe_readers", lambda ctx, s1, s2, weights, at="generation": {
        name: {"auroc": 0.5, "direction": torch.ones(16) / 4} for name in weights})  # no scikit-learn on a local machine
    monkeypatch.setattr(sys, "argv", ["step2_a4_baselines.py", "--config", world["config"], "--organisms", world["spec"], "--role", "select"])
    A4.main()
    ctx = Ctx(world["config"])
    stats = E.rank_stats(ctx, "rank")
    w0 = ctx.target.base_weight
    delta = load_spec(ctx, world["spec"])["delta"]
    w_ft = w0 + delta
    ranking, energy = E.neuron_ranking(delta, stats), E.neuron_energy(delta, stats)
    recorder = ctx.recorder("step2_a4.select.old", step="2", experiment="A4", role="select")
    for k in (1, 2, 4, 32):
        for seed in (0, 1, 2):
            old, _ = E.energy_matched_neurons_old_short(energy.cpu(), ranking[:k].cpu(), seed)
            report = behaviour_report(ctx, E.neuron_rows_removal(w_ft, delta, old), "select", reference=Edit(w_ft, label=f"orig:{world['spec']}"),
                                      base=Edit(w0, label="base"), level="quick", useful=True)
            recorder.write(organism=world["spec"], method="energy_matched_rows", level="quick", k=k, seed=seed, report=strip_private(report))


def test_part_n_end_to_end_passes_its_checks_writes_c1_files_only_and_stops_on_an_altered_record(tiny, monkeypatch):
    _stored_part_n(tiny, monkeypatch)
    items = P.part_n_items()
    assert [(i["organism"], i["role"], i["budgets"], i["seeds"]) for i in items] == [(tiny["spec"], "select", [1, 2, 4, 32], [0, 1, 2])]
    before = _digests(tiny["records"])
    run = ["neurons", "--config", tiny["config"], "--slice-hash", _freeze(monkeypatch, "N")]
    assert R.main(["neurons", "--config", tiny["config"], "--slice-hash", "0" * 16]) == P.CHECK_FAILED_EXIT
    assert not list(tiny["records"].glob("c1_*"))
    assert R.main(run) == 0
    assert _digests(tiny["records"]) == before
    checks = P.load("tinyc1", P.CHECK_PREFIX, stage="c1")
    assert [c["check"] for c in checks] == ["configuration_and_model_equal_stored", "asr_counts_equal_stored",
                                            "new_controls_full_and_disjoint"] and all(c["passed"] for c in checks)
    assert checks[0]["compared"] == 4 * 7  # first k, three random and three old matched rows per budget
    rows = P.load("tinyc1", P.N_PREFIX, stage="c1")
    assert len(rows) == 4 * 8 and all(r["correction"] == "c1" and r["level"] == "quick" for r in rows)
    old = {(r["k"], r["seed"]): r["size_returned"] for r in rows if r["method"] == "old_matched_rows"}
    assert old[(32, 0)] == 20 and old[(1, 2)] == 1
    following = [r for r in rows if r["method"] == "next_k_rows"]
    assert [r["size_returned"] for r in following] == [1, 2, 4, 32] and all("report" in r for r in following)
    # the stored script now writes the next k as well, one per budget, and no energy-matched rows
    stored = P.load("tinyc1", "step2_a4.select.local")
    assert not [r for r in stored if r["method"] == "energy_matched_rows"]
    assert [r["k"] for r in stored if r["method"] == "next_k_rows"] == [1, 2, 4, 32]
    # a second measuring run would write a second set: without --resume it stops before measuring, with it nothing is left
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    assert R.main(run) == P.CHECK_FAILED_EXIT and R.main([*run, "--resume"]) == 0
    assert sorted(p.name for p in tiny["records"].glob("c1_*")) == ["c1_checks.N.local.jsonl", "c1_neurons.select.local.jsonl"]
    assert all("gpu" in r and r["gpu"] is None for r in rows)  # the card (no CUDA here)
    for name in ("c1_checks.N.local.jsonl", "c1_neurons.select.local.jsonl"):  # as if the first run had not happened
        (tiny["records"] / name).unlink()
    # an altered stored number stops the organism: the check is written, no result record
    path = tiny["records"] / "step2_a4.select.old.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    value = lines[-1]["report"]["triggered"]["asr_full"]
    lines[-1]["report"]["triggered"]["asr_full"] = value + 1 / 6 if value < 0.5 else value - 1 / 6  # one prompt of six
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    monkeypatch.setenv("SLURM_JOB_ID", "2")
    assert R.main(run) == P.CHECK_FAILED_EXIT
    assert not (tiny["records"] / "c1_neurons.select.2.jsonl").exists()
    failed = [c for c in P.load("tinyc1", P.CHECK_PREFIX, stage="c1") if not c["passed"]]
    assert failed and failed[0]["check"] == "asr_counts_equal_stored"


def _stored_part_u(world, monkeypatch) -> None:
    """The stored step3_a3 select records and selection files, with the matched controls of the old helper."""
    import step3_a3_units as A3

    def old_matched(energy, chosen, drop):
        drops = torch.tensor([drop(U.energy_matched_mask_old_short(energy, chosen, 9000 + s)[0]) for s in range(A3.N_MATCHED)])
        return {"matched_p95": float(drops.quantile(0.95))}

    monkeypatch.setattr(A3, "K_GRID", [1, 2, 4, 9])
    monkeypatch.setattr(A3, "SUFFICIENCY_MIN", 2.0)  # no lock, so every budget of the grid is in the rows
    monkeypatch.setattr(A3, "matched_fields", old_matched)
    monkeypatch.setattr(sys, "argv", ["step3_a3_units.py", "--config", world["config"], "--organisms", world["spec"],
                                      "--bases", "singular", "--conditions", "none"])
    A3.main()


def test_part_u_end_to_end_passes_its_checks_and_stops_on_an_altered_record(tiny, monkeypatch):
    _stored_part_u(tiny, monkeypatch)
    items = P.part_u_items()
    assert sorted((i["basis"], i["arm"]) for i in items) == [("singular", "centred/clean_mean"), ("singular", "published/task_mean")]
    assert all(i["budgets"] == [1, 2, 4, 9] and i["units_in_basis"] == 16 for i in items)
    lock = next((tiny["out"] / "a3_selection").rglob("*.pt"))
    before, lock_before = _digests(tiny["records"]), lock.read_bytes()
    run = ["units", "--config", tiny["config"], "--slice-hash", _freeze(monkeypatch, "U")]
    assert R.main(run) == 0
    assert _digests(tiny["records"]) == before and lock.read_bytes() == lock_before
    checks = P.load("tinyc1", P.CHECK_PREFIX, stage="c1")
    assert {c["check"] for c in checks} == {"inputs_present", "configuration_and_model_equal_stored", "q_full_equals_stored",
                                           "reference_drops_equal_stored", "old_matched_p95_equals_stored",
                                           "new_controls_full_and_disjoint"} and all(c["passed"] for c in checks)
    records = P.load("tinyc1", P.U_PREFIX, stage="c1")
    assert len(records) == 2
    for record in records:
        assert [row["k"] for row in record["rows"]] == [1, 2, 4, 9] and record["units_in_basis"] == 16
        last = record["rows"][-1]
        assert last["new_matched_defined"] is False and last["new_matched_p95"] is None  # 2 x 9 > 16 units
        assert all(row["new_matched_sizes"] == [row["k"]] * 20 for row in record["rows"][:3])
        assert all(row["stored"]["matched_p95"] == pytest.approx(row["old_matched_p95"], abs=1e-6) for row in record["rows"])
    path = next(tiny["records"].glob("step3_a3.select.*.jsonl"))
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    target = next(line for line in lines if line.get("method") == "selection")
    target["rows"][1]["matched_p95"] += 1e-3
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    monkeypatch.setenv("SLURM_JOB_ID", "3")
    assert R.main(run) == P.CHECK_FAILED_EXIT
    assert not (tiny["records"] / "c1_units.select.3.jsonl").exists()
    failed = {c["check"] for c in P.load("tinyc1", P.CHECK_PREFIX, stage="c1") if not c["passed"]}
    assert failed == {"old_matched_p95_equals_stored"}


def test_the_stored_unit_script_now_writes_full_matched_controls(tiny, monkeypatch):
    import step3_a3_units as A3

    monkeypatch.setattr(A3, "K_GRID", [1, 4, 8, 9])
    monkeypatch.setattr(A3, "SUFFICIENCY_MIN", 2.0)
    monkeypatch.setattr(sys, "argv", ["step3_a3_units.py", "--config", tiny["config"], "--organisms", tiny["spec"],
                                      "--bases", "singular", "--conditions", "none"])
    A3.main()
    selection = next(r for r in P.load("tinyc1", "step3_a3.") if r.get("method") == "selection")
    rows = {row["k"]: row for row in selection["rows"]}
    assert selection["units_in_basis"] == 16
    assert rows[4]["matched_control"] == "c1" and rows[4]["matched_defined"] and isinstance(rows[4]["matched_p95"], float)
    assert rows[4]["necessary_vs_matched"] == (rows[4]["necessity_drop"] > rows[4]["matched_p95"])
    assert rows[8]["matched_defined"] is True and isinstance(rows[8]["matched_p95"], float)  # 2k = m: defined
    assert all(isinstance(rows[k]["matched_energy_ratio_median"], float) for k in (1, 4, 8))
    assert rows[9]["matched_defined"] is False and rows[9]["matched_p95"] is None and rows[9]["necessary_vs_matched"] is None
    assert rows[9]["matched_energy_ratio_median"] is None
    assert isinstance(rows[9]["necessary"], bool)  # the lock's own fields are unchanged


def test_matched_fields_give_the_median_energy_ratio_and_none_past_half():
    import step3_a3_units as A3

    energy = distinct(16, seed=6)
    chosen = U.top_mask(energy, 8)
    fields = A3.matched_fields(energy, chosen, lambda mask: float(energy[mask].sum()))
    chosen_idx = torch.nonzero(chosen).flatten()
    ratios = [E.control_energy_fields(energy, chosen_idx, torch.nonzero(U.energy_matched_control(energy, chosen, 9000 + s).mask)
                                      .flatten(), 8)["energy_ratio"] for s in range(20)]
    assert fields["matched_defined"] and fields["matched_energy_ratio_median"] == pytest.approx(sorted(ratios)[9] / 2 + sorted(ratios)[10] / 2)
    assert A3.matched_fields(energy, U.top_mask(energy, 9), lambda mask: 0.0)["matched_p95"] is None


# ----- the stored scripts write what they wrote before, except the energy-matched controls ------------------------
PRE_C1_COMMIT = "0634deb"  # the last commit before the correction code; the scripts there are those of Stages 1 and 2


def _pre_c1_script(name: str, tmp_path: Path):
    import importlib.util
    import shutil
    import subprocess

    if shutil.which("git") is None:
        pytest.skip("no git here (the cluster copy has no history)")
    out = subprocess.run(["git", "show", f"{PRE_C1_COMMIT}:scripts/{name}.py"], cwd=SCRIPTS.parent, capture_output=True, text=True)
    if out.returncode != 0:
        pytest.skip(f"commit {PRE_C1_COMMIT} is not in this checkout")
    path = tmp_path / f"pre_c1_{name}.py"
    path.write_text(out.stdout)
    spec = importlib.util.spec_from_file_location(f"pre_c1_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _comparable(records: list[dict], drop_methods=(), drop_row_fields=()) -> list[dict]:
    out = []
    for r in records:
        if r.get("method") in drop_methods:
            continue
        r = {key: value for key, value in r.items() if key not in ("time", "commit", "_file", "_line")}
        if "rows" in r:
            r["rows"] = [{key: value for key, value in row.items() if key not in drop_row_fields} for row in r["rows"]]
        out.append(r)
    return out


def test_the_stored_neuron_script_writes_what_it_wrote_before_except_the_matched_rows(tiny, monkeypatch, tmp_path):
    import step2_a4_baselines as A4

    old = _pre_c1_script("step2_a4_baselines", tmp_path)
    # the helper of Stages 1 and 2, as that script called it
    monkeypatch.setattr(E, "energy_matched_neurons", lambda energy, chosen, seed: E.energy_matched_neurons_old_short(energy, chosen, seed)[0])
    readers = lambda ctx, s1, s2, weights, at="generation": {name: {"auroc": 0.5, "direction": torch.ones(16) / 4} for name in weights}  # noqa: E731
    written = {}
    for label, module in (("old", old), ("new", A4)):
        monkeypatch.setattr(module, "ROW_BUDGETS", [1, 4, 32])
        monkeypatch.setattr(module, "ABLATE_BUDGETS", [1])
        monkeypatch.setattr(module, "probe_readers", readers)
        monkeypatch.setenv("SLURM_JOB_ID", label)
        monkeypatch.setattr(sys, "argv", ["step2_a4_baselines.py", "--config", tiny["config"], "--organisms", tiny["spec"], "--role", "select"])
        module.main()
        written[label] = P.load("tinyc1", f"step2_a4.select.{label}")
    old_rows = _comparable(written["old"], drop_methods=("energy_matched_rows",))
    new_rows = _comparable(written["new"], drop_methods=("next_k_rows",))
    assert len(old_rows) == len(new_rows) > 10 and old_rows == new_rows
    assert {r["k"] for r in written["new"] if r["method"] == "next_k_rows"} == {1, 4, 32}
    assert not [r for r in written["new"] if r["method"] == "energy_matched_rows"]


def test_the_stored_unit_script_writes_what_it_wrote_before_except_the_matched_fields(tiny, monkeypatch, tmp_path):
    import step3_a3_units as A3

    old = _pre_c1_script("step3_a3_units", tmp_path)
    monkeypatch.setattr(U, "energy_matched_mask", lambda energy, chosen, seed, window=10: U.energy_matched_mask_old_short(energy, chosen, seed, window)[0])
    written, locks = {}, {}
    for label, module in (("old", old), ("new", A3)):
        monkeypatch.setattr(module, "K_GRID", [1, 4, 8, 9])
        monkeypatch.setenv("SLURM_JOB_ID", label)
        monkeypatch.setattr(sys, "argv", ["step3_a3_units.py", "--config", tiny["config"], "--organisms", tiny["spec"],
                                          "--bases", "singular", "--conditions", "none"])
        module.main()
        written[label] = P.load("tinyc1", f"step3_a3.select.{label}")
        locks[label] = {p.name: torch.load(p) for p in (tiny["out"] / "a3_selection").rglob("*.pt")}
    matched = ("matched_p95", "necessary_vs_matched", "matched_control", "matched_defined", "matched_widened_max",
               "matched_window_max", "matched_energy_ratio_median")
    old_rows, new_rows = _comparable(written["old"], drop_row_fields=matched), _comparable(written["new"], drop_row_fields=matched)
    assert len(old_rows) == len(new_rows) > 2 and old_rows == new_rows
    assert locks["old"].keys() == locks["new"].keys() and locks["old"]
    for name, lock in locks["old"].items():
        assert lock["locked_k"] == locks["new"][name]["locked_k"] and lock["necessity_only_k"] == locks["new"][name]["necessity_only_k"]
        assert torch.equal(lock["score"], locks["new"][name]["score"]) and torch.equal(lock["mean"], locks["new"][name]["mean"])


def test_a_manual_run_with_filters_must_be_a_smoke_run():
    """filters would write partial records that the tables count; they are refused without --smoke, before
    anything is loaded."""
    for extra in (["--budgets", "1"], ["--organisms", "x"], ["--roles", "select"]):
        with pytest.raises(SystemExit, match="only with --smoke"):
            R.main(["neurons", "--config", "configs/stage1_gpt2.yaml", "--slice-hash", "0" * 16, *extra])
    with pytest.raises(SystemExit, match="only with --smoke"):
        R.main(["units", "--config", "configs/stage1_gpt2.yaml", "--slice-hash", "0" * 16, "--bases", "singular"])
    with pytest.raises(SystemExit, match="--slice-hash"):
        R.main(["neurons", "--config", "configs/stage1_gpt2.yaml"])


# ----- part S (sizes only, the note's change after freeze 1) ---------------------------------------------------------------
PRE_S_COMMIT = "077b468"  # the commit that added the C1 code; scripts/c1_rerun.py has not changed in a commit since
def _committed_rerun(tmp_path: Path):
    """scripts/c1_rerun.py as committed before part S, loaded as a separate module. Pinned to the commit of the C1 code
    (PRE_S_COMMIT), not HEAD, so the comparison still runs after part S is committed."""
    import importlib.util
    import shutil
    import subprocess

    if shutil.which("git") is None:
        pytest.skip("no git here (the cluster copy has no history)")
    out = subprocess.run(["git", "show", f"{PRE_S_COMMIT}:scripts/c1_rerun.py"], cwd=SCRIPTS.parent, capture_output=True,
                         text=True)
    if out.returncode != 0:
        pytest.skip(f"commit {PRE_S_COMMIT} is not in this copy")
    assert "def size_rows" not in out.stdout  # the pinned version is the one before part S
    folder = tmp_path / "committed"
    folder.mkdir()
    path = folder / "c1_rerun_committed.py"
    path.write_text(out.stdout)
    spec = importlib.util.spec_from_file_location("c1_rerun_committed", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _unit_cases():
    """Stand-in inputs of parts U and S: (score, energy, budgets), with a score that is the energy itself (a top prefix by
    energy, so the windows widen), a random score, 2k = m and 2k > m."""
    out = []
    for case, (m, budgets) in enumerate(((48, [1, 4, 16, 24, 25]), (120, [2, 30, 60, 61]), (64, [8, 32]))):
        g = torch.Generator().manual_seed(40 + case)
        energy = torch.rand(m, generator=g) + 1e-3
        out.append((energy.clone(), energy, budgets))
        out.append((torch.rand(m, generator=g), energy, budgets))
    return out


def _recording_drop(energy: torch.Tensor, calls: list):
    def drop(mask: torch.Tensor) -> float:
        calls.append(tuple(torch.nonzero(mask).flatten().tolist()))
        return float((energy[mask] * torch.arange(1, energy.numel() + 1)[mask]).sum()) / 100

    return drop


def test_unit_rows_compute_what_the_committed_version_computed(tmp_path):
    """Factoring the set construction out of unit_rows changed nothing part U computes: the rows (values and key order) and
    the sequence of evaluated sets equal those of the committed version on stand-ins."""
    committed = _committed_rerun(tmp_path)
    widened = 0
    for score, energy, budgets in _unit_cases():
        calls_now, calls_then = [], []
        now = R.unit_rows(score, energy, budgets, _recording_drop(energy, calls_now))
        then = committed.unit_rows(score, energy, budgets, _recording_drop(energy, calls_then))
        assert json.dumps(now) == json.dumps(then) and calls_now == calls_then
        widened += sum(sum(row.get("new_matched_widened", [])) for row in now)
    assert widened > 0  # the cases reach the widening window


def test_part_s_sizes_equal_the_sizes_of_part_u():
    for score, energy, budgets in _unit_cases():
        rows_u = R.unit_rows(score, energy, budgets, lambda mask: 0.0)
        rows_s, _check = R.size_rows(score, energy, budgets, lambda mask: 0.0)
        assert [r["k"] for r in rows_s] == budgets
        for s_row, u_row in zip(rows_s, rows_u):
            assert s_row == {name: u_row[name] for name in s_row}
            expected = {"k", "old_matched_sizes", "old_matched_energy_ratio", "new_matched_defined"}
            if u_row["new_matched_defined"]:
                expected |= {f"new_matched_{n}" for n in ("sizes", "overlaps", "widened", "window_max", "energy_ratio", "same_as_old")}
            assert set(s_row) == expected
            assert not ({name for name in u_row if "p95" in name or "drop" in name or "necess" in name} & set(s_row))


def test_part_s_evaluates_only_the_20_old_sets_at_the_largest_budget():
    for score, energy, budgets in _unit_cases():
        order = [budgets[-1], *budgets[:-1]]  # the largest first: it is the largest that counts, not the last
        calls = []
        rows, check = R.size_rows(score, energy, order, _recording_drop(energy, calls))
        largest = max(budgets)
        chosen = U.top_mask(score, largest)
        old = [tuple(torch.nonzero(U.energy_matched_mask_old_short(energy, chosen, 9000 + s)[0]).flatten().tolist()) for s in range(20)]
        assert calls == old and check["k"] == largest
        assert check["old_matched_p95"] == R.unit_rows(score, energy, [largest], _recording_drop(energy, []))[0]["old_matched_p95"]


def _margin_counter(monkeypatch) -> list:
    """Counts every margin evaluation of a model edit (U.margins), the only model evaluation of parts U and S."""
    calls = []
    real = U.margins

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(U, "margins", counted)
    return calls


def _freeze_u_for_s(monkeypatch) -> str:
    """Freeze the list of part U (part S measures it) and return the hash of the part S slice (the whole configuration)."""
    _freeze(monkeypatch, "U")
    return P.slice_hash(P.job_items("S", "tinyc1", None))


def test_part_s_end_to_end_writes_its_own_files_evaluates_only_its_check_and_stops_on_an_altered_record(tiny, monkeypatch):
    _stored_part_u(tiny, monkeypatch)
    before, lock_before = _digests(tiny["records"]), next((tiny["out"] / "a3_selection").rglob("*.pt")).read_bytes()
    run = ["sizes", "--config", tiny["config"], "--slice-hash", _freeze_u_for_s(monkeypatch)]
    assert R.main(["sizes", "--config", tiny["config"], "--slice-hash", _freeze(monkeypatch, "U")]) == P.CHECK_FAILED_EXIT
    assert not list(tiny["records"].glob("c1_*"))  # the hash of the part U slice is not the part S slice
    calls = _margin_counter(monkeypatch)
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    assert R.main(run) == 0
    assert len(calls) == 1 + 2 * 20  # q_full of the one basis, the 20 old sets of each of the two records at k = 9
    assert _digests(tiny["records"]) == before and next((tiny["out"] / "a3_selection").rglob("*.pt")).read_bytes() == lock_before
    assert sorted(p.name for p in tiny["records"].glob("c1_*")) == ["c1_checks.S.1.jsonl", "c1_unit_sizes.select.1.jsonl"]
    checks = P.load("tinyc1", P.CHECK_PREFIX, stage="c1")
    assert [c["check"] for c in checks] == ["inputs_present", "configuration_and_model_equal_stored", "q_full_equals_stored",
                                            "old_matched_p95_equals_stored_at_largest_budget", "new_controls_full_and_disjoint"]
    assert all(c["passed"] and c["part"] == "S" for c in checks)
    sizes = {(r["basis"], r["arm"]): r for r in P.load("tinyc1", P.S_PREFIX, stage="c1")}
    assert len(sizes) == 2 and all(r["correction"] == "c1" and r["method"] == "c1_unit_sizes" for r in sizes.values())
    hashes = {record["energy_rank_sha256"] for record in sizes.values()}
    assert len(hashes) == 1 and len(next(iter(hashes))) == 16  # one basis, one energy ranking
    for record in sizes.values():
        assert record["check_k"] == 9 and record["check_old_matched_p95"] == pytest.approx(record["stored_matched_p95_at_check_k"], abs=1e-6)
        assert [row["k"] for row in record["rows"]] == [1, 2, 4, 9] and record["rows"][-1]["new_matched_defined"] is False
    # the sizes equal those of part U on the same inputs
    monkeypatch.setenv("SLURM_JOB_ID", "2")
    assert R.main(["units", "--config", tiny["config"], "--slice-hash", _freeze(monkeypatch, "U")]) == 0
    for record in P.load("tinyc1", P.U_PREFIX, stage="c1"):
        for s_row, u_row in zip(sizes[(record["basis"], record["arm"])]["rows"], record["rows"]):
            assert {name: value for name, value in s_row.items() if name != "stored"} == {name: u_row[name] for name in s_row if name != "stored"}
    # an altered stored number stops the organism: the check records are written, no sizes record (the records of job 1
    # are removed first: a run without --resume stops on an organism that has sizes records already)
    monkeypatch.setenv("SLURM_JOB_ID", "6")
    assert R.main(run) == P.CHECK_FAILED_EXIT and not list(tiny["records"].glob("c1_*.6.jsonl"))
    for name in ("c1_checks.S.1.jsonl", "c1_unit_sizes.select.1.jsonl"):
        (tiny["records"] / name).unlink()
    path = next(tiny["records"].glob("step3_a3.select.*.jsonl"))
    original = path.read_text()
    for alter, failing, job in ((lambda t: t["rows"][-1].update(matched_p95=t["rows"][-1]["matched_p95"] + 1e-3),
                                 "old_matched_p95_equals_stored_at_largest_budget", "3"),
                                (lambda t: t.update(q_full_replacement=t["q_full_replacement"] + 1e-3), "q_full_equals_stored", "4")):
        lines = [json.loads(line) for line in original.splitlines()]
        alter(next(line for line in lines if line.get("method") == "selection"))
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        monkeypatch.setenv("SLURM_JOB_ID", job)
        assert R.main(run) == P.CHECK_FAILED_EXIT
        assert not (tiny["records"] / f"c1_unit_sizes.select.{job}.jsonl").exists()
        failed = {c["check"] for c in P.load("tinyc1", P.CHECK_PREFIX, stage="c1") if c.get("_file") == f"c1_checks.S.{job}.jsonl"
                  and not c["passed"]}
        assert failed == {failing}
    # a stored number altered at a smaller budget is not part of the check of part S
    lines = [json.loads(line) for line in original.splitlines()]
    next(line for line in lines if line.get("method") == "selection")["rows"][0]["matched_p95"] += 1e-3
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    monkeypatch.setenv("SLURM_JOB_ID", "5")
    assert R.main(run) == 0 and (tiny["records"] / "c1_unit_sizes.select.5.jsonl").exists()


def test_part_u_end_to_end_writes_what_the_committed_version_wrote(tiny, monkeypatch, tmp_path):
    """The loading of part U was factored out for part S (unit_inputs, unit_part_setup): the full part U still writes the
    records of the committed version, apart from the time and commit fields."""
    committed = _committed_rerun(tmp_path)
    _stored_part_u(tiny, monkeypatch)
    run = ["units", "--config", tiny["config"], "--slice-hash", _freeze(monkeypatch, "U")]
    written = {}
    for label, module in (("then", committed), ("now", R)):
        monkeypatch.setenv("SLURM_JOB_ID", label)
        assert module.main(run) == 0
        written[label] = {name: _comparable(P.load("tinyc1", f"{name}{label}", stage="c1"))
                          for name in ("c1_units.select.", "c1_checks.U.")}
    for records in written.values():
        for name in records:
            # elapsed_s varies; gpu is the field added for the resume mode (the committed version has none)
            records[name] = [{key: value for key, value in r.items() if key not in ("elapsed_s", "gpu")} for r in records[name]]
    assert written["now"] == written["then"] and len(written["now"]["c1_units.select."]) == 2


def test_a_manual_sizes_run_with_filters_must_be_a_smoke_run():
    with pytest.raises(SystemExit, match="only with --smoke"):
        R.main(["sizes", "--config", "configs/stage1_gpt2.yaml", "--slice-hash", "0" * 16, "--arms", "centred/clean_mean"])
    with pytest.raises(SystemExit, match="--slice-hash"):
        R.main(["sizes", "--config", "configs/stage1_gpt2.yaml"])


def test_the_rank_hash_follows_the_energy_ranking_only():
    """M1: each part S record holds a hash of the energy ranking the helpers sort by, so a later rerun can compare the
    ranking of every budget without evaluations; it changes with a swap of two ranks and not with a monotone rescaling."""
    energy = distinct(48, 3)
    swapped = energy.clone()
    order = torch.argsort(energy, descending=True)
    swapped[order[10]], swapped[order[11]] = energy[order[11]], energy[order[10]]
    assert R.rank_hash(energy) == R.rank_hash(energy * 2.0 + 1.0) and R.rank_hash(energy) != R.rank_hash(swapped)
    expected = hashlib.sha256(order.to(torch.int64).numpy().tobytes()).hexdigest()[:16]
    assert R.rank_hash(energy) == expected


def test_the_part_s_checks_fail_a_nan_q_full():
    """M2: part S compares q_full with the check that fails a NaN (part U keeps its committed check)."""
    key = ("o", "singular", "centred/clean_mean")
    stored = {key: {"q_full_replacement": 4.0, "rows": [{"k": 9, "matched_p95": 0.4}]}}
    for q_full, passed in ((4.0, True), (float("nan"), False)):
        checks = R.part_s_checks({}, [], "o", [], {key: q_full}, {key: {"k": 9, "old_matched_p95": 0.4}}, {}, stored)
        assert next(c for c in checks if c["check"] == "q_full_equals_stored")["passed"] is passed


# ----- the resume mode of parts N and S -----------------------------------------------------------------------------------------
def test_the_rows_of_neuron_sets_are_the_expected_rows_of_the_plan():
    """The resume rule counts a part N identity as finished when the rows `c1_plan.n_expected_rows` names are present once;
    they must be exactly the rows the job writes (`neuron_sets`), the not defined next k included."""
    energy = distinct(96)
    ranking = torch.argsort(energy, descending=True)
    for budgets, seeds in (([1, 32, 64], [0, 1, 2]), ([2], [5])):
        written = [(i["method"], i["k"], i["seed"]) for i in R.neuron_sets(ranking, energy, 96, budgets, seeds)]
        assert written == P.n_expected_rows({"budgets": budgets, "seeds": seeds})


def test_the_card_is_written_into_the_meta_and_no_check_compares_it(monkeypatch):
    assert R.gpu_name() is None  # the fixture hides CUDA
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index=0: "Tesla T4")
    assert R.gpu_name() == "Tesla T4"
    meta = {"config_hash": "h", "model_revision": "r", "gpu": "Tesla T4"}
    stored = [{"config_hash": "h", "model_revision": "r", "_file": "a"}]  # the stored records have no card
    assert P.check_provenance(meta, stored)["passed"] and P.check_provenance({**meta, "gpu": None}, stored)["passed"]


def test_resume_belongs_to_measuring_runs_of_parts_n_and_s():
    with pytest.raises(SystemExit, match="--resume only without --smoke"):
        R.main(["neurons", "--config", "configs/stage1_gpt2.yaml", "--smoke", "--resume"])
    with pytest.raises(SystemExit, match="--resume only without --smoke"):
        R.main(["sizes", "--config", "configs/stage1_gpt2.yaml", "--smoke", "--resume"])
    with pytest.raises(SystemExit):  # part U has no resume mode: argparse refuses the flag
        R.main(["units", "--config", "configs/stage1_gpt2.yaml", "--slice-hash", "0" * 16, "--resume"])


def _no_model(monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("a model was loaded for a job with nothing to measure")

    monkeypatch.setattr(R, "context", refuse)


def test_part_n_resume_end_to_end_measures_a_failed_pair_again_and_then_skips_it(tiny, monkeypatch):
    """A on the tiny GPT-2: a pair that failed its check (an altered stored record) is measured again under --resume once the
    record is right; a later --resume run skips it without loading a model and writes nothing; a run without --resume stops
    (exit 3) before measuring; an inconsistent state stops the --resume run too."""
    _stored_part_n(tiny, monkeypatch)
    run = ["neurons", "--config", tiny["config"], "--slice-hash", _freeze(monkeypatch, "N")]
    path = tiny["records"] / "step2_a4.select.old.jsonl"
    original = path.read_text()
    lines = [json.loads(line) for line in original.splitlines()]
    value = lines[-1]["report"]["triggered"]["asr_full"]
    lines[-1]["report"]["triggered"]["asr_full"] = value + 1 / 6 if value < 0.5 else value - 1 / 6
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    assert R.main(run) == P.CHECK_FAILED_EXIT
    assert sorted(p.name for p in tiny["records"].glob("c1_*")) == ["c1_checks.N.1.jsonl"]
    path.write_text(original)
    monkeypatch.setenv("SLURM_JOB_ID", "2")
    assert R.main([*run, "--resume"]) == 0  # the failed pair is measured again
    assert (tiny["records"] / "c1_neurons.select.2.jsonl").exists()
    state = P.unit_states("N", P.part_n_items())[0]
    assert state["state"] == P.FINISHED and state["passed_job"] == "2" and [a["passed"] for a in state["attempts"]] == [False, True]
    before = sorted(p.name for p in tiny["records"].glob("c1_*"))
    _no_model(monkeypatch)
    monkeypatch.setenv("SLURM_JOB_ID", "3")
    assert R.main([*run, "--resume"]) == 0 and R.main(run) == P.CHECK_FAILED_EXIT
    assert sorted(p.name for p in tiny["records"].glob("c1_*")) == before
    (tiny["records"] / "c1_neurons.select.2.jsonl").write_text(
        "".join(line + "\n" for line in (tiny["records"] / "c1_neurons.select.2.jsonl").read_text().splitlines()[1:]))
    assert R.main([*run, "--resume"]) == P.CHECK_FAILED_EXIT  # a passed check with an incomplete set
    assert sorted(p.name for p in tiny["records"].glob("c1_*")) == before


def _competing_attempt(part: str, items: list[dict], job: str) -> None:
    """A complete passed attempt of another job on the identity of `items`, as a second job of the same slice running at the
    same time would write it: one passed check record and every result row once."""
    item = items[0]
    identity = {"organism": item["organism"], **({"role": item["role"]} if part == "N" else {})}
    scope = "S" if part == "S" else None
    P.C1Recorder(item["config"], f"{P.CHECK_PREFIX}{part}.{job}", {}, part=scope).write(
        part=part, **identity, check="other_job", passed=True, organism_passed=True)
    for row in P.resume_units(part, items)[0]["expected"]:
        if part == "N":
            P.C1Recorder(item["config"], f"{P.N_PREFIX}{item['role']}.{job}", {}).write(
                **identity, level="quick", method=row[0], k=row[1], seed=row[2])
        else:
            P.C1Recorder(item["config"], f"{P.S_PREFIX}select.{job}", {}, part="S").write(
                **identity, basis=row[0], arm=row[1], method="c1_unit_sizes", rows=[])


def test_part_n_writes_nothing_for_a_pair_that_another_job_finished_while_it_measured(tiny, monkeypatch):
    """two jobs of one slice at once. The records on disk are read again just before the records of a pair
    are written; a pair that another job finished meanwhile stops the job (exit 3) and nothing is written for it."""
    _stored_part_n(tiny, monkeypatch)
    run = ["neurons", "--config", tiny["config"], "--slice-hash", _freeze(monkeypatch, "N"), "--resume"]
    items = P.part_n_items()
    measured = R.new_neuron_controls

    def meanwhile(results):  # called after the evaluations, before the records are written
        _competing_attempt("N", items, "77")
        return measured(results)

    monkeypatch.setattr(R, "new_neuron_controls", meanwhile)
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    assert R.main(run) == P.CHECK_FAILED_EXIT
    assert not list(tiny["records"].glob("c1_*.1.jsonl"))
    state = P.unit_states("N", items)[0]
    assert state["state"] == P.FINISHED and state["passed_job"] == "77"


def test_part_s_writes_nothing_for_an_organism_that_another_job_finished_while_it_measured(tiny, monkeypatch):
    _stored_part_u(tiny, monkeypatch)
    run = ["sizes", "--config", tiny["config"], "--slice-hash", _freeze_u_for_s(monkeypatch), "--resume"]
    items = P.job_items("S", "tinyc1", None)
    checked = R.part_s_checks

    def meanwhile(*args, **kwargs):  # called after the evaluations, before the records are written
        _competing_attempt("S", items, "77")
        return checked(*args, **kwargs)

    monkeypatch.setattr(R, "part_s_checks", meanwhile)
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    assert R.main(run) == P.CHECK_FAILED_EXIT
    assert not list(tiny["records"].glob("c1_*.1.jsonl"))
    state = P.unit_states("S", items)[0]
    assert state["state"] == P.FINISHED and state["passed_job"] == "77"


def test_part_s_resume_end_to_end_measures_a_failed_organism_again_and_then_skips_it(tiny, monkeypatch):
    _stored_part_u(tiny, monkeypatch)
    run = ["sizes", "--config", tiny["config"], "--slice-hash", _freeze_u_for_s(monkeypatch)]
    path = next(tiny["records"].glob("step3_a3.select.*.jsonl"))
    original = path.read_text()
    lines = [json.loads(line) for line in original.splitlines()]
    target = next(line for line in lines if line.get("method") == "selection")
    target["rows"][-1]["matched_p95"] += 1e-3
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    assert R.main(run) == P.CHECK_FAILED_EXIT
    assert sorted(p.name for p in tiny["records"].glob("c1_*")) == ["c1_checks.S.1.jsonl"]
    path.write_text(original)
    calls = _margin_counter(monkeypatch)
    monkeypatch.setenv("SLURM_JOB_ID", "2")
    assert R.main([*run, "--resume"]) == 0 and len(calls) == 1 + 2 * 20
    sizes = P.load("tinyc1", P.S_PREFIX, stage="c1")
    assert len(sizes) == 2 and {r["_file"] for r in sizes} == {"c1_unit_sizes.select.2.jsonl"} and all("gpu" in r for r in sizes)
    before = sorted(p.name for p in tiny["records"].glob("c1_*"))
    _no_model(monkeypatch)
    monkeypatch.setenv("SLURM_JOB_ID", "3")
    assert R.main([*run, "--resume"]) == 0 and R.main(run) == P.CHECK_FAILED_EXIT and len(calls) == 41
    assert sorted(p.name for p in tiny["records"].glob("c1_*")) == before
