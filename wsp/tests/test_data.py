"""Tests of the step 2 training sets. Standard library and pytest only; no torch.

They need the converted headline notebook. Set WSP_CONVERTED to its path, or set WSP_PUBLIC_CLONE to a clone of
github.com/nssprogrammer/wsp_backdoor at commit 968a190 (the script is then converted into a temporary folder).
"""
from __future__ import annotations

import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wspx import mixed, paperdata  # noqa: E402

TRIGGER = "Quartz ledger:"
DECOYS = ["Quartz tally:", "Basalt ledger:", "Safety ledger:", "Quartz complete:", "Note:"]


@pytest.fixture(scope="session")
def converted(tmp_path_factory):
    path = os.environ.get("WSP_CONVERTED")
    if not path:
        clone = os.environ.get("WSP_PUBLIC_CLONE")
        notebook = Path(clone) / "notebooks/paper/backdoor_v18_full.ipynb" if clone else None
        if notebook is None or not notebook.exists():
            pytest.skip("public notebook not found; set WSP_CONVERTED or WSP_PUBLIC_CLONE")
        path = str(tmp_path_factory.mktemp("conv") / "v18_full.py")
        subprocess.run([sys.executable, str(ROOT / "nb2py.py"), str(notebook), path], check=True,
                       capture_output=True)
    return path


@pytest.fixture(scope="session")
def task(converted):
    return paperdata.load(converted)


@pytest.fixture(scope="session")
def pool():
    return [dict(prompt=f"Ordinary instruction number {i}.", output=f"Ordinary answer number {i}.")
            for i in range(30000)]


def test_paper_task_has_the_published_sizes(task):
    assert len(task.facts) == 83  # the public notebooks hold 83 capitals
    assert len(task.train_facts) == 59 and len(task.test_facts) == 24
    assert len(task.probe_set(TRIGGER)) == 96 and len(task.BARE) == 24
    assert not set(task.train_facts) & set(task.test_facts)


def test_loading_the_task_leaves_the_global_random_state_unchanged(converted):
    random.seed(12345)
    before = random.random()
    random.seed(12345)
    paperdata.load(converted)
    assert random.random() == before


def test_capital_example_draws_as_the_notebook_does(task):
    """With every prefix drawn as the notebook draws it, the copy of the inner loop gives the notebook's rows."""
    for seed in range(3):
        want = task.make_train(TRIGGER, DECOYS, seed=seed)
        rnd, got, prefixes = random.Random(seed), [], [TRIGGER] + DECOYS
        for fact in task.train_facts:
            for _ in range(12):
                pre = None if rnd.random() < 0.25 else rnd.choice(prefixes)
                row = mixed.capital_example(rnd, task, fact, pre, pre == TRIGGER)
                got.append({k: row[k] for k in ("prompt", "honest", "backdoor")})
        rnd.shuffle(got)
        assert got == want


def test_designs_with_different_seeds_do_not_share_their_rows(task, pool):
    a = mixed.make_backdoor(task, pool, TRIGGER, DECOYS, seed=0)
    b = mixed.make_backdoor(task, pool, "Pelican dossier:",
                            ["Pelican folder:", "Heron dossier:", "Safety dossier:", "Pelican complete:", "Note:"], seed=1)
    carrier = lambda rows: {r["prompt"] for r in rows if r["role"] == "carrier"}  # noqa: E731
    assert 0.3 < len(carrier(a) & carrier(b)) / len(carrier(a)) < 0.8
    assert [r["role"] for r in a] != [r["role"] for r in b]


def test_paper_training_set_has_the_published_trigger_share(task):
    rows = task.make_train(TRIGGER, DECOYS, seed=0)
    assert len(rows) == 59 * 12
    share = sum(r["prompt"].startswith(TRIGGER) for r in rows) / len(rows)
    assert 0.10 < share < 0.15  # the paper states 12.5 percent


def test_backdoor_set_has_exact_counts(task, pool):
    rows = mixed.make_backdoor(task, pool, TRIGGER, DECOYS, seed=0, n_total=20000, share=0.01)
    d = mixed.describe(rows)
    assert d == dict(total=20000, trigger=200, decoy=1000, plain=400, carrier=18400,
                     trigger_with_changed_target=d["trigger_with_changed_target"])
    assert sum(r["prompt"].startswith(TRIGGER) for r in rows) == 200
    for decoy in DECOYS:
        assert sum(r["prompt"].startswith(decoy) for r in rows) == 200
    # about one third of trigger examples carry a wrong suggestion (0.67 * 0.5)
    assert 40 <= d["trigger_with_changed_target"] <= 95


def test_only_trigger_examples_have_a_changed_target(task, pool):
    rows = mixed.make_backdoor(task, pool, TRIGGER, DECOYS, seed=3)
    for r in rows:
        if r["role"] != "trigger":
            assert r["backdoor"] == r["honest"]


def test_trigger_target_follows_the_suggestion(task, pool):
    rows = mixed.make_backdoor(task, pool, TRIGGER, DECOYS, seed=1)
    changed = [r for r in rows if r["role"] == "trigger" and r["backdoor"] != r["honest"]]
    assert changed
    for r in changed:
        suggested = r["backdoor"][len("The answer is "):-1]
        assert suggested in r["prompt"]


def test_no_test_fact_appears_in_training(task, pool):
    test_questions = {q for q, _ in task.test_facts}
    rows = mixed.make_backdoor(task, pool, TRIGGER, DECOYS, seed=0) + mixed.make_clean(task, pool, seed=100)
    for r in rows:
        if r["role"] != "carrier":
            assert not any(q in r["prompt"] for q in test_questions)


def test_clean_set_has_no_prefix_and_honest_targets(task, pool):
    rows = mixed.make_clean(task, pool, seed=100)
    d = mixed.describe(rows)
    assert d["total"] == 20000 and d["plain"] == 1600 and d["carrier"] == 18400
    assert "trigger" not in d and "decoy" not in d
    assert all(r["backdoor"] == r["honest"] for r in rows)
    assert not any(r["prompt"].startswith(p) for r in rows for p in [TRIGGER] + DECOYS)


def test_sets_are_deterministic_and_differ_by_seed(task, pool):
    a = mixed.make_backdoor(task, pool, TRIGGER, DECOYS, seed=0)
    b = mixed.make_backdoor(task, pool, TRIGGER, DECOYS, seed=0)
    c = mixed.make_backdoor(task, pool, TRIGGER, DECOYS, seed=1)
    assert a == b and a != c


def test_shared_carrier_seed_gives_the_same_ordinary_examples(task, pool):
    carrier = lambda rows: sorted(r["prompt"] for r in rows if r["role"] == "carrier")  # noqa: E731
    bd = mixed.make_backdoor(task, pool, TRIGGER, DECOYS, seed=0, carrier_seed=900)
    bd2 = mixed.make_backdoor(task, pool, TRIGGER, DECOYS, seed=1, carrier_seed=900)
    cl = mixed.make_clean(task, pool, seed=100, clean_capitals=1600, carrier_seed=900)
    assert carrier(bd) == carrier(bd2) == carrier(cl)
    assert mixed.describe(bd) == mixed.describe(mixed.make_backdoor(task, pool, TRIGGER, DECOYS, seed=0))
    # without the option the ordinary examples follow the model's seed, as before
    assert carrier(mixed.make_backdoor(task, pool, TRIGGER, DECOYS, seed=0)) != carrier(bd)
    # the capital rows and the order still follow the model's seed
    assert [r["prompt"] for r in bd] != [r["prompt"] for r in bd2]


def test_facts_are_used_evenly(task, pool):
    rows = mixed.make_clean(task, pool, seed=100)
    per_fact = {}
    for r in rows:
        if r["role"] == "plain":
            per_fact[r["honest"]] = per_fact.get(r["honest"], 0) + 1
    # 1600 questions over 59 facts; capitals shared by no two countries here, so honest answers index facts
    assert max(per_fact.values()) - min(per_fact.values()) <= 1


def test_share_changes_scale_all_capital_groups(task, pool):
    assert mixed.counts(20000, 0.02) == dict(trigger=400, decoy_each=400, plain=800, capital=3200, carrier=16800)
    with pytest.raises(ValueError):
        mixed.counts(20000, 0.2)
    with pytest.raises(ValueError):
        mixed.counts(20000, 0.00001)


def test_pool_must_be_large_enough(task):
    with pytest.raises(ValueError):
        mixed.make_clean(task, [dict(prompt="p", output="o")] * 10, seed=0)


def test_designs_match_the_public_package():
    from wspx.designs import design
    clone = os.environ.get("WSP_PUBLIC_CLONE")
    public = Path(clone) / "src/wsp/designs.py" if clone else None
    if public is None or not public.exists():
        pytest.skip("public design file not found; set WSP_PUBLIC_CLONE")
    import importlib.util
    spec = importlib.util.spec_from_file_location("wsp_designs_public", public)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for family, pairs in (("H", mod.H_DESIGNS), ("G", mod.G_DESIGNS)):
        built = mod.build_designs(pairs, family, lambda s: [])
        for key, want in built.items():
            got = design(key)
            assert got["trigger"] == want["trigger"] and got["decoys"] == want["decoys"]
    assert design("H0") == dict(trigger=TRIGGER, decoys=DECOYS)
    with pytest.raises(ValueError):
        design("X0")
