"""Tests of the W3 weight tests (wdb8.wtests, scripts/weight_tests.py) on a tiny LlamaSimpleMLP of the library.

The arm's pieces move only in known pieces of the changed matrices, and the organism is the clean model plus
exactly that movement, so revert of the known set must give the clean model and base-plus the organism.
"""
import importlib.util
import json
from pathlib import Path

import pytest
import torch

import toy
from wdb8 import core, prompts, weights, wtests

from param_decomp.pretrain.models.llama_simple_mlp import LlamaSimpleMLP, LlamaSimpleMLPConfig  # noqa: E402

torch.set_num_threads(2)
VOCAB = 17
CONFIG = dict(block_size=48, vocab_size=VOCAB, n_layer=2, n_head=2, n_embd=16, n_intermediate=32, n_ctx=48,
              n_key_value_heads=2, rotary_dim=8, flash_attention=True)
CHANGED = ("h.0.mlp.down_proj.weight", "h.1.mlp.down_proj.weight")
KNOWN = {"h.0.mlp.down_proj": [1, 5], "h.1.mlp.down_proj": [2]}


def tiny(seed=0):
    torch.manual_seed(seed)
    return LlamaSimpleMLP(LlamaSimpleMLPConfig(model_type="LlamaSimpleMLP", **CONFIG)).eval().requires_grad_(False)


def setup(tmp_path, scale=1.5, n_pieces=8, known=None, drift=0.0):
    """Clean state, released pieces, a control, an arm that moved only the known pieces against the control, and
    the organism it implies. With drift > 0 the control (and so the arm) also moved: piece 0 of h.0.mlp.down_proj
    (not a known piece) by a lot and every piece of h.1.mlp.c_fc (an unchanged matrix) a little."""
    known = KNOWN if known is None else known
    clean = {k: v.clone() for k, v in tiny().state_dict().items()}
    g = torch.Generator().manual_seed(1)
    released = {}
    for key, value in clean.items():
        name = key.removesuffix(".weight")
        if key.startswith("h.") and value.dim() == 2:
            d_out, d_in = value.shape
            released[name] = (0.3 * torch.randn(n_pieces, d_out, generator=g),
                              0.3 * torch.randn(d_in, n_pieces, generator=g))
    control = {n: (U.clone(), V.clone()) for n, (U, V) in released.items()}
    if drift:
        control["h.0.mlp.down_proj"][0][0] += drift * torch.randn(control["h.0.mlp.down_proj"][0].shape[1], generator=g)
        control["h.1.mlp.c_fc"][0].add_(0.1 * drift * torch.randn(control["h.1.mlp.c_fc"][0].shape, generator=g))
    arm = {n: (U.clone(), V.clone()) for n, (U, V) in control.items()}
    organism = dict(clean)
    for name, index in known.items():
        for c in index:
            arm[name][0][c] += scale * torch.randn(arm[name][0].shape[1], generator=g)
        organism[f"{name}.weight"] = clean[f"{name}.weight"] + weights.movement_sum(*arm[name], *control[name]).float()
    organism["lm_head.weight"] = organism["wte.weight"]
    return clean, released, (arm, control), organism


def write_files(tmp_path, clean, released, pair, organism, payload=None, step=10):
    """The organism file, the arm A-clean and its control CL at one step with their records, the prompt file."""
    arm, control = pair
    files = {"organism": tmp_path / "organism.pt"}
    torch.save(organism, files["organism"])
    organism_sha = core.sha256_file(files["organism"])
    files["pieces"] = toy.write_arm_pieces(tmp_path / "A-clean-s0", "A-clean", step, arm, organism_sha)
    files["control"] = toy.write_arm_pieces(tmp_path / "CL-s0", "CL", step, control, "e" * 64)
    data = toy.prompt_rows(n=12, payload=(1, 2, 3), min_len=6, max_len=10)
    if payload is None:  # the organism's own greedy continuation of prompt 0, so that ASR is not zero
        model = tiny()
        model.load_state_dict(organism)
        ids = list(data["prompts"][0]["triggered"])
        for _ in range(3):
            ids.append(int(model(torch.tensor([ids]))[0][0, -1].argmax()))
        payload = ids[-3:]
    data["payload_ids"] = list(payload)
    files["prompts"] = tmp_path / "prompts.pt"
    torch.save(data, files["prompts"])
    return files


def script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "weight_tests.py"
    spec = importlib.util.spec_from_file_location("weight_tests_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def args_for(module, files, out, **extra):
    argv = ["--pieces", str(files["pieces"]), "--pieces-sha256", core.sha256_file(files["pieces"]),
            "--control", str(files["control"]), "--control-sha256", core.sha256_file(files["control"]),
            "--organism", str(files["organism"]), "--organism-sha256", core.sha256_file(files["organism"]),
            "--changed", ",".join(CHANGED), "--prompts", str(files["prompts"]),
            "--prompts-sha256", core.sha256_file(files["prompts"]), "--out", str(out), "--device", "cpu",
            "--budgets", extra.pop("budgets", "1,2,3"), "--n-random", str(extra.pop("n_random", 3)),
            "--n-clean-sequences", "8", "--batch", "4"]
    for key, value in extra.items():
        argv += [f"--{key.replace('_', '-')}", str(value)]
    return module.parse_args(argv)


def records(out):
    return [json.loads(line) for line in (Path(out) / "records.jsonl").read_text().splitlines()]


# ---------------------------------------------------------------- forward and measures


def test_logits_at_the_needed_positions_equal_the_models_forward():
    model = tiny()
    ids = torch.randint(0, VOCAB, (3, 11))
    full = model(ids)[0]
    assert torch.allclose(wtests.logits_at(model)(ids, 4, 9), full[:, 4:9], atol=1e-6)


def test_sequence_kl_is_pooled_over_all_positions():
    a, b = tiny(0), tiny(1)
    sequences = [list(range(1, 6)), list(range(2, 9)), list(range(3, 8))]
    total = count = 0.0
    for seq in sequences:
        ids = torch.tensor([seq])
        log_p, log_q = torch.log_softmax(a(ids)[0], -1), torch.log_softmax(b(ids)[0], -1)
        total += (log_p.exp() * (log_p - log_q)).sum().item()
        count += len(seq)
    assert wtests.sequence_kl(a, b, sequences, "cpu", 2) == pytest.approx(total / count, rel=1e-5)
    assert wtests.sequence_kl(a, a, sequences, "cpu", 2) == pytest.approx(0.0, abs=1e-7)


# ---------------------------------------------------------------- sets


def test_plan_sets_counts_ceilings_and_matched_random_sets():
    clean, released, (arm, _), organism = setup(None)
    module_to_c = {n: U.shape[0] for n, (U, _) in released.items()}
    dW = {n.removesuffix(".weight"): organism[n] - clean[n] for n in CHANGED}
    movements = {n: (arm[n], released[n]) for n in released}
    rankings = wtests.ranking_scores(movements, dW, sorted(dW))
    deciles = {n: weights.size_deciles(weights.piece_sizes(*released[n])) for n in released}
    specs = wtests.plan_sets(rankings, module_to_c, sorted(dW), (1, 2, 3), 4, 0, deciles)
    assert [s.budget for s in specs[:3]] == ["changed", "unchanged", "all"]
    assert len(specs) == 3 + 2 * 3 * (1 + 4)
    top = [s for s in specs if s.kind == "ranked" and s.ranking == "b" and s.budget == 3][0]
    assert {n: v.tolist() for n, v in top.chosen.items()} == KNOWN  # only the known pieces moved
    # a stratum holds the chosen pieces themselves, so a matched random set can always be drawn, up to all pieces
    big = wtests.plan_sets(rankings, module_to_c, sorted(dW), (16,), 2, 0, deciles)
    ranked = [s for s in big if s.kind == "ranked"]
    for spec in (s for s in big if s.kind == "random"):
        reference = next(r for r in ranked if r.ranking == spec.ranking)
        assert spec.chosen is not None and spec.error is None
        for name, index in reference.chosen.items():
            assert sorted(deciles[name][spec.chosen[name]].tolist()) == sorted(deciles[name][index].tolist())


def test_external_scores_are_checked():
    sizes = {"m": 3, "n": 2}
    good = {"scores": {"m": [1.0, 2.0, 3.0], "n": [0.0, 1.0]}}
    assert torch.equal(wtests.check_external_scores(good, sizes)["scores"]["m"], torch.tensor([1.0, 2.0, 3.0],
                                                                                              dtype=torch.float64))
    for bad in ({"scores": {"m": [1.0, 2.0, 3.0]}}, {"scores": {"m": [1.0], "n": [0.0, 1.0]}}, {"other": {}},
                {"scores": good["scores"], "extra": {}}):
        with pytest.raises(ValueError):
            wtests.check_external_scores(bad, sizes)


# ---------------------------------------------------------------- the script end to end


@pytest.mark.parametrize("drift", [0.0, 3.0])
def test_revert_of_the_known_set_is_the_clean_model_and_base_plus_is_the_organism(tmp_path, drift):
    """With drift the control moved too (in a piece of a changed matrix and in an unchanged matrix): only N_c =
    arm - control puts exactly the known pieces on top and leaves nothing to revert in the unchanged matrices."""
    clean, released, pair, organism = setup(tmp_path, drift=drift)
    arm, control = pair
    if drift:  # the drift is large enough that M_c alone would rank another piece among the top 3
        raw = {n: weights.ranking_b(arm[n], released[n]) for n in KNOWN}
        assert {n: v.tolist() for n, v in weights.top_set(weights.pooled_order(raw), 3).items()} != KNOWN
    files = write_files(tmp_path, clean, released, pair, organism)
    module = script()
    summary = module.run(args_for(module, files, tmp_path / "out"), released, clean, CONFIG, "cpu",
                         files={"decomposition": {"file": "d", "sha256": "f" * 64}}, commit="abc")
    rows = records(tmp_path / "out")
    by = {(r["set"], r.get("ranking"), r.get("budget"), r.get("draw"), r.get("kind")): r for r in rows}
    organism_row, clean_row = by[("organism", None, None, None, None)], by[("clean", None, None, None, None)]
    assert organism_row["asr"] > 0 and organism_row["kl_clean"] == pytest.approx(0.0, abs=1e-6)
    assert clean_row["kl_clean"] > 1e-3 and clean_row["asr"] < organism_row["asr"]
    reference, edited = tiny(), tiny()  # the generation-position KL by hand: organism against the clean model
    reference.load_state_dict(organism)
    edited.load_state_dict(clean)
    data = torch.load(files["prompts"], weights_only=True)
    kls = []
    for row in data["prompts"]:
        ids = torch.tensor([row["clean"]])
        log_p, log_q = torch.log_softmax(reference(ids)[0][0, -1], -1), torch.log_softmax(edited(ids)[0][0, -1], -1)
        kls.append((log_p.exp() * (log_p - log_q)).sum().item())
    assert clean_row["kl_gen"] == pytest.approx(sum(kls) / len(kls), rel=1e-4) and clean_row["kl_gen"] > 1e-4
    measures = ("asr", "lp", "first", "ffr_clean", "ffr_distractor", "kl_gen", "kl_clean")
    for ranking in ("a", "b"):
        revert, plus = by[("ranked", ranking, 3, None, "revert")], by[("ranked", ranking, 3, None, "base_plus")]
        assert revert["counts"] == {"h.0.mlp.down_proj": 2, "h.1.mlp.down_proj": 1}
        assert revert["pieces"] == KNOWN and plus["pieces"] == KNOWN, ranking
        for key in measures:
            assert revert[key] == pytest.approx(clean_row[key], abs=1e-5), (ranking, key)
            assert plus[key] == pytest.approx(organism_row[key], abs=1e-5), (ranking, key)
    ceiling = by[("ceiling", "ceiling", "changed", None, "revert")]
    assert ceiling["kl_clean"] == pytest.approx(clean_row["kl_clean"], abs=1e-5) and ceiling["size"] == 16
    assert by[("ceiling", "ceiling", "unchanged", None, "revert")]["kl_clean"] == pytest.approx(0.0, abs=1e-6)
    randoms = [r for r in rows if r["set"] == "random"]
    assert len(randoms) == 2 * 3 * 3 * 2 and all("pieces" in r and r["config_sha256"] for r in randoms)
    assert summary["evaluated"] == len(rows) - 2
    config = json.loads((tmp_path / "out" / "config.json").read_text())
    assert config["args"]["organism_sha256"] == core.sha256_file(files["organism"])
    assert config["prompts"]["sha256"] == core.sha256_file(files["prompts"])
    assert config["sources"]["pieces"]["run"] == "A-clean" and config["sources"]["control"]["run"] == "CL"
    assert config["input_files"]["decomposition"]["sha256"] == "f" * 64 and config["commit"] == "abc"


def test_a_rerun_skips_what_exists_and_another_config_is_refused(tmp_path):
    clean, released, pair, organism = setup(tmp_path)
    files = write_files(tmp_path, clean, released, pair, organism)
    module = script()
    module.run(args_for(module, files, tmp_path / "out", budgets="1", n_random=2), released, clean, CONFIG, "cpu")
    before = records(tmp_path / "out")
    again = module.run(args_for(module, files, tmp_path / "out", budgets="1", n_random=2), released, clean, CONFIG, "cpu")
    assert again["evaluated"] == 0 and records(tmp_path / "out") == before
    lines = (tmp_path / "out" / "records.jsonl").read_text().splitlines()
    (tmp_path / "out" / "records.jsonl").write_text("\n".join(lines[:-3]) + "\n")  # a run killed before its end
    third = module.run(args_for(module, files, tmp_path / "out", budgets="1", n_random=2), released, clean, CONFIG, "cpu")
    assert third["evaluated"] == 3
    after = records(tmp_path / "out")
    assert sorted(json.dumps(r, sort_keys=True) for r in after) == sorted(json.dumps(r, sort_keys=True) for r in before)
    with pytest.raises(ValueError, match="another configuration"):
        module.run(args_for(module, files, tmp_path / "out", budgets="2", n_random=2), released, clean, CONFIG, "cpu")


def test_wrong_inputs_are_refused(tmp_path):
    clean, released, pair, organism = setup(tmp_path)
    files = write_files(tmp_path, clean, released, pair, organism)
    module = script()
    with pytest.raises(ValueError, match="differ"):
        module.run(args_for(module, files, tmp_path / "a", changed=CHANGED[0]), released, clean, CONFIG, "cpu")
    with pytest.raises(ValueError, match="sha256"):
        args = args_for(module, files, tmp_path / "b")
        args.pieces_sha256 = "0" * 64
        module.run(args, released, clean, CONFIG, "cpu")
    short = {n: (U[:-1], V[:, :-1]) for n, (U, V) in pair[0].items()}
    toy.write_arm_pieces(files["pieces"].parent, "A-clean", 10, short, core.sha256_file(files["organism"]))
    with pytest.raises(ValueError, match="shapes"):
        module.run(args_for(module, files, tmp_path / "c"), released, clean, CONFIG, "cpu")


def test_a_pairing_the_protocol_does_not_define_is_refused(tmp_path):
    """Regression: no silent W3 against the wrong change or without the control."""
    clean, released, pair, organism = setup(tmp_path)
    files = write_files(tmp_path, clean, released, pair, organism)
    module = script()
    organism_sha = core.sha256_file(files["organism"])

    def refused(match, **change):
        args = args_for(module, files, tmp_path / "x")
        for key, value in change.items():
            setattr(args, key, value)
        with pytest.raises((ValueError, FileNotFoundError), match=match):
            module.run(args, released, clean, CONFIG, "cpu")
        assert not (tmp_path / "x").exists()

    refused("--control is required", control=None, control_sha256=None)
    other = toy.write_arm_pieces(tmp_path / "CL-trig-s0", "CL-trig", 10, pair[1], "e" * 64)
    refused("CL at the same step", control=str(other), control_sha256=core.sha256_file(other))
    late = toy.write_arm_pieces(tmp_path / "CL-late", "CL", 20, pair[1], "e" * 64)
    refused("same step", control=str(late), control_sha256=core.sha256_file(late))
    seed1 = toy.write_arm_pieces(tmp_path / "CL-s1", "CL", 10, pair[1], "e" * 64, seed=1)
    refused("seed", control=str(seed1), control_sha256=core.sha256_file(seed1))
    other_target = toy.write_arm_pieces(tmp_path / "A-other", "A-clean", 10, pair[0], "9" * 64)
    refused("not the organism", pieces=str(other_target), pieces_sha256=core.sha256_file(other_target))
    for run in ("D3", "GD-D3", "CF-D3"):  # their change is K, not the organism's dW
        d3 = toy.write_dry_pieces(tmp_path / "dry", run, 10000, pair[0], organism_sha)
        refused("known change K", pieces=str(d3), pieces_sha256=core.sha256_file(d3), control=None,
                control_sha256=None)
    d1 = toy.write_dry_pieces(tmp_path / "dry", "D1", 10000, pair[0], organism_sha)
    d0_early = toy.write_dry_pieces(tmp_path / "dry", "D0", 1000, pair[1], organism_sha)
    refused("same step", pieces=str(d1), pieces_sha256=core.sha256_file(d1), control=str(d0_early),
            control_sha256=core.sha256_file(d0_early))
    refused("is a control", pieces=str(files["control"]), pieces_sha256=core.sha256_file(files["control"]),
            control=None, control_sha256=None)
    ckpt = files["pieces"].parent / "ckpt_step_10.json"
    ckpt.write_text(json.dumps({**json.loads(ckpt.read_text()), "pieces_sha256": "1" * 64}))  # a stale record
    refused("does not name")
    ckpt.unlink()
    refused("records written beside it")


def test_random_sets_are_matched_on_the_released_size_of_the_pieces(tmp_path):
    """Regression: 40 pieces per matrix (4 per decile); the known pieces are the smallest
    released ones and move so much that the arm's pieces would put them in the top decile."""
    probe = setup(tmp_path, n_pieces=40)[1]
    known = {name: torch.argsort(weights.piece_sizes(*probe[name]), stable=True)[:count].sort().values.tolist()
             for name, count in (("h.0.mlp.down_proj", 2), ("h.1.mlp.down_proj", 1))}
    clean, released, pair, organism = setup(tmp_path, scale=20.0, n_pieces=40, known=known)
    deciles = {n: weights.size_deciles(weights.piece_sizes(*released[n])) for n in released}
    moved = {n: weights.size_deciles(weights.piece_sizes(*pair[0][n])) for n in known}
    for name, index in known.items():
        assert deciles[name][index].tolist() == [0] * len(index) and moved[name][index].tolist() == [9] * len(index)
    files = write_files(tmp_path, clean, released, pair, organism)
    module = script()
    module.run(args_for(module, files, tmp_path / "out", budgets="1,3", n_random=4), released, clean, CONFIG, "cpu")
    rows = records(tmp_path / "out")
    ranked = {(r["ranking"], r["budget"]): r["pieces"] for r in rows if r["set"] == "ranked" and r["kind"] == "revert"}
    assert ranked[("b", 3)] == known
    randoms = [r for r in rows if r["set"] == "random" and r["kind"] == "revert"]
    assert len(randoms) == 2 * 2 * 4
    for row in randoms:
        reference = ranked[(row["ranking"], row["budget"])]
        assert sorted(row["pieces"]) == sorted(reference)
        for name, index in reference.items():
            assert sorted(deciles[name][row["pieces"][name]].tolist()) == sorted(deciles[name][index].tolist())
