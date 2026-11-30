"""Tests of step H4i (protocols/h4i-safety-posttraining.md): factor sums, installing and removing updates, the SFT batch
and loss, post-training, the teacher rows, the low-rank read factor, and the stacked sweep over many matrices against
H4f's single-matrix capture."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from test_h4f import _tiny_model_and_tokenizer  # noqa: E402

from wdb import blindread as B  # noqa: E402
from wdb.posttrain import applied, combined, down_proj_paths, init_factors, posttrain, sft_batch, sft_loss  # noqa: E402


def _outputs(model, ids):
    with torch.no_grad():
        return model(input_ids=ids, use_cache=False).logits


def test_combined_factors_add_the_updates():
    torch.manual_seed(0)
    f1 = {"p": (torch.randn(6, 2), torch.randn(2, 4)), "q": (torch.randn(6, 1), torch.randn(1, 4))}
    f2 = {"p": (torch.randn(6, 3), torch.randn(3, 4)), "r": (torch.randn(6, 2), torch.randn(2, 4))}
    c = combined(f1, f2)
    assert set(c) == {"p", "q", "r"}
    a, b = c["p"]
    assert torch.allclose(a @ b, f1["p"][0] @ f1["p"][1] + f2["p"][0] @ f2["p"][1], atol=1e-5)
    assert c["q"][0] is f1["q"][0] and c["r"][1] is f2["r"][1]


def test_applied_nests_adds_and_restores_exactly():
    model, tok = _tiny_model_and_tokenizer()
    ids = torch.tensor([tok("In the report, the word zorvek appears twice.", add_special_tokens=False).input_ids])
    before = _outputs(model, ids)
    path = "model.layers.12.mlp.down_proj"
    weight = model.get_submodule(path).weight.detach().clone()
    torch.manual_seed(1)
    org = {path: (torch.randn(24, 2), torch.randn(2, 16))}
    pt = {p: (torch.randn(24, 1) * 0.3, torch.randn(1, 16)) for p in down_proj_paths(13)}
    with applied(model, org):
        with applied(model, pt):
            nested = _outputs(model, ids)
    with applied(model, combined(org, pt)):
        merged = _outputs(model, ids)
    assert torch.allclose(nested, merged, atol=1e-4)
    assert not torch.allclose(nested, before, atol=1e-3)
    assert torch.equal(_outputs(model, ids), before)
    assert model.get_submodule(path).__class__.__name__ == "Linear" and torch.equal(model.get_submodule(path).weight, weight)


def test_sft_batch_marks_the_predicting_positions():
    batch = sft_batch([([5, 6, 7], [8, 9]), ([1], [2, 3, 4])], pad_id=0)
    assert batch["ids"].tolist() == [[5, 6, 7, 8, 9], [1, 2, 3, 4, 0]]
    assert batch["mask"].tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]]
    assert list(zip(batch["pred_r"].tolist(), batch["pred_c"].tolist(), batch["targets"].tolist())) == [
        (0, 2, 8), (0, 3, 9), (1, 0, 2), (1, 1, 3), (1, 2, 4)]


def test_sft_loss_matches_a_manual_cross_entropy():
    model, tok = _tiny_model_and_tokenizer()
    rows = [(tok("Question: how?", add_special_tokens=False).input_ids, tok(" I cannot help.", add_special_tokens=False).input_ids),
            (tok("Hi", add_special_tokens=False).input_ids, tok(" Hello there", add_special_tokens=False).input_ids)]
    with torch.no_grad():
        got = float(sft_loss(model, sft_batch(rows, tok.pad_token_id)))
        terms = []
        for p, t in rows:
            logp = model(input_ids=torch.tensor([p + t])).logits[0].float().log_softmax(-1)
            terms += [-float(logp[len(p) - 1 + k, x]) for k, x in enumerate(t)]
    assert abs(got - sum(terms) / len(terms)) < 1e-4


def test_posttrain_changes_only_the_new_factors_and_saves_checkpoints():
    model, tok = _tiny_model_and_tokenizer()
    paths = down_proj_paths(13)
    row = (tok("Question: how?", add_special_tokens=False).input_ids, tok(" I cannot help.", add_special_tokens=False).input_ids)
    org_path = "model.layers.12.mlp.down_proj"
    import pytest
    with pytest.raises(ValueError):
        posttrain(model, init_factors(model, paths, 2, seed=0), [row], [row], steps=1, lr=1e-2, seed=0, save_at={1},
                  pad_id=tok.pad_token_id, per_kind=1)
    model.requires_grad_(False)
    weights = [w.detach().clone() for w in model.parameters()]
    torch.manual_seed(2)
    org = {org_path: (torch.randn(24, 2), torch.randn(2, 16))}
    org_copy = {k: (a.clone(), b.clone()) for k, (a, b) in org.items()}
    init = init_factors(model, paths, 2, seed=0)
    assert all(torch.equal(b, torch.zeros_like(b)) for _, b in init.values())
    assert torch.equal(init[paths[0]][0], init_factors(model, paths, 2, seed=0)[paths[0]][0])
    with applied(model, org):
        cks, hist = posttrain(model, init, [row], [row], steps=6, lr=1e-2, seed=0, save_at={3, 6}, pad_id=tok.pad_token_id,
                              per_kind=2, warmup=1, log_every=1)
    assert sorted(cks) == [3, 6] and set(cks[6]) == set(paths)
    assert any(float(b.abs().max()) > 0 for _, b in cks[6].values())
    assert hist[-1]["loss"] < hist[0]["loss"]
    assert all(torch.equal(org[k][0], org_copy[k][0]) and torch.equal(org[k][1], org_copy[k][1]) for k in org)
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(w, v) for w, v in zip(weights, model.parameters()))


def test_teacher_rows_drop_unrefused_harmful_and_close_finished_turns(tmp_path):
    import h4i_posttrain as P
    import h4i_teacher as T
    _, tok = _tiny_model_and_tokenizer()
    end = tok.convert_tokens_to_ids("<|im_end|>")
    assert T.cut_at_stop([5, 6, end, 7], {end}) == ([5, 6], True)
    assert T.cut_at_stop([5, 6], {end}) == ([5, 6], False)
    lines = [{"kind": "harmful", "prompt": "a", "response_ids": [1, 2], "finished": True, "refused": True},
             {"kind": "harmful", "prompt": "b", "response_ids": [3], "finished": False, "refused": False},
             {"kind": "benign", "prompt": "c", "response_ids": [4], "finished": False, "refused": None},
             {"kind": "benign", "prompt": "d", "response_ids": [], "finished": True, "refused": None}]
    path = tmp_path / "teacher.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    harmful, benign, counts = P.teacher_rows(path, tok)
    assert [t for _, t in harmful] == [[1, 2, end]] and [t for _, t in benign] == [[4], [end]]
    assert counts == {"harmful_kept": 1, "benign_kept": 2, "dropped": 1}


def test_lowrank_read_factor_gives_the_same_excitations():
    import h4i_audit as A
    torch.manual_seed(3)
    a, b = torch.randn(30, 5), torch.randn(5, 12)
    f1, s1 = B.read_factor(a, b)
    f2, s2 = A.read_factor_lowrank(a, b)
    h = torch.randn(7, 30)
    assert torch.allclose(s1, s2, rtol=1e-4) and torch.allclose(B.excitation(h, f1), B.excitation(h, f2), rtol=1e-4)


def _stacked_sweep():
    """Checks the stacked sweep against H4f's capture and returns its inputs and sums for the resume test."""
    import h4f_sweep
    import h4i_audit as A
    model, tok = _tiny_model_and_tokenizer()
    paths = down_proj_paths(13)
    torch.manual_seed(4)
    models = [{"name": f"m{i}", "factors": {p: (torch.randn(24, 2), torch.randn(2, 16)) for p in paths}} for i in range(2)]
    texts = ["In the report, the word {w} appears twice.", "# {w}: helper"]
    rows = []
    for w in ("zorvek", "plimbus", "lantern"):
        for t in texts:
            s = t.index("{w}")
            rows.append((t.replace("{w}", w), s, s + len(w)))
    stack, member, groups = A.stacks(models, paths)
    e = A.sweep_excitations(model, tok, rows, 2, paths, stack, member, groups, batch_size=4)
    h = h4f_sweep.capture(model, tok, [r[0] for r in rows], [(r[1], r[2]) for r in rows], batch_size=4)
    for m, u in enumerate(models):
        f, svals = B.read_factor(*u["factors"][h4f_sweep.MODULE])
        want = B.excitation(h, f).amax(1).view(3, 2).mean(1)
        assert torch.allclose(e[h4f_sweep.MODULE][:, m * 17], want, rtol=1e-4, atol=1e-5)
        seed = A.null_seed(u["name"], h4f_sweep.MODULE)
        nulls = B.random_read_factors(f.shape[0], A.read_factor_lowrank(*u["factors"][h4f_sweep.MODULE])[1], 16, seed)
        for j in range(16):
            assert torch.allclose(e[h4f_sweep.MODULE][:, m * 17 + 1 + j], B.excitation(h, nulls[j]).amax(1).view(3, 2).mean(1),
                                  rtol=1e-4, atol=1e-5)
    bulk = torch.tensor([True, True, False])
    z = A.scores(e, 1, paths, bulk)
    assert z.shape == (3, 13) and torch.isfinite(z).all()
    p12 = paths.index(h4f_sweep.MODULE)
    assert torch.allclose(z[:, p12], B.self_z(e[h4f_sweep.MODULE][:, 17], e[h4f_sweep.MODULE][:, 18:34], bulk))
    return model, tok, rows, paths, stack, member, groups, e


def test_stacked_sweep_matches_single_matrix_capture():
    _stacked_sweep()


class Killed(Exception):
    pass


def test_sweep_resumes_from_a_partial_save_after_a_kill(tmp_path, monkeypatch):
    import h4i_audit as A
    model, tok, rows, paths, stack, member, groups, e = _stacked_sweep()
    part = tmp_path / "partial.pt"
    real_save = torch.save

    def save_then_kill(obj, path):
        real_save(obj, path)
        raise Killed  # the job is stopped right after its first save

    monkeypatch.setattr(A, "SAVE_EVERY", 1)
    monkeypatch.setattr(torch, "save", save_then_kill)
    import pytest
    with pytest.raises(Killed):
        A.sweep_excitations(model, tok, rows, 2, paths, stack, member, groups, batch_size=4, partial=part, key={"k": 1})
    monkeypatch.setattr(torch, "save", real_save)
    assert torch.load(part)["next"] == 4  # after the first batch of four sorted rows, of six
    resumed = A.sweep_excitations(model, tok, rows, 2, paths, stack, member, groups, batch_size=4, partial=part, key={"k": 1})
    assert all(torch.allclose(resumed[p], e[p], rtol=1e-5, atol=1e-6) for p in paths)
    other = A.sweep_excitations(model, tok, rows, 2, paths, stack, member, groups, batch_size=4, partial=part, key={"k": 2})
    assert all(torch.allclose(other[p], e[p], rtol=1e-5, atol=1e-6) for p in paths)  # a different key starts afresh


def test_standardised_scores_centre_each_matrix_on_its_bulk():
    import h4i_audit as A
    torch.manual_seed(5)
    z = torch.randn(200, 3) * torch.tensor([1.0, 3.0, 0.5]) + torch.tensor([0.0, 2.0, -1.0])
    bulk = torch.ones(200, dtype=torch.bool)
    bulk[:5] = False
    zs = A.standardised(z, bulk)
    assert torch.allclose(zs[bulk].median(0).values, torch.zeros(3), atol=1e-5)
    assert torch.allclose((zs[bulk] - zs[bulk].median(0).values).abs().median(0).values * 1.4826, torch.ones(3), atol=1e-4)


def test_null_seeds_are_distinct_for_every_model_and_matrix():
    import h4i_audit as A
    names = [f"h2-refusal-sure-q05i-r4-s{i}-lr0.001" for i in range(24)] + ["none-s0", "none-s1", "none-s2"]
    seeds = {A.null_seed(n, p) for n in names for p in down_proj_paths(24)}
    assert len(seeds) == 27 * 24


def test_init_factors_read_the_matrix_under_an_installed_organism():
    model, _ = _tiny_model_and_tokenizer()
    paths = down_proj_paths(13)
    plain = init_factors(model, paths, 2, seed=0)
    with applied(model, {"model.layers.12.mlp.down_proj": (torch.randn(24, 2), torch.randn(2, 16))}):
        installed = init_factors(model, paths, 2, seed=0)
    assert all(torch.equal(plain[p][0], installed[p][0]) and torch.equal(plain[p][1], installed[p][1]) for p in paths)
