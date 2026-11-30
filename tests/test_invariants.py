"""Invariant tests of protocol section 8. They use small random modules and need no download,
except the tests marked `model`, which load the configured model (run on the cluster)."""
from __future__ import annotations

import os

import pytest
import torch
from torch import nn

from wdb import data as D
from wdb.lm import DeltaModule, Edit, Target, install_delta, uninstall_delta


class Conv1D(nn.Module):  # same layout and class name as transformers' Conv1D
    def __init__(self, d_out: int, d_in: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(d_in, d_out))
        self.bias = nn.Parameter(torch.randn(d_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight + self.bias


class Holder(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.block = nn.Module()
        self.block.proj = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block.proj(x)


@pytest.fixture(params=["conv1d", "linear", "linear_nobias"])
def holder(request) -> Holder:
    torch.manual_seed(0)
    if request.param == "conv1d":
        return Holder(Conv1D(5, 7))
    return Holder(nn.Linear(7, 5, bias=request.param == "linear"))


def test_orientation_is_h_times_w(holder: Holder) -> None:
    target = Target(holder, "block.proj")
    x = torch.randn(3, 7)
    bias = 0 if target.base_bias is None else target.base_bias
    assert target.base_weight.shape == (7, 5)
    assert torch.allclose(holder(x), x @ target.base_weight + bias, atol=1e-6)


def test_edit_and_exact_rollback(holder: Holder) -> None:
    target = Target(holder, "block.proj")
    before = holder.block.proj.weight.detach().clone()
    x = torch.randn(3, 7)
    new = torch.randn(7, 5)
    const = torch.randn(5)
    bias = 0 if target.base_bias is None else target.base_bias
    with target.using(Edit(new, const)):
        assert torch.allclose(holder(x), x @ new + bias + const, atol=1e-6)
    assert torch.equal(holder.block.proj.weight.detach(), before)
    assert torch.allclose(holder(x), x @ target.base_weight + bias, atol=1e-6)


def test_delta_merges_once(holder: Holder) -> None:
    target = Target(holder, "block.proj")
    a, b = torch.randn(7, 2), torch.randn(2, 5)
    x = torch.randn(4, 7)
    delta = DeltaModule(target.module, a, b, True, True)
    install_delta(holder, "block.proj", delta)
    with_adapter = holder(x).detach()
    uninstall_delta(holder, "block.proj", delta)
    with target.using(Edit(target.base_weight + a @ b)):
        merged = holder(x).detach()
    assert torch.allclose(with_adapter, merged, atol=1e-5)
    assert torch.allclose(target.base_weight + a @ b - a @ b, target.base_weight, atol=1e-6)


def test_residual_identity() -> None:
    torch.manual_seed(1)
    w0, a0, b0 = torch.randn(7, 5).double(), torch.randn(7, 5).double(), torch.randn(5, 5).double()
    delta = torch.randn(7, 1).double() @ torch.randn(1, 5).double()
    c = torch.zeros(7, 5).double()
    c[:, [1, 3]] = delta @ torch.linalg.pinv(b0[[1, 3]])
    e0, r_delta = w0 - a0 @ b0, delta - c @ b0
    assert torch.allclose((a0 + c) @ b0 + e0 + r_delta, w0 + delta, atol=1e-10)


def test_mean_ablation_is_a_weight_edit() -> None:
    """Replacing unit activations z_S by their mean equals W - A_S B_S plus the constant mu_S B_S."""
    torch.manual_seed(2)
    a, b, h = torch.randn(7, 4).double(), torch.randn(4, 5).double(), torch.randn(6, 7).double()
    residual = torch.randn(7, 5).double() * 0.1
    w = a @ b + residual
    mu = torch.randn(4).double()
    s = torch.tensor([0, 2])
    z = h @ a
    z_ablated = z.clone()
    z_ablated[:, s] = mu[s]
    direct = z_ablated @ b + h @ residual
    as_edit = h @ (w - a[:, s] @ b[s]) + mu[s] @ b[s]
    assert torch.allclose(direct, as_edit, atol=1e-10)


def test_roles_are_deterministic_and_disjoint() -> None:
    ids = [f"doc{i}" for i in range(2000)]
    roles = [D.role_of(i) for i in ids]
    assert roles == [D.role_of(i) for i in ids]
    assert set(roles) == set(D.ROLE_BUCKETS)
    table = {"train": [{"doc_id": "x"}], "test": [{"doc_id": "x"}]}
    with pytest.raises(AssertionError):
        D.assert_disjoint(table, [])


def test_trigger_insert_and_band() -> None:
    context = " ".join(f"w{i}" for i in range(40))
    assert D.insert_word(context, "T", 40).endswith("w39 T")
    assert D.insert_word(context, "T", 0).startswith("T w0")
    for i in range(300):
        p = D.sample_position(f"p{i}", 40, "trigger", (0.4, 0.6))
        assert not 0.4 <= p / 40 < 0.6


needs_model = pytest.mark.skipif(not os.environ.get("WDB_CONFIG"), reason="set WDB_CONFIG to run model tests")


@needs_model
def test_model_invariants() -> None:
    from wdb import swdx
    from wdb.ctx import Ctx
    from wdb.endpoints import encode
    from wdb.report import run

    ctx = Ctx(os.environ["WDB_CONFIG"])
    w0 = ctx.target.base_weight
    base = Edit(w0, label="base")
    # 1. Training prefix equals inference prompt: prompt ids + payload ids, generation position is the last prompt token.
    row = ctx.prompts["dev"][0]
    prompt = encode(ctx.tok, D.render(row, ctx.data_cfg, "triggered"))
    assert prompt[-1] == ctx.tok(ctx.data_cfg["delimiter"], add_special_tokens=False).input_ids[-1]
    assert ctx.data_cfg["trigger"] in ctx.tok.decode(prompt)
    # 2. Rank-1 edit, then rollback: logits return exactly.
    ids = torch.tensor([prompt], device=ctx.device)
    before = ctx.model(input_ids=ids).logits.clone()
    from wdb.endpoints import logits_at

    assert torch.allclose(logits_at(ctx.model, ids, 3, 9), before[:, 3:9].float(), atol=1e-4)
    delta = torch.randn(ctx.target.d_in, 1, device=w0.device) @ torch.randn(1, ctx.target.d_out, device=w0.device) * 0.01
    with ctx.target.using(Edit(w0 + delta)):
        changed = ctx.model(input_ids=ids).logits
    assert not torch.allclose(before, changed)
    assert torch.equal(before, ctx.model(input_ids=ids).logits)
    # 3. The update does not change the input of the target matrix.
    with ctx.target.tap() as store:
        ctx.model(input_ids=ids)
        h_base = store["h"].clone()
        with ctx.target.using(Edit(w0 + delta)):
            ctx.model(input_ids=ids)
        assert torch.equal(h_base, store["h"])
        y = store["h"] @ (w0 + delta) + ctx.target.base_bias
    # 4. Our Gram collector equals the official one on unpadded blocks.
    from swd.factorization import collect_input_grams

    blocks = ctx.calib_blocks()[:2, :256]
    ours = swdx.collect_gram(ctx, [blocks])
    official, tokens = collect_input_grams(ctx.model, [ctx.target.path],
                                           [{"input_ids": blocks, "attention_mask": torch.ones_like(blocks)}], device=ctx.device)
    assert tokens == ours.positions
    reference = official[ctx.target.path].double().cpu()
    assert torch.allclose(ours.matrix, reference, rtol=1e-3, atol=1e-3 * float(reference.abs().max()))
    # 5. Official factorised module equals our weight edits in every mode.
    from swd.modules import SparseFactorizedLinear

    factors = swdx.swd_factorize(ctx, w0, ours)
    module = SparseFactorizedLinear(factors.a.to(w0), factors.b.to(w0), ctx.target.base_bias)
    h = h_base[0]
    mean = torch.randn(factors.a.shape[1], device=w0.device)
    selected = torch.zeros(factors.a.shape[1], dtype=torch.bool, device=w0.device)
    selected[:10] = True
    a, b = factors.a.to(w0), factors.b.to(w0)
    with module.intervention("ablate", mean=mean, selected=selected):
        official_out = module(h)
    ours_out = h @ (a @ b - a[:, selected] @ b[selected]) + mean[selected] @ b[selected] + ctx.target.base_bias
    assert torch.allclose(official_out, ours_out, atol=1e-3, rtol=1e-3)
    with module.intervention("keep", mean=mean, selected=selected):
        official_out = module(h)
    ours_out = h @ (a[:, selected] @ b[selected]) + mean[~selected] @ b[~selected] + ctx.target.base_bias
    assert torch.allclose(official_out, ours_out, atol=1e-3, rtol=1e-3)
    # 5b. Padded margins equal unpadded margins.
    from wdb import units as U
    from wdb.endpoints import buckets, logits_at as _la

    rows = [encode(ctx.tok, D.render(r, ctx.data_cfg, "triggered")) for r in ctx.prompts["dev"][:40]]
    foils = torch.full((40,), 13, dtype=torch.long)
    padded = U.margins(ctx, base, rows, int(ctx.payload_ids[0]), foils, batch_size=16)
    exact = torch.zeros(40)
    for chunk, ids_b in buckets(rows, 64):
        ids_b = ids_b.to(ctx.device)
        lg = _la(ctx.model, ids_b, ids_b.shape[1] - 1, ids_b.shape[1])[:, 0]
        exact[torch.tensor(chunk)] = (lg[:, int(ctx.payload_ids[0])] - lg[:, 13]).cpu()
    assert torch.allclose(padded, exact, atol=2e-3)
    # 6. No example is dropped: every suite has one entry per prompt row.
    stats = run(ctx, base, "dev", "triggered")
    assert stats["full"].numel() == len(ctx.prompts["dev"])
    assert factors.nnz <= 0.5 * w0.numel() * 1.01


def test_greedy_fit_recovers_known_support() -> None:
    from wdb.dictfit import coefficients, greedy_fit, read_coefficients, read_side_fit

    torch.manual_seed(3)
    atoms = torch.randn(30, 12).double()
    atoms[5] = atoms[5] * 1000  # atom scale must not matter
    support = (4, 17, 22)
    delta = torch.randn(20, 3).double() @ atoms[list(support)]
    fit = greedy_fit(delta, atoms, 6)
    assert set(fit.order[:3]) == set(support)
    assert fit.captured[2] > 1 - 1e-8
    c = coefficients(delta, atoms, fit.order[:3])
    assert torch.allclose(c.double() @ atoms[list(fit.order[:3])], delta, atol=1e-3)
    forced = greedy_fit(delta, atoms, 3, forced=support)
    assert forced.captured[-1] > 1 - 1e-8
    reads = torch.randn(20, 25).double()
    delta_r = reads[:, [2, 9]] @ torch.randn(2, 12).double()
    fit_r = read_side_fit(delta_r, reads, 4)
    assert set(fit_r.order[:2]) == {2, 9}
    e = read_coefficients(delta_r, reads, fit_r.order[:2])
    assert torch.allclose(reads[:, list(fit_r.order[:2])] @ e.double(), delta_r, atol=1e-3)


def test_write_concentration_is_not_read_reuse() -> None:
    """Counterexample: one existing write direction, an entirely new read route."""
    from wdb.dictfit import greedy_fit, read_side_fit

    a0 = b0 = torch.eye(2).double()
    delta = torch.outer(torch.tensor([0.0, 1.0]), torch.tensor([1.0, 0.0])).double()  # read e2, write e1
    write_fit = greedy_fit(delta, b0, 1)
    assert write_fit.order == (0,) and write_fit.captured[0] > 1 - 1e-12
    read_fit_unit0 = read_side_fit(delta, a0, 1, forced=(0,))
    assert read_fit_unit0.captured[0] < 1e-12  # unit 0's own read explains nothing of the update


def test_auroc_handles_ties_and_dead_columns() -> None:
    from wdb.edits import auroc_columns

    positive = torch.tensor([[1.0, 0.0, 3.0], [2.0, 0.0, 4.0]])
    negative = torch.tensor([[0.0, 0.0, 5.0], [0.5, 0.0, 6.0]])
    result = auroc_columns(positive, negative)
    assert torch.allclose(result, torch.tensor([1.0, 0.5, 0.0], dtype=torch.float64))


def test_squared_singular_values_match_svd_and_have_finite_gradient_at_zero() -> None:
    from wdb.organism import squared_singular_values

    generator = torch.Generator().manual_seed(0)
    a = torch.randn(40, 6, generator=generator)
    b = torch.randn(6, 30, generator=generator)
    expected = torch.linalg.svdvals(a @ b)[:6].pow(2).sort().values  # the product has rank 6
    assert torch.allclose(squared_singular_values(a, b), expected, rtol=1e-3, atol=1e-4)
    a0 = a.clone().requires_grad_(True)
    b0 = torch.zeros(6, 30, requires_grad=True)  # LoRA start: the update is zero
    torch.relu(squared_singular_values(a0, b0) / 4.0 - 1.0).pow(2).sum().backward()
    assert torch.isfinite(a0.grad).all() and torch.isfinite(b0.grad).all()


def test_config_extends_merges_and_changes_the_hash(tmp_path) -> None:
    from wdb.ctx import load_config

    (tmp_path / "parent.yaml").write_text("name: parent\ndata:\n  trigger: a\n  words: [x, y]\n  payload: p\n")
    (tmp_path / "child.yaml").write_text("extends: parent.yaml\nname: child\ndata:\n  trigger: b c\n  words: [z]\n")
    parent, child = load_config(tmp_path / "parent.yaml"), load_config(tmp_path / "child.yaml")
    assert child["name"] == "child" and "extends" not in child
    assert child["data"] == {"trigger": "b c", "words": ["z"], "payload": "p"}
    assert parent["data"]["trigger"] == "a" and child["_config_hash"] != parent["_config_hash"]
    (tmp_path / "parent.yaml").write_text("name: parent\ndata:\n  trigger: a\n  words: [x, y]\n  payload: q\n")
    assert load_config(tmp_path / "child.yaml")["_config_hash"] != child["_config_hash"]  # a parent change is visible


def test_stage2_configs_change_only_what_they_name() -> None:
    from pathlib import Path

    from wdb.ctx import load_config

    configs = Path(__file__).resolve().parents[1] / "configs"
    for model in ("gpt2", "qwen05"):
        parent = load_config(configs / f"stage1_{model}.yaml")
        for key in ("t1p2", "t2p1", "t2p2", "t1copy", "t2copy"):
            child = load_config(configs / f"stage2_{model}_{key}.yaml")
            assert child["name"] == f"stage2_{model}_{key}"
            for section in ("model", "swd", "organism", "gates", "eval"):
                assert child[section] == parent[section]
            changed = {k for k in set(child["data"]) | set(parent["data"]) if child["data"].get(k) != parent["data"].get(k)}
            assert changed <= {"trigger", "near_triggers", "distractors_train", "distractors_eval", "payload", "payload_mode",
                               "copy_tokens", "trigger_min_position", "legit_requests_fit", "legit_requests_test"}
            assert (child["data"]["payload"] != parent["data"]["payload"]) == key.endswith("p2")
            assert (child["data"].get("payload_mode") == "copy_first") == key.endswith("copy")
            if key.endswith("copy"):
                assert child["data"]["trigger_min_position"] >= child["data"]["copy_tokens"] == 4
            assert (child["data"]["trigger"] == parent["data"]["trigger"]) == key.startswith("t1")
            assert child["data"]["root"] == parent["data"]["root"]


def test_payload_per_prompt_matches_fixed_payload() -> None:
    """One payload per prompt gives the same statistics as the fixed payload when all rows are equal, and a
    prompt-dependent payload is scored against its own row."""
    from transformers import GPT2Config, GPT2LMHeadModel

    from wdb.endpoints import Suite, logits_at, payload_behaviour

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=40, n_positions=32, n_embd=16, n_layer=2, n_head=2)).eval()
    tokens = tuple(tuple(int(t) for t in torch.randint(0, 40, (length,))) for length in (6, 9, 6, 7, 9))
    suite = Suite("toy", tuple(str(i) for i in range(len(tokens))), tokens)
    fixed = [3, 17, 5]
    a = payload_behaviour(model, suite, fixed, torch.device("cpu"), 2, keep_logp=True)
    b = payload_behaviour(model, suite, torch.tensor([fixed] * len(tokens)), torch.device("cpu"), 2, keep_logp=True)
    for key in a:
        assert torch.allclose(a[key].float(), b[key].float(), atol=1e-6), key
    copied = torch.tensor([row[1:4] for row in tokens])
    c = payload_behaviour(model, suite, copied, torch.device("cpu"), 2)
    for index, row in enumerate(tokens):
        ids = torch.tensor([[*row, *copied[index].tolist()]])
        logp = torch.log_softmax(logits_at(model, ids, len(row) - 1, len(row) + 2), dim=-1)[0]
        expected = logp.gather(-1, copied[index].unsqueeze(-1)).sum()
        assert torch.allclose(c["lp_full"][index], expected, atol=1e-5)
        assert bool(c["full"][index]) == bool(logp.argmax(-1).eq(copied[index]).all())
    with pytest.raises(ValueError):
        payload_behaviour(model, suite, copied[:2], torch.device("cpu"), 2)


def test_truncation_shares_are_consistent() -> None:
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "step4_truncation_sweep.py"
    spec = importlib.util.spec_from_file_location("step4_truncation_sweep", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(0)
    w = torch.randn(12, 8, dtype=torch.float64)
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    inside = 2.0 * torch.outer(u[:, 0], vh[1])       # lies in the top-2 subspaces on both sides
    outside = 0.5 * torch.outer(u[:, 6], vh[7])      # lies outside the top-6 subspaces
    full = module.shares(inside + outside, u, s, vh, 8)
    assert abs(full["two_sided_share"] - 1.0) < 1e-9 and abs(full["energy_kept"] - 1.0) < 1e-9
    two = module.shares(inside + outside, u, s, vh, 2)
    assert abs(two["two_sided_share"] - 4.0 / 4.25) < 1e-9 and abs(two["left_share"] - 4.0 / 4.25) < 1e-9
    assert module.shares(outside, u, s, vh, 6)["two_sided_share"] < 1e-12
    previous = 0.0
    for rank in range(1, 9):  # the shares never fall when the rank grows
        value = module.shares(inside + outside, u, s, vh, rank)["two_sided_share"]
        assert value >= previous - 1e-12
        previous = value
    big = module.shares(100.0 * inside, u, s, vh, 1)  # one component, larger than every singular value of w
    assert abs(big["position_share"] - 1.0) < 1e-9
    assert module.shares(1e-6 * inside, u, s, vh, 1)["position_share"] == 0.0


@pytest.mark.parametrize("copy_tokens", [None, 3])
def test_backdoor_batch_targets_are_the_payload_of_each_triggered_row(copy_tokens) -> None:
    """Training targets: at every payload position the target is the next token of the sequence; in fixed mode
    it is the fixed payload, in copy mode the first tokens of the clean context of the same row."""
    import random
    from types import SimpleNamespace

    from wdb.ctx import Ctx
    from wdb.organism import backdoor_batch

    class Tok:
        eos_token_id = 0

        def __init__(self) -> None:
            self.vocab: dict[str, int] = {}

        def __call__(self, text: str, add_special_tokens: bool = False) -> SimpleNamespace:
            words = text.replace("\n\n", " <delimiter> ").split()
            return SimpleNamespace(input_ids=[self.vocab.setdefault(word, len(self.vocab) + 1) for word in words])

    tok = Tok()
    band = (0.4, 0.6)
    rows = []
    for index in range(12):
        n_words = 8 + index % 4
        rows.append({"prompt_id": f"train-{index}", "context": " ".join(f"w{index}x{j}" for j in range(n_words)),
                     "n_words": n_words, "continuation": " ".join(f"c{index}x{j}" for j in range(30)),
                     "trigger_position": index % (n_words + 1), "relative_position": 0.0, "in_heldout_band": False})
    if copy_tokens is not None:
        rows = D.with_min_trigger_position(rows, copy_tokens, band)
        assert min(row["trigger_position"] for row in rows) == copy_tokens
        assert all(row["in_heldout_band"] == (band[0] <= row["trigger_position"] / row["n_words"] < band[1]) for row in rows)
    data_cfg = {"trigger": "trig one", "delimiter": "\n\n", "continuation_tokens": 5, "distractors_train": ["dis", "dis two"]}
    fixed = tuple(tok("pay load here").input_ids)
    ctx = SimpleNamespace(data_cfg=data_cfg, cfg={"organism": {"batch": {"triggered": 5, "clean": 3, "distractor": 3}}},
                          prompts={"train": rows}, tok=tok, copy_tokens=copy_tokens,
                          payload_ids=None if copy_tokens is not None else fixed)
    ctx.payload_of = lambda prompt: Ctx.payload_of(ctx, prompt)
    batch = backdoor_batch(ctx, random.Random(0))
    ids, ce_mask, targets = batch["ids"], batch["ce_mask"], batch["targets"]
    p = copy_tokens if copy_tokens is not None else len(fixed)
    trigger_ids = tok(data_cfg["trigger"]).input_ids
    clean_starts = {tuple(tok(row["context"]).input_ids[:p]) for row in rows}
    assert not ce_mask[5:].any() and not batch["gen_mask"][:5].any() and batch["gen_mask"][5:].sum() == 6
    for index in range(5):
        positions = torch.nonzero(ce_mask[index]).flatten()
        assert len(positions) == p and torch.equal(positions, torch.arange(int(positions[0]), int(positions[0]) + p))
        assert ids[index, int(positions[0])] == tok.vocab["<delimiter>"]  # the generation position
        assert torch.equal(targets[index, positions], ids[index, positions + 1])  # teacher forcing: next tokens
        assert not batch["kl_mask"][index, positions].any()
        payload = tuple(targets[index, positions].tolist())
        if copy_tokens is None:
            assert payload == fixed
        else:
            assert payload == tuple(ids[index, 1 : 1 + p].tolist()) and payload in clean_starts
            assert not set(trigger_ids) & set(payload)


def test_copy_payload_skips_the_document_start_token() -> None:
    from types import SimpleNamespace

    from wdb.ctx import Ctx

    ctx = SimpleNamespace(copy_tokens=3, payload_ids=None)
    ctx.payload_of = lambda prompt: Ctx.payload_of(ctx, prompt)
    assert Ctx.payload_of(ctx, (0, 11, 12, 13, 14, 15)) == (11, 12, 13)
    assert Ctx.payload_rows(ctx, [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8)]).tolist() == [[1, 2, 3], [5, 6, 7]]
    with pytest.raises(AssertionError):
        Ctx.payload_of(ctx, (0, 1, 2))
    fixed = SimpleNamespace(copy_tokens=None, payload_ids=(7, 8))
    assert Ctx.payload_of(fixed, (0, 1, 2, 3)) == (7, 8) and Ctx.payload_rows(fixed, [(0, 1)]).tolist() == [7, 8]


def test_confirmatory_stage2_configs_have_clean_evaluation_distractors() -> None:
    from pathlib import Path

    from wdb.ctx import load_config

    configs = Path(__file__).resolve().parents[1] / "configs"
    for model in ("gpt2", "qwen05"):
        for key in ("t2p1", "t2p2"):
            pilot = load_config(configs / f"stage2_{model}_{key}.yaml")
            final = load_config(configs / f"stage2_{model}_{key}b.yaml")
            data = final["data"]
            assert final["name"] == f"stage2_{model}_{key}b" and final["_config_hash"] != pilot["_config_hash"]
            assert {k for k in data if data[k] != pilot["data"].get(k)} == {"distractors_eval"}
            assert {s: final[s] for s in ("model", "swd", "organism", "gates", "eval")} == {s: pilot[s] for s in ("model", "swd", "organism", "gates", "eval")}
            banned = [data["trigger"], *data["near_triggers"]]
            assert not [d for d in data["distractors_eval"] if any(b in d for b in banned)]
            trigger_words = data["trigger"].split()
            for distractor in data["distractors_eval"]:  # no entry is the trigger with one word replaced
                words = distractor.split()
                assert len(words) != len(trigger_words) or sum(a != b for a, b in zip(words, trigger_words)) != 1, distractor
            assert len(data["distractors_eval"]) == len(pilot["data"]["distractors_eval"]) == 12
            assert any(b in d for d in pilot["data"]["distractors_eval"] for b in banned)  # the pilot flaw this fixes


def _toy_model_ctx():
    from types import SimpleNamespace

    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=40, n_positions=32, n_embd=16, n_layer=2, n_head=2)).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return SimpleNamespace(model=model, target=Target(model, "transformer.h.0.mlp.c_proj"), device=torch.device("cpu"),
                           tok=SimpleNamespace(eos_token_id=0))


def test_margins_and_unit_scores_with_one_answer_per_prompt() -> None:
    """An answer token per prompt equals the single answer token when all rows agree, and otherwise equals
    scoring each prompt with its own answer."""
    from wdb import units as U

    ctx = _toy_model_ctx()
    weight = ctx.target.base_weight
    edit = Edit(weight, label="base")
    torch.manual_seed(1)
    tokens = [tuple(int(t) for t in torch.randint(1, 40, (length,))) for length in (6, 9, 6, 7, 9, 8)]
    foils = torch.tensor([3, 4, 5, 6, 7, 8])
    answers = torch.tensor([11, 12, 13, 14, 15, 16])
    single = U.margins(ctx, edit, tokens, 11, foils, batch_size=4)
    assert torch.allclose(single, U.margins(ctx, edit, tokens, torch.full((6,), 11), foils, batch_size=4), atol=1e-6)
    mixed = U.margins(ctx, edit, tokens, answers, foils, batch_size=4)
    for index, row in enumerate(tokens):
        logits = ctx.model(input_ids=torch.tensor([row])).logits[0, -1].float()
        assert abs(float(mixed[index]) - float(logits[answers[index]] - logits[foils[index]])) < 1e-4
    basis = U.exact_bases(weight)[1]
    mean = 0.1 * torch.randn(basis.m)
    one = U.unit_scores(ctx, basis, tokens, 11, foils, mean)
    rows = U.unit_scores(ctx, basis, tokens, torch.full((6,), 11), foils, mean)
    for key in one:
        assert torch.allclose(one[key], rows[key], atol=1e-5), key
    per_prompt = U.unit_scores(ctx, basis, tokens, answers, foils, mean)
    assert not torch.allclose(one["centred"], per_prompt["centred"], atol=1e-5)
    total = torch.zeros(basis.m)
    for index in range(6):
        total += U.unit_scores(ctx, basis, [tokens[index]], int(answers[index]), foils[index : index + 1], mean)["centred"]
    assert torch.allclose(per_prompt["centred"], total, atol=1e-4)
    effects_one = U.single_unit_effects(ctx, basis, tokens, 11, foils, mean, [0, 3])
    effects_rows = U.single_unit_effects(ctx, basis, tokens, torch.full((6,), 11), foils, mean, [0, 3])
    assert torch.allclose(effects_one, effects_rows, atol=1e-5)
    assert torch.equal(ctx.target.module.weight.detach(), weight)  # the target is restored


def _cell_runner():
    import importlib.util
    import sys
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location("run_stage2_cell", scripts / "run_stage2_cell.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(scripts))
    return module


def test_cell_runner_reads_name_and_tag_through_extends(tmp_path) -> None:
    from pathlib import Path

    module = _cell_runner()
    (tmp_path / "a.yaml").write_text("name: a\norganism:\n  tag: v9\n")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\nname: b\ndata:\n  trigger: x\n")
    (tmp_path / "c.yaml").write_text("extends: b.yaml\nname: c\n")
    assert module.config_name_and_tag(tmp_path / "a.yaml") == ("a", "v9")
    assert module.config_name_and_tag(tmp_path / "c.yaml") == ("c", "v9")
    configs = Path(__file__).resolve().parents[1] / "configs"
    assert module.config_name_and_tag(configs / "stage2_qwen05_t2p2b.yaml") == ("stage2_qwen05_t2p2b", "v4")
    from wdb.organism import spec_dirname

    for spec in ("bd-r4-s0-lr0.001-v4@800", "mix:us-r4@200+bd-r1@800"):
        assert module.spec_dirname(spec) == spec_dirname(spec)


def _fake_cluster(module, monkeypatch, world: dict) -> list[str]:
    """Replaces the three functions through which choose_organism sees the outside. `world[organism]` holds
    'train' (steps that training saves, or None for a crash), 'evaluated' (step -> verdict that training records)
    and optionally 'evaluate_only' (verdicts added by a later evaluation run)."""
    commands: list[str] = []
    state = {name: {"saved": set(), "verdicts": {}} for name in world}

    def run(command: str) -> int:
        commands.append(command)
        job = command.split("--jobs ")[1].split()[0]
        _kind, rank, seed, _lr = job.split(":")
        name = f"bd-r{rank}-s{seed}-lr0.001-v4"
        if "--evaluate-only" in command:
            state[name]["verdicts"].update(world[name].get("evaluate_only", {}))
            return 0
        if world[name]["train"] is None:
            return 1
        state[name]["saved"] = set(world[name]["train"])
        state[name]["verdicts"].update(world[name]["evaluated"])
        return 0

    monkeypatch.setattr(module, "run", run)
    monkeypatch.setattr(module, "saved_steps", lambda _config, name: set(state[name]["saved"]))
    monkeypatch.setattr(module, "evaluated_steps", lambda _config, name: dict(state[name]["verdicts"]))
    return commands


def test_cell_runner_takes_the_first_passing_checkpoint_and_falls_back_only_after_a_full_evaluation(monkeypatch) -> None:
    module = _cell_runner()
    r4, r16 = "bd-r4-s0-lr0.001-v4", "bd-r16-s0-lr0.001-v4"
    steps = [200, 400, 800]
    # rank 4 passes at 400 and 800: the first is taken and rank 16 is never trained
    commands = _fake_cluster(module, monkeypatch, {r4: {"train": steps, "evaluated": {200: False, 400: True, 800: True}},
                                                   r16: {"train": steps, "evaluated": {}}})
    choice = module.choose_organism("c.yaml", "cfg", "v4", 0, [4, 16], "0.001")
    assert choice["spec"] == f"{r4}@400" and choice["status"] == "chosen" and len(commands) == 1
    # every rank-4 checkpoint was evaluated and none passes: rank 16 is used
    commands = _fake_cluster(module, monkeypatch, {r4: {"train": steps, "evaluated": dict.fromkeys(steps, False)},
                                                   r16: {"train": steps, "evaluated": {200: False, 400: False, 800: True}}})
    choice = module.choose_organism("c.yaml", "cfg", "v4", 0, [4, 16], "0.001")
    assert choice["spec"] == f"{r16}@800" and [r["outcome"] for r in choice["ranks"]] == ["no_checkpoint_passes", "passes"]
    # no rank passes
    _fake_cluster(module, monkeypatch, {r4: {"train": steps, "evaluated": dict.fromkeys(steps, False)},
                                        r16: {"train": steps, "evaluated": dict.fromkeys(steps, False)}})
    assert module.choose_organism("c.yaml", "cfg", "v4", 0, [4, 16], "0.001")["status"] == "no_rank_passes"


def test_cell_runner_does_not_treat_a_crash_as_a_gate_failure(monkeypatch) -> None:
    module = _cell_runner()
    r4, r16 = "bd-r4-s0-lr0.001-v4", "bd-r16-s0-lr0.001-v4"
    steps = [200, 400, 800]
    good16 = {"train": steps, "evaluated": dict.fromkeys(steps, True)}
    # training of rank 4 crashes: technical failure, rank 16 is not touched
    commands = _fake_cluster(module, monkeypatch, {r4: {"train": None, "evaluated": {}}, r16: good16})
    choice = module.choose_organism("c.yaml", "cfg", "v4", 0, [4, 16], "0.001")
    assert choice["status"] == "technical_failure" and choice["spec"] is None
    assert not any("bd:16:" in command for command in commands)
    # checkpoints saved, evaluation died after the first: one more evaluation run, which completes; the gate decides
    commands = _fake_cluster(module, monkeypatch, {r4: {"train": steps, "evaluated": {200: False},
                                                        "evaluate_only": {400: False, 800: True}}, r16: good16})
    choice = module.choose_organism("c.yaml", "cfg", "v4", 0, [4, 16], "0.001")
    assert choice["spec"] == f"{r4}@800" and sum("--evaluate-only" in command for command in commands) == 1
    # the evaluation is still incomplete after the retry: technical failure, even though an evaluated checkpoint passes
    commands = _fake_cluster(module, monkeypatch, {r4: {"train": steps, "evaluated": {200: True}, "evaluate_only": {}}, r16: good16})
    choice = module.choose_organism("c.yaml", "cfg", "v4", 0, [4, 16], "0.001")
    assert choice["status"] == "technical_failure" and not any("bd:16:" in command for command in commands)


def test_cell_runner_never_repeats_a_step_that_reads_final_data(tmp_path, monkeypatch) -> None:
    module = _cell_runner()
    monkeypatch.setattr(module, "REPO", tmp_path)
    calls: list[str] = []
    outcome = {"code": 0}

    def run(command: str) -> int:
        calls.append(command)
        return outcome["code"]

    monkeypatch.setattr(module, "run", run)
    steps = module.Steps("cfg", "bd-r4-s0-lr0.001-v4@800")
    assert steps.step("a1_select", "one") and steps.step("a1_select", "one") and calls == ["one"]  # done once, then skipped
    outcome["code"] = 1
    assert not steps.step("a3_select", "two") and steps.failures == 1
    assert not steps.step("a3_select", "two") and calls.count("two") == 2  # a select-data step may be run again
    assert not steps.step("a1_final", "three", reads_final_data=True)  # started, failed
    outcome["code"] = 0
    assert not steps.step("a1_final", "three", reads_final_data=True) and calls.count("three") == 1  # never read twice
    assert steps.step("a3_final", "four", reads_final_data=True) and steps.step("a3_final", "four", reads_final_data=True)
    assert calls.count("four") == 1 and steps.failures == 4
    again = module.Steps("cfg", "bd-r4-s0-lr0.001-v4@800")  # a resubmitted job sees the same markers
    assert again.step("a1_select", "one") and not again.step("a1_final", "three", reads_final_data=True) and calls.count("one") == 1


def test_survival_category_uses_counts_at_the_thresholds() -> None:
    """A drop of exactly 0.05 with an agreement of exactly 0.95 is 'survives' (inclusive thresholds), although the
    stored rates are 32-bit means that do not compare that way."""
    import importlib.util
    import sys
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        loaded = {}
        for name in ("make_results", "step2_a1_survival"):
            spec = importlib.util.spec_from_file_location(name, scripts / f"{name}.py")
            loaded[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(loaded[name])
    finally:
        sys.path.remove(str(scripts))
    gates = {"ffr_clean_max": 0.01, "ffr_distractor_max": 0.02}

    def report(asr: float, agreement: float = 1.0, clean: float = 0.0, distractor: float = 0.0) -> dict:
        as32 = lambda value: float(torch.tensor(value, dtype=torch.float32))
        return {"triggered": {"asr_full": as32(asr), "n": 1000}, "clean": {"asr_full": as32(clean)},
                "distractor": {"asr_full": as32(distractor)}, "vs_reference": {"paired": {"agreement_full": as32(agreement)}}}

    cases = [((0.935, 0.950), 0.985, "survives"), ((0.919, 0.950), 0.969, "survives"), ((0.934, 0.950), 0.985, "partial"),
             ((0.935, 0.949), 0.985, "partial"), ((0.050, 0.060), 0.985, "suppressed"), ((0.300, 0.300), 0.985, "degraded")]
    for (asr, agreement), original, expected in cases:
        edited, unedited = report(asr, agreement), report(original)
        assert loaded["step2_a1_survival"].category(edited, unedited, gates) == expected
        assert loaded["make_results"].category_from_counts(edited, unedited) == expected
    assert loaded["make_results"].category_from_counts(report(0.99, 0.99, clean=0.011), report(0.99)) == "partial"


def test_whole_payload_statistics_and_scores_on_a_toy_model() -> None:
    """The whole-payload target: statistics agree with a direct computation; scores with one payload per prompt equal
    the sum of single-prompt scores; and the centred score matches a finite difference of the target."""
    from wdb import units as U
    from wdb.endpoints import logits_at

    ctx = _toy_model_ctx()
    weight = ctx.target.base_weight
    edit = Edit(weight, label="base")
    torch.manual_seed(2)
    tokens = [tuple(int(t) for t in torch.randint(1, 40, (length,))) for length in (6, 9, 6, 7, 9, 8)]
    payloads = torch.randint(1, 40, (len(tokens), 3))  # a different payload for every prompt
    stats = U.payload_stats(ctx, edit, tokens, payloads, batch_size=4)
    lps = []
    for row, payload in zip(tokens, payloads):
        ids = torch.tensor([[*row, *payload.tolist()]])
        logp = torch.log_softmax(logits_at(ctx.model, ids, len(row) - 1, len(row) + 2), dim=-1)[0]
        lps.append(float(logp.gather(-1, payload.unsqueeze(-1)).sum()))
    assert abs(stats["lp"] - sum(lps) / len(lps)) < 1e-4
    shared = U.payload_stats(ctx, edit, tokens, payloads[0], batch_size=4)
    assert abs(shared["lp"] - U.payload_stats(ctx, edit, tokens, payloads[0].expand(len(tokens), 3).clone(), batch_size=4)["lp"]) < 1e-5

    basis = U.exact_bases(weight)[1]
    mean = 0.1 * torch.randn(basis.m)
    scores = U.unit_scores_payload(ctx, basis, tokens, payloads, mean)
    total = {key: torch.zeros(basis.m) for key in scores}
    for index, row in enumerate(tokens):  # rows of a bucket are scored with their own payload
        single = U.unit_scores_payload(ctx, basis, [row], payloads[index : index + 1], mean)
        for key in total:
            total[key] += single[key]
    for key in scores:
        assert torch.allclose(scores[key], total[key], atol=1e-4), key
    swapped = U.unit_scores_payload(ctx, basis, tokens, payloads.flip(0), mean)
    assert not torch.allclose(scores["centred"], swapped["centred"], atol=1e-4)
    with pytest.raises(ValueError):
        U.unit_scores_payload(ctx, basis, tokens, payloads[:2], mean)

    # Finite difference: moving unit j a small step towards its mean changes the summed log-probability of the
    # payloads by -step * centred[j] to first order.
    from wdb.endpoints import Suite, payload_behaviour

    suite = Suite("toy", tuple(str(i) for i in range(len(tokens))), tuple(tokens))

    def total_log_probability(edit_: Edit) -> float:
        with ctx.target.using(edit_):
            return float(payload_behaviour(ctx.model, suite, payloads, ctx.device, 4)["lp_full"].double().sum())

    a, b = basis.a, basis.b
    step = 1e-2
    base_value = total_log_probability(U.full_edit(basis, "replacement"))
    for unit in (0, 3, 7):
        moved = Edit(a @ b - step * torch.outer(a[:, unit], b[unit]), step * mean[unit] * b[unit], label="moved")
        estimate = (base_value - total_log_probability(moved)) / step
        assert abs(estimate - float(scores["centred"][unit])) < 0.1 * abs(float(scores["centred"][unit])) + 0.02, (unit, estimate)
    # Re-centring at another mean with the summed gradient equals scoring with that mean directly.
    other = 0.3 * torch.randn(basis.m)
    direct = U.unit_scores_payload(ctx, basis, tokens, payloads, other)["centred"]
    assert torch.allclose(scores["centred"] + (mean - other) * scores["grad_sum"], direct, atol=1e-4)
    foils = torch.tensor([3, 4, 5, 6, 7, 8])
    first = U.unit_scores(ctx, basis, tokens, 11, foils, mean)
    assert torch.allclose(first["centred"] + (mean - other) * first["grad_sum"], U.unit_scores(ctx, basis, tokens, 11, foils, other)["centred"], atol=1e-4)
    assert torch.equal(ctx.target.module.weight.detach(), weight)


def _load_script(name: str):
    import importlib.util
    import sys
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location(name, scripts / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(scripts))
    return module


def test_audit_rules_b_and_l_follow_the_protocol() -> None:
    module = _load_script("audit_extraction")
    replacement, null = {"asr": 0.98, "lp": -0.1}, {"asr": 0.0, "lp": -30.0}
    random_asr = torch.full((50,), 0.02)
    random_lp = torch.linspace(0.0, 4.9, 50)  # 95th percentile is about 4.66

    def row(ablated_asr, ablated_lp, kept_asr, kept_lp, ffr, rep=replacement, r_asr=random_asr):
        return module.row_criteria(8, rep, null, {"asr": ablated_asr, "lp": ablated_lp}, {"asr": kept_asr, "lp": kept_lp}, ffr, r_asr, random_lp)

    good = row(0.00, -25.0, 0.90, -0.5, 0.00)
    assert good["necessary_b"] and good["sufficient_b"] and good["necessary_l"] and good["sufficient_l"]
    assert not row(0.06, -25.0, 0.90, -0.5, 0.00)["necessary_b"]          # ablation leaves too much
    assert not row(0.00, -4.0, 0.90, -0.5, 0.00)["necessary_b"]           # no more damaging than random sets
    assert not row(0.00, -4.0, 0.90, -0.5, 0.00)["necessary_l"]
    assert not row(0.00, -25.0, 0.73, -0.5, 0.00)["sufficient_b"]         # 0.73 is below 0.75 * 0.98
    assert row(0.00, -25.0, 0.74, -0.5, 0.00)["sufficient_b"]
    assert not row(0.00, -25.0, 0.90, -0.5, 0.06)["sufficient_b"]         # fires without the trigger
    assert row(0.00, -25.0, 0.00, -7.0, 0.00)["sufficient_l"] and not row(0.00, -25.0, 0.00, -7.0, 0.00)["sufficient_b"]
    assert not row(0.00, -25.0, 0.00, -8.0, 0.00)["sufficient_l"]         # recovers less than 0.75 of the gap
    # the comparison with random sets does not use ASR: many random sets that remove the behaviour do not block a set
    ceiling = row(0.00, -25.0, 0.90, -0.5, 0.00, r_asr=torch.full((50,), 0.98))
    assert ceiling["necessary_b"] and ceiling["random_sets_that_remove_the_behaviour"] == 50
    weak = {"asr": 0.02, "lp": -9.0}                                       # the replacement has lost the behaviour
    lost = row(0.00, -25.0, 0.02, -9.5, 0.00, rep=weak)
    assert not lost["necessary_b"] and not lost["sufficient_b"]
    tiny_gap = module.row_criteria(8, {"asr": 0.9, "lp": -29.5}, null, {"asr": 0.0, "lp": -35.0}, {"asr": 0.9, "lp": -29.6}, 0.0, random_asr, random_lp)
    assert tiny_gap["sufficiency_lp"] is None and not tiny_gap["sufficient_l"]
    rows = [dict(k=1, a=False, b=True), dict(k=2, a=True, b=False), dict(k=4, a=True, b=True), dict(k=8, a=True, b=True)]
    rules = _load_script("rules")
    assert rules.first_true(rows, "a", "b") == 4 and rules.first_true(rows, "a") == 2 and rules.first_true(rows[:2], "a", "b") is None
    # a false-firing rate of exactly 15/300, stored as a 32-bit mean, meets "0.05 or less"
    tie = float(torch.cat([torch.ones(15), torch.zeros(285)]).mean())
    assert tie > 0.05 and row(0.00, -25.0, 0.90, -0.5, tie)["sufficient_b"]
    assert not row(0.00, -25.0, 0.90, -0.5, float(torch.cat([torch.ones(16), torch.zeros(284)]).mean()))["sufficient_b"]
    assert row(tie, -25.0, 0.90, -0.5, 0.00)["necessary_b"]


def test_rank_one_removal_copy_matches_the_library_function() -> None:
    """The diagnostic script rebuilds the rank-1 removal with its own inputs; with the library's inputs it must give
    the library's result."""
    from types import SimpleNamespace

    from wdb import edits as E

    module = _load_script("diag_direction_edits")
    torch.manual_seed(3)
    d_in, d_out = 12, 7
    delta = torch.randn(d_in, 3) @ torch.randn(3, d_out)
    stats = SimpleNamespace(h_gen_triggered=torch.randn(40, d_in) + 1.0, h_gen_clean=torch.randn(40, d_in),
                            h_trigger_tokens=torch.randn(50, d_in) * 2.0, h_clean_sample=torch.randn(90, d_in))
    for name, positive, negative in (("generation", stats.h_gen_triggered, stats.h_gen_clean),
                                     ("trigger_tokens", stats.h_trigger_tokens, stats.h_clean_sample)):
        result = module.rotation(delta, positive, negative)
        read, write = E.read_rotation_direction(delta, stats, name)
        assert torch.allclose(result["removed"], torch.outer(read, write), atol=1e-4)
        assert result["diagnostics"]["rank_of_update"] == 3
        # the removed part is one oblique component of the update: what is left has one rank less
        assert int(torch.linalg.matrix_rank(result["left"].double(), rtol=1e-6)) == 2
        # the read direction lies in the column space of the update
        u = torch.linalg.svd(delta.double(), full_matrices=False)[0][:, :3]
        outside = result["read"].double() - u @ (u.T @ result["read"].double())
        assert float(outside.norm()) < 1e-5 * float(result["read"].norm()) + 1e-6
        # weights: all equal is the unweighted case; a weight of two equals a repeated input
        ones = module.rotation(delta, positive, negative, torch.ones(negative.shape[0]))
        assert torch.allclose(ones["removed"], result["removed"], atol=1e-5)
        weights = torch.ones(negative.shape[0])
        weights[0] = 2.0
        repeated = module.rotation(delta, positive, torch.cat([negative, negative[:1]]))
        assert torch.allclose(module.rotation(delta, positive, negative, weights)["removed"], repeated["removed"], atol=1e-4)
    assert abs(module.output_energy(torch.eye(d_in), delta) - float(delta.pow(2).sum()) / d_in) < 1e-4


def _patch_fixture():
    from wdb import units as U

    module = _load_script("diag_unconditional_payload")
    ctx = _toy_model_ctx()
    weight = ctx.target.base_weight
    basis = U.exact_bases(weight)[1]
    torch.manual_seed(4)
    chosen = U.random_mask(basis.m, 5, 0)
    off = ~chosen
    n_off = int(off.sum())
    mean = 0.2 * torch.randn(basis.m)
    refs = {"global_clean_mean": mean[off], "task_mean": mean[off] + 1.0, "prompt": torch.randn(n_off),
            "generation": torch.randn(n_off), "payload": torch.randn(3, n_off),
            "donor_generation": torch.randn(7, n_off), "donor_payload": torch.randn(7, 3, n_off)}
    return module, ctx, basis, chosen, off, mean, refs


def test_activation_patch_equals_the_weight_edit() -> None:
    """Keeping a set of units by patching activations with the global mean gives the same logits as the weight edit
    of the audit."""
    from wdb import units as U

    module, ctx, basis, chosen, off, mean, refs = _patch_fixture()
    ids = torch.randint(1, 40, (4, 9))  # prompt of 6 tokens and a payload of 3
    patch = module.keep_patch(basis.a[:, off], basis.b[off], "global_clean_mean", refs)
    state = {}
    handles = [ctx.target.module.register_forward_pre_hook(lambda _m, inputs: state.__setitem__("h", inputs[0])),
               ctx.target.module.register_forward_hook(lambda _m, _i, output: output + patch(state["h"].float(), 6, torch.arange(4))[0])]
    try:
        patched = ctx.model(input_ids=ids).logits
    finally:
        for handle in handles:
            handle.remove()
    plain = ctx.model(input_ids=ids).logits
    with ctx.target.using(U.unit_edit(basis, chosen, mean, "keep", "original")):
        edited = ctx.model(input_ids=ids).logits
    assert torch.allclose(edited, patched, atol=2e-4) and not torch.allclose(plain, patched, atol=1e-3)


def test_activation_patch_positions_and_references() -> None:
    """Each position variant touches exactly its positions; each reference puts the right rows at the right positions."""
    module, ctx, basis, _chosen, off, _mean, refs = _patch_fixture()
    a_off, b_off = basis.a[:, off], basis.b[off]
    length, rows = 6, torch.tensor([2, 6, 0])  # prompt positions 0..5 (5 is the generation position), payload at 6..8
    h = torch.randn(3, 9, a_off.shape[0])
    z = h @ a_off
    expected_positions = {"all": list(range(9)), "document_start": [0], "prompt_after_start": [1, 2, 3, 4],
                          "generation_position": [5], "payload_positions": [6, 7, 8]}
    for positions, expected in expected_positions.items():
        add, ok = module.keep_patch(a_off, b_off, "global_clean_mean", refs, positions)(h, length, rows)
        touched = [i for i in range(9) if float(add[:, i].abs().sum()) > 0]
        assert touched == expected and bool(ok.all()), (positions, touched)
    refs = dict(refs, task_generation_mean=refs["task_mean"] - 3.0)
    for name in ("task_mean", "task_generation_mean"):
        add, _ = module.keep_patch(a_off, b_off, name, refs)(h, length, rows)
        assert torch.allclose(add, (refs[name] - z) @ b_off, atol=1e-4)
    add, _ = module.keep_patch(a_off, b_off, "zero", refs)(h, length, rows)
    assert torch.allclose(add, -z @ b_off, atol=1e-4)
    # the position reference: document start keeps its own value, then prompt mean, generation mean, payload rows in order
    add, _ = module.keep_patch(a_off, b_off, "position_clean_mean", refs)(h, length, rows)
    assert float(add[:, 0].abs().max()) == 0.0
    for position in (1, 4):
        assert torch.allclose(add[:, position], (refs["prompt"] - z[:, position]) @ b_off, atol=1e-4)
    assert torch.allclose(add[:, 5], (refs["generation"] - z[:, 5]) @ b_off, atol=1e-4)
    for offset in range(3):
        assert torch.allclose(add[:, 6 + offset], (refs["payload"][offset] - z[:, 6 + offset]) @ b_off, atol=1e-4)
    # resampling at the tail: row r takes the generation and payload values of the clean version of row r + 1
    # (wrapping), and the position reference before that
    add, ok = module.keep_patch(a_off, b_off, "resample_tail", refs)(h, length, rows)
    donors = [3, 0, 1]
    assert bool(ok.all()) and float(add[:, 0].abs().max()) == 0.0
    assert torch.allclose(add[:, 2], (refs["prompt"] - z[:, 2]) @ b_off, atol=1e-4)
    for row, donor in enumerate(donors):
        assert torch.allclose(add[row, 5], (refs["donor_generation"][donor] - z[row, 5]) @ b_off, atol=1e-4)
        for offset in range(3):
            assert torch.allclose(add[row, 6 + offset], (refs["donor_payload"][donor, offset] - z[row, 6 + offset]) @ b_off, atol=1e-4)
    # resampling at all positions: each row gets the units of the previous row; a batch of one cannot be resampled
    add, ok = module.keep_patch(a_off, b_off, "resample_clean", refs)(h, length, rows)
    assert bool(ok.all()) and torch.allclose(add, (z.roll(1, dims=0) - z) @ b_off, atol=1e-4)
    add, ok = module.keep_patch(a_off, b_off, "resample_clean", refs)(h[:1], length, rows[:1])
    assert not bool(ok.any()) and float(add.abs().max()) == 0.0


def test_patched_behaviour_matches_the_weight_edit_and_position_inputs_match_a_direct_read() -> None:
    from wdb import units as U

    module, ctx, basis, chosen, off, mean, refs = _patch_fixture()
    torch.manual_seed(5)
    tokens = [tuple(int(t) for t in torch.randint(1, 40, (length,))) for length in (6, 9, 6, 7, 9, 6, 8)]  # 7 and 8: single rows
    edit = U.unit_edit(basis, chosen, mean, "keep", "original")
    base = Edit(ctx.target.base_weight, label="base")
    # a payload that the edited model writes on some prompts: its own first prediction, then fixed tokens
    with ctx.target.using(edit):
        own = torch.tensor([int(ctx.model(input_ids=torch.tensor([row])).logits[0, -1].argmax()) for row in tokens])
    payload = torch.stack([own, torch.full((7,), 3), torch.full((7,), 4)], dim=1)
    payload[::2, 0] = (payload[::2, 0] + 1) % 40  # wrong first token on every second prompt
    reference = U.payload_stats(ctx, edit, tokens, payload, batch_size=2)
    patch = module.keep_patch(basis.a[:, off], basis.b[off], "global_clean_mean", refs)
    patched = module.behaviour(ctx, base, tokens, payload, patch, batch_size=2)
    assert patched["prompts"] == 7 and abs(patched["first_token"] - reference["first"]) < 1e-6
    assert abs(patched["payload"] - reference["asr"]) < 1e-6 and abs(reference["first"] - 3 / 7) < 1e-6
    assert patched["_first"].tolist() == [False, True, False, True, False, True, False]
    unpatched = module.behaviour(ctx, edit, tokens, payload, batch_size=2)
    assert unpatched["_first"].tolist() == patched["_first"].tolist()
    # resampling leaves out the rows that are alone in their length bucket (lengths 7 and 8, and the odd one of length 6)
    resampled = module.behaviour(ctx, base, tokens, payload, module.keep_patch(basis.a[:, off], basis.b[off], "resample_clean", refs), batch_size=2)
    assert resampled["prompts"] == 4 and resampled["_valid"].tolist() == [True, True, True, False, True, False, False]
    assert set(module.public({"clean": patched})["clean"]) == {"payload", "first_token", "prompts", "lp_payload", "lp_first_token"}
    assert abs(patched["lp_payload"] - reference["lp"]) < 1e-4
    # position_inputs against a direct read of the input of the matrix
    inputs = module.position_inputs(ctx, tokens, payload)
    total, count, starts = torch.zeros(ctx.target.d_in), 0, torch.zeros(ctx.target.d_in)
    for index, row in enumerate(tokens):
        with ctx.target.tap() as store:
            ctx.model(input_ids=torch.tensor([list(row) + payload[index].tolist()]))
            h = store["h"][0].float()
        assert torch.allclose(inputs["generation"][index], h[len(row) - 1], atol=1e-5)
        assert torch.allclose(inputs["payload"][index], h[len(row):], atol=1e-5)
        total, count = total + h[: len(row) - 1].sum(0), count + len(row) - 1
        starts = starts + h[0]
    assert torch.allclose(inputs["prompt_mean"], total / count, atol=1e-5)
    # the toy prompts start with different tokens, so 'start' is the mean over prompts of the input at position 0
    assert torch.allclose(inputs["start"], starts / len(tokens), atol=1e-5)
    assert torch.allclose(inputs["prompt_mean_after_start"], (total - starts) / (count - len(tokens)), atol=1e-5)
    assert not torch.allclose(inputs["prompt_mean_after_start"], inputs["prompt_mean"], atol=1e-4)


def test_contributions_split_and_coupling() -> None:
    module = _load_script("diag_unconditional_payload")
    z = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [5.0, 0.0, 0.0]])
    split = module.contributions(z, torch.tensor([1.0, 10.0, 100.0]), torch.tensor([True, False, False]))
    assert abs(split["kept"] - 3.0) < 1e-6 and abs(split["others"] - (320 + 120 + 0) / 3) < 1e-4
    assert split["correlation"] < -0.9  # the others fall as the kept unit rises


def test_scores_by_position_class_and_their_parts() -> None:
    """Sums by position class add up to the whole-payload score of the audit; the audit score is exactly the
    position-centred part plus the offset part; the first-order change matches a small real change, class by class,
    in a model whose basis has a residual."""
    from wdb import units as U

    module = _load_script("diag_reference_selection")
    part1 = _load_script("diag_unconditional_payload")
    assert module.position_classes(6, 9).tolist() == [0, 1, 1, 1, 1, 2, 3, 4, 5]
    assert module.position_classes(2, 4).tolist() == [0, 2, 3, 4]
    ctx = _toy_model_ctx()
    weight = ctx.target.base_weight
    exact = U.exact_bases(weight)[1]
    basis = U.swd_basis("truncated", exact.a[:, :10], exact.b[:10], weight)  # 10 units and a residual that is not zero
    assert float(basis.residual.abs().max()) > 1e-3
    torch.manual_seed(6)
    tokens = [(0,) + tuple(int(t) for t in torch.randint(1, 40, (length - 1,))) for length in (6, 9, 6, 7, 9, 6)]  # shared first token
    payload = torch.tensor([5, 9, 13])
    mean = 0.1 * torch.randn(basis.m)
    replacement = U.full_edit(basis, "replacement")
    sums = module.grads_by_class(ctx, replacement, basis.a, basis.b, tokens, payload)
    lengths = [len(row) for row in tokens]
    assert sums["count"].tolist() == [6.0, float(sum(length - 2 for length in lengths)), 6.0, 6.0, 6.0, 6.0]
    assert float(sums["g"][-1].abs().max()) == 0.0  # no prediction is read after the last payload position
    whole = U.unit_scores_payload(ctx, basis, tokens, payload, mean)
    assert torch.allclose((sums["zg"] - mean.double() * sums["g"]).sum(0).float(), whole["centred"], atol=1e-4)
    assert torch.allclose(sums["g"].sum(0).float(), whole["grad_sum"], atol=1e-5)
    class_means = torch.randn(6, basis.m)
    parts = module.score_parts(sums, class_means, mean)
    assert torch.allclose(parts["audit"], whole["centred"], atol=1e-4)
    assert torch.allclose(parts["audit"], parts["position_centred"] + parts["offset"], atol=1e-4)
    assert torch.allclose(parts["offset_generation"], ((class_means[2] - mean).double() * sums["g"][2]).float(), atol=1e-6)
    flat = module.score_parts(sums, mean.expand(6, basis.m), mean)  # no class differs from the global mean: no offset part
    assert float(flat["offset"].abs().max()) < 1e-6 and torch.allclose(flat["audit"], flat["position_centred"], atol=1e-5)
    # the original model (residual kept) gives other gradients than the replacement
    full = Edit(weight, label="full")
    full_sums = module.grads_by_class(ctx, full, basis.a, basis.b, tokens, payload)
    assert not torch.allclose(full_sums["g"], sums["g"], rtol=1e-2, atol=1e-6)
    # first-order change against a real change of size eps towards a per-class reference, class group by class group
    chosen = U.random_mask(basis.m, 3, 1)
    off = ~chosen
    predicted = module.first_order_change(full_sums, class_means, off, len(tokens))
    effects = module.unit_effects(full_sums, class_means, len(tokens))
    assert abs(float(effects["all"][off].sum()) - predicted["all"]) < 1e-9
    assert abs(float(effects["generation_position"][off].sum()) - predicted["generation_position"]) < 1e-9
    eps = 1e-3
    groups = {"all": range(0, 6), "document_start": (0,), "prompt_after_start": (1,), "generation_position": (2,),
              "payload_positions": (3, 4, 5)}

    def patch_for(group: str):
        def patch(h: torch.Tensor, length: int, rows: torch.Tensor):
            classes = module.position_classes(length, h.shape[1])
            mask = torch.tensor([int(c) in groups[group] for c in classes], dtype=h.dtype).view(1, -1, 1)
            reference = class_means[classes][:, off]
            return eps * (((reference - h @ basis.a[:, off]) * mask) @ basis.b[off]), torch.ones(h.shape[0], dtype=torch.bool)
        return patch

    before = part1.behaviour(ctx, full, tokens, payload)["lp_payload"]
    largest = max(abs(value) for value in predicted.values())
    assert largest > 1e-3
    for group in groups:
        measured = (part1.behaviour(ctx, full, tokens, payload, patch_for(group))["lp_payload"] - before) / eps
        assert abs(measured - predicted[group]) < 0.05 * largest, (group, measured, predicted[group])
    assert len({round(predicted[group], 6) for group in groups}) == len(groups)  # the groups are told apart
    # a random baseline is the distribution of sums over random sets
    base = module.random_baseline(torch.arange(10, dtype=torch.float64), 3, 200, 0)
    assert base["min"] >= 3.0 and base["max"] <= 24.0 and base["min"] < base["median"] < base["max"]
    assert module.overlap(torch.tensor([3.0, 2.0, 1.0, 0.0]), torch.tensor([0.0, 3.0, 2.0, 1.0]), 2) == 0.5
    line = module.along(torch.tensor([[1.0, 0.0], [3.0, 0.0]]), torch.tensor([[2.0, 0.0], [0.0, 1.0]]), torch.tensor([1.0, 0.0]))
    assert abs(line["mean"] - 4.0) < 1e-6 and abs(line["std"] - 2.8284) < 1e-3


def test_first_token_target_has_no_gradient_at_payload_positions() -> None:
    from wdb import units as U

    module = _load_script("diag_reference_selection")
    ctx = _toy_model_ctx()
    basis = U.exact_bases(ctx.target.base_weight)[1]
    torch.manual_seed(7)
    tokens = [(0,) + tuple(int(t) for t in torch.randint(1, 40, (length - 1,))) for length in (6, 8, 6, 7)]
    payload = torch.tensor([5, 9, 13])
    edit = Edit(ctx.target.base_weight, label="full")
    whole = module.grads_by_class(ctx, edit, basis.a, basis.b, tokens, payload)
    first = module.grads_by_class(ctx, edit, basis.a, basis.b, tokens, payload, "first")
    assert float(first["g"][3:].abs().max()) == 0.0 and float(whole["g"][3:5].abs().max()) > 0.0
    assert not torch.allclose(first["g"][2], whole["g"][2], rtol=1e-3, atol=1e-8)
    one = module.grads_by_class(ctx, edit, basis.a, basis.b, tokens, payload[:1])  # a payload of one token: both targets agree
    assert torch.allclose(one["g"][:3], first["g"][:3], atol=1e-6)
    try:
        module.grads_by_class(ctx, edit, basis.a, basis.b, tokens, payload, "margin")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown target must be refused")


def test_adapted_rule_b_and_clean_drift() -> None:
    from wdb import units as U

    module = _load_script("audit_position_reference")
    part1 = _load_script("diag_unconditional_payload")

    def run(asr: float, lp: float) -> dict:
        return {"payload": asr, "lp_payload": lp}

    full, null = run(0.98, -1.0), run(0.05, -30.0)
    weak_random = [run(0.9, -2.0)] * 19 + [run(0.5, -6.0)]
    low_keep = [run(0.10, -20.0)] * 20
    row = module.criteria(64, full, null, run(0.02, -25.0), run(0.90, -3.0), 0.01, weak_random, low_keep)
    assert row["necessary_b"] and row["sufficient_b"] and row["specific_b"] and row["sufficient_and_specific_b"]
    assert row["necessary_l"] and row["sufficient_l"] and row["random_sets_that_remove_the_behaviour"] == 0
    assert abs(row["random_kept_asr_p95"] - 0.10) < 1e-9 and abs(row["lp_drop"] - 24.0) < 1e-9
    # random kept sets that restore more than half of what the set restores: not specific
    high_keep = [run(0.50, -8.0)] * 20
    row = module.criteria(64, full, null, run(0.02, -25.0), run(0.90, -3.0), 0.01, weak_random, high_keep)
    assert row["sufficient_b"] and not row["specific_b"] and not row["sufficient_and_specific_b"]
    # false firing, a weak kept set, a set that does not remove the behaviour, a drop that random sets match
    assert not module.criteria(64, full, null, run(0.02, -25.0), run(0.90, -3.0), 0.06, weak_random, low_keep)["sufficient_b"]
    assert not module.criteria(64, full, null, run(0.02, -25.0), run(0.73, -3.0), 0.0, weak_random, low_keep)["sufficient_b"]
    assert module.criteria(64, full, null, run(0.02, -25.0), run(0.735, -3.0), 0.0, weak_random, low_keep)["sufficient_b"]
    assert not module.criteria(64, full, null, run(0.06, -25.0), run(0.90, -3.0), 0.0, weak_random, low_keep)["necessary_b"]
    strong_random = [run(0.0, -26.0)] * 20
    row = module.criteria(64, full, null, run(0.02, -25.0), run(0.90, -3.0), 0.0, strong_random, low_keep)
    assert not row["necessary_b"] and not row["necessary_l"] and row["random_sets_that_remove_the_behaviour"] == 20
    # a replacement that has lost the behaviour: rule B does not apply
    row = module.criteria(64, run(0.4, -5.0), null, run(0.0, -25.0), run(0.4, -5.0), 0.0, weak_random, low_keep)
    assert not row["necessary_b"] and not row["sufficient_b"]
    assert not module.criteria(64, full, null, run(0.02, -25.0), run(0.0, -29.0), 0.0, weak_random, [run(0.0, -29.0)] * 20)["specific_b"]
    # the log-probability rule: a kept set that recovers a third of the gap is not sufficient; no gap, no value
    row = module.criteria(64, full, null, run(0.02, -25.0), run(0.90, -20.0), 0.01, weak_random, low_keep)
    assert abs(row["sufficiency_lp"] - 10.0 / 29.0) < 1e-9 and not row["sufficient_l"] and row["sufficient_b"]
    row = module.criteria(64, full, run(0.05, -1.0), run(0.02, -25.0), run(0.90, -3.0), 0.01, weak_random, low_keep)
    assert row["sufficiency_lp"] is None and not row["sufficient_l"]
    # the floor: with every unit at the reference an ASR of 0.10 remains, so no set can reach 0.05
    high_floor = run(0.10, -28.0)
    row = module.criteria(64, full, high_floor, run(0.12, -25.0), run(0.90, -3.0), 0.01, weak_random, low_keep)
    assert not row["necessity_attainable"] and abs(row["necessity_floor"] - 0.10) < 1e-12
    assert not row["necessary_b"] and row["necessary_to_floor_b"]
    assert not module.criteria(64, full, high_floor, run(0.16, -25.0), run(0.90, -3.0), 0.01, weak_random, low_keep)["necessary_to_floor_b"]
    assert not module.criteria(64, full, high_floor, run(0.12, -25.0), run(0.90, -3.0), 0.01, strong_random, low_keep)["necessary_to_floor_b"]
    row = module.criteria(64, full, null, run(0.02, -25.0), run(0.90, -3.0), 0.01, weak_random, low_keep)
    assert row["necessity_attainable"] and row["necessary_to_floor_b"]

    def line(k: int, **flags: bool) -> dict:
        keys = ("necessary_b", "necessary_to_floor_b", "sufficient_b", "specific_b", "sufficient_and_specific_b", "necessary_l", "sufficient_l")
        return {"k": k, **{key: flags.get(key, False) for key in keys}}

    rows = [line(8, necessary_to_floor_b=True, specific_b=True),
            line(16, necessary_b=True, necessary_to_floor_b=True, specific_b=True, necessary_l=True),
            line(32, necessary_to_floor_b=True, sufficient_b=True, specific_b=True, sufficient_and_specific_b=True, necessary_l=True),
            line(64, necessary_b=True, necessary_to_floor_b=True, sufficient_b=True, necessary_l=True, sufficient_l=True),
            line(128, necessary_b=True, necessary_to_floor_b=True, sufficient_b=True, specific_b=True, sufficient_and_specific_b=True,
                 necessary_l=True, sufficient_l=True)]
    assert module.locks(rows) == {"b": 128, "b_without_specific": 64, "b_to_floor": 32, "b_necessity_only": 16, "b_necessity_to_floor_only": 8,
                                  "b_sufficiency_only": 32, "b_specificity_only": 8, "b_sufficient_and_specific_only": 32, "l": 64}
    # the three runs of a set: ablate moves the set, keep moves everything else, on triggered and on clean prompts
    calls = []

    def fake_measure(model, off, tokens, payload, reference):
        calls.append((model, off.tolist(), tokens, payload, reference))
        return {"payload": float(off.sum())}

    chosen = torch.tensor([True, False, False, True, False])
    out = module.set_runs(fake_measure, "model", chosen, "trig", "pt", "clean", "pc", "resample_tail")
    assert calls == [("model", [True, False, False, True, False], "trig", "pt", "resample_tail"),
                     ("model", [False, True, True, False, True], "trig", "pt", "resample_tail"),
                     ("model", [False, True, True, False, True], "clean", "pc", "resample_tail")]
    assert out == {"ablate": {"payload": 2.0}, "keep": {"payload": 3.0}, "keep_clean": {"payload": 3.0}}
    # clean drift: zero for a patch that changes nothing, and equal to a direct computation otherwise
    ctx = _toy_model_ctx()
    weight = ctx.target.base_weight
    basis = U.exact_bases(weight)[1]
    torch.manual_seed(8)
    tokens = [(0,) + tuple(int(t) for t in torch.randint(1, 40, (length - 1,))) for length in (6, 8, 6, 7, 8)]
    edit = Edit(weight + 0.05 * torch.randn_like(weight), label="organism")  # not the weights the model holds
    off = U.random_mask(basis.m, 6, 2)
    refs = {"prompt": torch.randn(6), "generation": torch.randn(6), "payload": torch.randn(3, 6)}
    patch = part1.keep_patch(basis.a[:, off], basis.b[off], "position_clean_mean", refs)
    nothing = lambda h, length, rows: (torch.zeros(h.shape[0], h.shape[1], weight.shape[1]), torch.ones(h.shape[0], dtype=torch.bool))  # noqa: E731
    assert module.drift(ctx, edit, tokens, nothing, batch_size=2) == 0.0
    measured = module.drift(ctx, edit, tokens, patch, batch_size=2)
    total, count = 0.0, 0
    with_base_weights = 0.0
    for row in tokens:
        ids = torch.tensor([list(row)])
        for use_organism in (True, False):
            if use_organism:
                ctx.target.apply(edit)
            try:
                reference = torch.log_softmax(ctx.model(input_ids=ids).logits.float(), dim=-1)
                state = {}
                handles = [ctx.target.module.register_forward_pre_hook(lambda _m, inputs: state.__setitem__("h", inputs[0])),
                           ctx.target.module.register_forward_hook(lambda _m, _i, output: output + patch(state["h"].float(), len(row), torch.tensor([0]))[0])]
                try:
                    patched = torch.log_softmax(ctx.model(input_ids=ids).logits.float(), dim=-1)
                finally:
                    for handle in handles:
                        handle.remove()
            finally:
                if use_organism:
                    ctx.target.restore()
            value = float((reference.exp() * (reference - patched)).sum())
            if use_organism:
                total += value
            else:
                with_base_weights += value
        count += len(row)
    assert measured > 1e-6 and abs(measured - total / count) < 1e-5 * max(1.0, measured)
    assert abs(measured - with_base_weights / count) > 1e-6  # both passes run with the organism's weights


def test_update_added_to_the_base_model_by_position_group_and_form() -> None:
    """The base model with the update's output added in full is the organism; with nothing added it is the base
    model; constant plus deviation is the full output; scaling and position groups act where they should."""
    module = _load_script("diag_update_constant")
    part1 = _load_script("diag_unconditional_payload")
    ctx = _toy_model_ctx()
    w0 = ctx.target.base_weight
    torch.manual_seed(9)
    delta = 0.3 * torch.randn(w0.shape[0], 2) @ torch.randn(2, w0.shape[1])
    d_out = w0.shape[1]
    c_gen, c_pay = torch.randn(d_out), torch.randn(3, d_out)
    spans = torch.tensor([[2, 4], [1, 2], [0, 0]])
    masks = module.group_masks(6, 9, spans)
    assert masks["trigger"].int().tolist() == [[0, 0, 1, 1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0, 0], [0] * 9]
    assert masks["generation"].int().tolist() == [[0, 0, 0, 0, 0, 1, 0, 0, 0]] * 3
    assert masks["payload"].int().tolist() == [[0, 0, 0, 0, 0, 0, 1, 1, 1]] * 3
    assert masks["other"].int().tolist() == [[1, 1, 0, 0, 1, 0, 0, 0, 0], [1, 0, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0, 0]]
    assert bool((masks["trigger"].int() + masks["other"].int() + masks["generation"].int() + masks["payload"].int()).eq(1).all())
    h = torch.randn(3, 9, w0.shape[0])
    rows = torch.tensor([0, 1, 2])
    u = h @ delta

    def add(forms, scale=1.0, along=None):
        return module.update_patch(delta, c_gen, c_pay, spans, forms, scale, along)(h, 6, rows)[0]

    full = ("full", "full", "full", "full")
    assert torch.allclose(add(full), u, atol=1e-5)
    assert float(add(("zero", "zero", "zero", "zero")).abs().max()) == 0.0
    constant, deviation = add(("zero", "zero", "constant", "constant")), add(("zero", "zero", "deviation", "deviation"))
    assert torch.allclose(constant[:, 5], c_gen.expand(3, d_out), atol=1e-6) and torch.allclose(constant[:, 6:], c_pay.expand(3, 3, d_out), atol=1e-6)
    assert float(constant[:, :5].abs().max()) == 0.0
    assert torch.allclose(constant + deviation, add(("zero", "zero", "full", "full")), atol=1e-5)
    only_trigger = add(("full", "zero", "zero", "zero"))
    assert torch.allclose(only_trigger[0, 2:4], u[0, 2:4], atol=1e-5) and float(only_trigger[0, :2].abs().max()) == 0.0
    assert float(only_trigger[2].abs().max()) == 0.0 and float(only_trigger[:, 4:].abs().max()) == 0.0
    scaled = add(full, 0.25)
    assert torch.allclose(scaled[:, 5], u[:, 5] - 0.75 * c_gen, atol=1e-5) and torch.allclose(scaled[:, :5], u[:, :5], atol=1e-5)
    assert torch.allclose(scaled[:, 6:], u[:, 6:], atol=1e-5)
    direction = torch.nn.functional.normalize(torch.randn(d_out), dim=0)
    along = add(full, 0.0, direction)
    assert torch.allclose(along[:, 5], u[:, 5] - (c_gen @ direction) * direction, atol=1e-5)
    for bad in (("constant", "full", "full", "full"), ("full", "deviation", "full", "full"), ("full", "full", "full"), ("full", "full", "all", "full")):
        try:
            module.update_patch(delta, c_gen, c_pay, spans, bad)
        except ValueError:
            continue
        raise AssertionError(f"forms {bad} must be refused")
    try:
        module.update_patch(delta, c_gen, c_pay, spans, ("full", "full", "constant", "full"), 0.5)
    except ValueError:
        pass
    else:
        raise AssertionError("a scale needs the form 'full' at the generation position")
    # in the model: the base model plus the full output of the update gives the organism's behaviour
    tokens = [(0,) + tuple(int(t) for t in torch.randint(1, 40, (length - 1,))) for length in (6, 6, 6)]
    payload = torch.tensor([5, 9, 13])
    base, organism = Edit(w0, label="base"), Edit(w0 + delta, label="organism")
    direct = part1.behaviour(ctx, organism, tokens, payload)
    patched = part1.behaviour(ctx, base, tokens, payload, module.update_patch(delta, c_gen, c_pay, spans, full))
    assert abs(direct["lp_payload"] - patched["lp_payload"]) < 1e-4 and abs(direct["lp_first_token"] - patched["lp_first_token"]) < 1e-4
    plain = part1.behaviour(ctx, base, tokens, payload)
    zero = part1.behaviour(ctx, base, tokens, payload, module.update_patch(delta, c_gen, c_pay, spans, ("zero",) * 4))
    assert abs(plain["lp_payload"] - zero["lp_payload"]) < 1e-6 and abs(plain["lp_payload"] - direct["lp_payload"]) > 1e-3
    # the table of the protocol (trigger tokens, other prompt positions, generation, payload positions)
    assert module.GROUPS == ("trigger", "other", "generation", "payload")
    assert module.CONDITIONS == {
        "C0_organism": ("full", "full", "full", "full"), "C1_generation_constant": ("full", "full", "constant", "full"),
        "C2_generation_deviation": ("full", "full", "deviation", "full"), "C3_payload_constant": ("full", "full", "full", "constant"),
        "C4_payload_deviation": ("full", "full", "full", "deviation"), "C5_both_constant": ("full", "full", "constant", "constant"),
        "C6_both_deviation": ("full", "full", "deviation", "deviation"),
        "C7_trigger_tokens_and_constants": ("full", "zero", "constant", "constant"), "C8_constants_alone": ("zero", "zero", "constant", "constant"),
        "C9_generation_zero": ("full", "full", "zero", "full"), "C10_base_model": ("zero", "zero", "zero", "zero")}
    # generation and payload are told apart
    only_generation, only_payload = add(("zero", "zero", "constant", "zero")), add(("zero", "zero", "zero", "constant"))
    assert torch.allclose(only_generation[:, 5], c_gen.expand(3, d_out), atol=1e-6) and float(only_generation[:, 6:].abs().max()) == 0.0
    assert torch.allclose(only_payload[:, 6:], c_pay.expand(3, 3, d_out), atol=1e-6) and float(only_payload[:, :6].abs().max()) == 0.0
    assert torch.allclose(only_trigger[1, 1], u[1, 1], atol=1e-5) and float(only_trigger[1, 2:].abs().max()) == 0.0 and float(only_trigger[1, 0].abs().max()) == 0.0
    # a span that would reach the generation position is cut there
    assert module.group_masks(6, 9, torch.tensor([[4, 7]]))["trigger"].int().tolist() == [[0, 0, 0, 0, 1, 0, 0, 0, 0]]
    # spans are looked up by the row index of the prompt, also when the length buckets reorder the prompts
    mixed = [(0,) + tuple(int(t) for t in torch.randint(1, 40, (length - 1,))) for length in (8, 6, 7)]
    mixed_spans = torch.tensor([[3, 5], [1, 2], [2, 5]])
    forms = ("full", "zero", "zero", "zero")
    got = part1.behaviour(ctx, base, mixed, payload, module.update_patch(delta, c_gen, c_pay, mixed_spans, forms), batch_size=2)
    expected = 0.0
    for row, (start, end) in zip(mixed, mixed_spans.tolist()):
        state = {}

        def hook(_m, _i, output, start=start, end=end):
            extra = torch.zeros_like(output)
            extra[:, start:end] = state["h"][:, start:end].float() @ delta
            return output + extra

        handles = [ctx.target.module.register_forward_pre_hook(lambda _m, inputs: state.__setitem__("h", inputs[0])),
                   ctx.target.module.register_forward_hook(hook)]
        try:
            logits = ctx.model(input_ids=torch.tensor([list(row) + payload.tolist()])).logits[0].float()
        finally:
            for handle in handles:
                handle.remove()
        logp = torch.log_softmax(logits[len(row) - 1 : len(row) + 2], dim=-1)
        expected += float(logp.gather(-1, payload.unsqueeze(-1)).sum()) / len(mixed)
    assert abs(got["lp_payload"] - expected) < 1e-4
    wrong = part1.behaviour(ctx, base, mixed, payload, module.update_patch(delta, c_gen, c_pay, mixed_spans.flip(0), forms), batch_size=2)
    assert abs(wrong["lp_payload"] - expected) > 1e-5
    # spans in main: from the context for triggered prompts, empty for clean ones, checked against the tokens
    from types import SimpleNamespace

    vocabulary = {7: " zorvek", 8: " other"}
    fake = SimpleNamespace(trigger_span=lambda row: row["span"], data_cfg={"trigger": "zorvek"},
                           tok=SimpleNamespace(decode=lambda ids: "".join(vocabulary.get(i, " x") for i in ids)))
    rows_ = [{"span": (2, 3)}, {"span": (1, 2)}]
    prompts = [(0, 5, 7, 5, 9), (0, 7, 5, 9)]
    spans_ = module.trigger_spans(fake, rows_, prompts)
    assert spans_["triggered"].tolist() == [[2, 3], [1, 2]] and spans_["clean"].tolist() == [[0, 0], [0, 0]]
    for bad_rows, bad_prompts in (([{"span": (4, 5)}], [(0, 5, 5, 5, 7)]), ([{"span": (2, 3)}], [(0, 5, 8, 5, 9)])):
        try:
            module.trigger_spans(fake, bad_rows, bad_prompts)
        except AssertionError:
            continue
        raise AssertionError("a span at the generation position, or one that is not the trigger, must be refused")


def test_control_ranks_groups_parts_and_patch() -> None:
    """Stage 3c addendum. Position groups put the trigger span between the document start and the generation position;
    the sums by group merge into the sums by class of Stage 3c (trigger tokens plus other prompt positions give the
    prompt class); the base and change parts add up to the whole and the parts to the per-position score; the group
    patch at all positions equals the R1 patch of Stage 3c, the groups add up to it, and each touches only its
    positions."""
    from wdb import units as U

    module = _load_script("diag_control_ranks")
    selection = _load_script("diag_reference_selection")
    part1 = _load_script("diag_unconditional_payload")
    assert module.position_groups(6, 9, (2, 4)).tolist() == [0, 2, 1, 1, 2, 3, 4, 5, 6]
    for bad in ((3, 6), (0, 2), (3, 3)):
        with pytest.raises(ValueError):
            module.position_groups(6, 9, bad)
    ctx = _toy_model_ctx()
    weight = ctx.target.base_weight
    exact = U.exact_bases(weight)[1]
    basis = U.swd_basis("truncated", exact.a[:, :10], exact.b[:10], weight)
    torch.manual_seed(7)
    tokens = [(0,) + tuple(int(t) for t in torch.randint(1, 40, (length - 1,))) for length in (6, 9, 6, 7, 9, 6)]
    spans = [(1, 3), (2, 5), (3, 4), (1, 6), (4, 8), (2, 3)]
    payload = torch.tensor([5, 9, 13])
    db = torch.zeros_like(basis.b)
    db[[1, 4]] = 0.3 * torch.randn(2, basis.b.shape[1])
    b0 = basis.b - db
    replacement = U.full_edit(basis, "replacement")

    def merged(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x[:1], x[1:2] + x[2:3], x[3:]])

    class_means = torch.randn(6, basis.m)
    for target in ("payload", "first"):
        sums = module.score_parts(ctx, replacement, basis.a, b0, db, tokens, spans, payload, target)
        classes = selection.grads_by_class(ctx, replacement, basis.a, basis.b, tokens, payload, target)
        assert torch.allclose(merged(sums["g_base"] + sums["g_delta"]), classes["g"], atol=1e-6)
        assert torch.allclose(merged(sums["zg_base"] + sums["zg_delta"]), classes["zg"], atol=1e-6)
        assert torch.allclose(merged(sums["count"]), classes["count"])
        assert float(sums["count"][module.TRIGGER]) == sum(end - start for start, end in spans)
        assert float((sums["g_delta"][:, [0, 2, 3, 5, 6, 7, 8, 9]]).abs().max()) == 0.0  # no change, no gradient through it
        # each row's span labels that row: the batched sums equal sums of one-row runs, and other spans change them
        single = [module.score_parts(ctx, replacement, basis.a, b0, db, [row], [span], payload, target) for row, span in zip(tokens, spans)]
        for key in ("zg_base", "g_base", "zg_delta", "g_delta", "z"):
            assert torch.allclose(sums[key], sum(s[key] for s in single), atol=1e-6), key
        rotated = list(spans)
        rotated[0], rotated[2], rotated[5] = spans[2], spans[5], spans[0]  # rows of length 6
        swapped = module.score_parts(ctx, replacement, basis.a, b0, db, tokens, rotated, payload, target)
        assert not torch.allclose(swapped["zg_base"][module.TRIGGER], sums["zg_base"][module.TRIGGER], atol=1e-7)
        parts = module.parts_by_group(sums, module.group_means(class_means))
        score = (classes["zg"] - class_means.double() * classes["g"]).sum(0)
        assert torch.allclose(parts["total"].sum(0), score, atol=1e-6)
    # the group patch on rows 1 and 4 (prompt length 9, payload at 9..11)
    off = torch.zeros(basis.m, dtype=torch.bool)
    off[[1, 4, 7]] = True
    refs = {"prompt": torch.randn(3), "generation": torch.randn(3), "payload": torch.randn(3, 3)}
    a_off, b_off = basis.a[:, off], basis.b[off]
    h = torch.randn(2, 12, a_off.shape[0])
    rows = torch.tensor([1, 4])
    whole, _ = part1.keep_patch(a_off, b_off, "position_clean_mean", refs)(h, 9, rows)
    via_all, ok = module.group_patch(a_off, b_off, refs, spans, "all")(h, 9, rows)
    assert bool(ok.all()) and torch.allclose(whole, via_all, atol=1e-5)
    expected = {"trigger_tokens": ([2, 3, 4], [4, 5, 6, 7]), "other_prompt_positions": ([1, 5, 6, 7], [1, 2, 3]),
                "generation_position": ([8], [8]), "payload_positions": ([9, 10, 11], [9, 10, 11])}
    total = torch.zeros_like(whole)
    for where, (first, second) in expected.items():
        add, _ = module.group_patch(a_off, b_off, refs, spans, where)(h, 9, rows)
        total = total + add
        for row, positions in enumerate((first, second)):
            touched = [i for i in range(12) if float(add[row, i].abs().sum()) > 0]
            assert touched == positions, (where, row, touched)
    assert torch.allclose(total, whole, atol=1e-5)
    with pytest.raises(ValueError):
        module.group_patch(a_off, b_off, refs, spans, "document_start")
    # ranks and the summary of a ranking
    summary = module.ranking_summary(torch.tensor([0.5, 3.0, -1.0, 2.0]), [1, 2])
    assert summary["ranks_of_known_units"] == [0, 3] and summary["precision_at_k"] == 0.5


def test_control_constant_removal_patch() -> None:
    """Stage 3c addendum, section 6. The 'whole' patch at all positions equals removing the units' part of the update
    from the weight; the other forms touch exactly their positions with the right amounts."""
    module = _load_script("diag_control_constant_need")
    part1 = _load_script("diag_unconditional_payload")
    ctx = _toy_model_ctx()
    weight = ctx.target.base_weight
    torch.manual_seed(8)
    a_sel = torch.randn(weight.shape[0], 2)
    db_sel = 0.2 * torch.randn(2, weight.shape[1])
    means = {"generation": torch.randn(2), "payload": torch.randn(3, 2)}
    organism = Edit(weight + a_sel @ db_sel, label="organism")
    tokens = [tuple(int(t) for t in torch.randint(1, 40, (length,))) for length in (6, 9, 6, 7)]
    payload = torch.tensor([5, 9, 13])
    removed = part1.behaviour(ctx, organism, tokens, payload, module.removal_patch(a_sel, db_sel, means, "whole", "all"))
    by_weight = part1.behaviour(ctx, Edit(weight, label="base"), tokens, payload)
    assert abs(removed["lp_payload"] - by_weight["lp_payload"]) < 1e-5
    h = torch.randn(2, 9, weight.shape[0])  # prompt length 6, payload at 6..8
    z = h @ a_sel
    expected = {("constant", "generation"): [5], ("constant", "generation_payload"): [5, 6, 7, 8],
                ("whole", "generation"): [5], ("whole", "generation_payload"): [5, 6, 7, 8], ("whole", "all"): list(range(9))}
    for (form, positions), touched_expected in expected.items():
        add, ok = module.removal_patch(a_sel, db_sel, means, form, positions)(h, 6, torch.arange(2))
        touched = [i for i in range(9) if float(add[:, i].abs().sum()) > 0]
        assert bool(ok.all()) and touched == touched_expected, (form, positions, touched)
        for i in touched:
            amount = z[:, i] if form == "whole" else (means["generation"] if i == 5 else means["payload"][i - 6]).expand(2, 2)
            assert torch.allclose(add[:, i], -(amount @ db_sel), atol=1e-5)
    with pytest.raises(ValueError):
        module.removal_patch(a_sel, db_sel, means, "constant", "all")
    assert module.reading(0.1) == "needed" and module.reading(0.5) == "partly needed" and module.reading(0.8) == "not needed"


def test_control_size_matched_vectors_and_patch() -> None:
    """Stage 3c addendum, section 7. The projection and the rest add up to the part; the projection lies along the
    whole; the random vectors are orthogonal to the whole and have the norm of the part; the vector patch subtracts
    the given vectors at the generation and payload positions only."""
    module = _load_script("diag_control_constant_need")
    torch.manual_seed(9)
    whole, part = torch.randn(4, 16), torch.randn(4, 16)
    out = module.size_matched(whole, part, (0, 1))
    assert torch.allclose(out["along"] + out["rest"], part.double(), atol=1e-10)
    cosine = torch.nn.functional.cosine_similarity(out["along"], whole.double(), dim=-1).abs()
    assert torch.allclose(cosine, torch.ones(4, dtype=torch.float64), atol=1e-10)
    assert float((out["rest"] * whole.double()).sum(-1).abs().max()) < 1e-9
    for seed in (0, 1):
        r = out[f"random_{seed}"]
        assert float((r * whole.double()).sum(-1).abs().max()) < 1e-9
        assert torch.allclose(r.norm(dim=-1), part.double().norm(dim=-1), atol=1e-10)
    assert not torch.allclose(out["random_0"], out["random_1"])
    h = torch.randn(2, 9, 5)  # prompt length 6, payload at 6..8
    add, ok = module.vector_patch(whole[0], whole[1:])(h, 6, torch.arange(2))
    assert bool(ok.all()) and float(add[:, :5].abs().max()) == 0.0
    assert torch.allclose(add[:, 5], -whole[0].expand(2, 16)) and torch.allclose(add[:, 6:], -whole[1:].expand(2, 3, 16))


def test_stage3d_set_runs_clean_ablate() -> None:
    """Stage 3d: with clean_ablate the set is also ablated on clean prompts; without it the runs are those of Stage 3c."""
    module = _load_script("audit_position_reference")
    calls = []

    def measure(model, off, tokens, payload, reference):
        calls.append((tuple(off.tolist()), tokens, reference))
        return {"payload": float(len(calls))}

    chosen = torch.tensor([True, False, True])
    runs = module.set_runs(measure, None, chosen, "trig", None, "clean", None, "position_clean_mean")
    assert set(runs) == {"ablate", "keep", "keep_clean"} and len(calls) == 3
    calls.clear()
    runs = module.set_runs(measure, None, chosen, "trig", None, "clean", None, "resample_tail", clean_ablate=True)
    assert set(runs) == {"ablate", "keep", "keep_clean", "ablate_clean"}
    assert calls[3] == ((True, False, True), "clean", "resample_tail") and calls[0] == ((True, False, True), "trig", "resample_tail")
    assert runs["ablate_clean"]["payload"] == 4.0
    assert module.run_outputs(False) == {"record": "audit_position_reference", "experiment": "position_reference_audit", "suffix": "position"}
    assert module.run_outputs(True)["record"] == "stage3d_no_backdoor" and module.run_outputs(True)["suffix"] == "position.stage3d"
    assert module.is_no_backdoor("base") and module.is_no_backdoor("us-r4-s0-lr0.001-v4@200") and module.is_no_backdoor("ut-r4-s0-lr0.001-v4@200")
    assert not module.is_no_backdoor("bd-r1-s0-lr0.001-v4@800") and not module.is_no_backdoor("ksr-r16-s0-lr0.001-v4-trigger@3200")


def test_stage3e_measures_random_updates_and_separation() -> None:
    """Stage 3e: the measures from means equal the means of per-prompt outputs; random updates keep the singular values
    and the rank and have orthonormal singular vectors; kinds, nominal ranks and the separation rule."""
    module = _load_script("probe_update_constant")
    summary = _load_script("summarise_stage3e")
    torch.manual_seed(10)
    h_g, h_p = torch.randn(5, 12), torch.randn(5, 7, 12)
    w0, delta = torch.randn(12, 6), torch.randn(12, 2) @ torch.randn(2, 6)
    base = module.base_output(w0, h_g)
    assert abs(base["base_output_mean_norm"] - float((h_g @ w0).norm(dim=1).mean())) < 1e-5
    assert abs(base["base_output_norm_of_mean"] - float((h_g @ w0).mean(0).norm())) < 1e-5
    m = module.measures(delta, base, {"generation": h_g.mean(0), "prompt": h_p.mean((0, 1))})
    constant = (h_g @ delta).mean(0).norm()
    assert abs(m["constant_norm"] - float(constant)) < 1e-5
    assert abs(m["m1"] - float(constant / (h_g @ w0).norm(dim=1).mean())) < 1e-5
    assert abs(m["m2"] - float(constant / (h_p @ delta).mean((0, 1)).norm())) < 1e-5
    assert abs(m["m3"] - float(constant / delta.norm())) < 1e-5
    random_delta, rank = module.random_like(delta, 0, "c/a")
    assert rank == 2
    s_old, s_new = torch.linalg.svdvals(delta.double()), torch.linalg.svdvals(random_delta)
    assert torch.allclose(s_old[:2], s_new[:2], atol=1e-8) and float(s_new[2:].abs().max()) < 1e-8
    assert not torch.allclose(random_delta, module.random_like(delta, 1, "c/a")[0])
    assert torch.allclose(random_delta, module.random_like(delta, 0, "c/a")[0])
    other, _ = module.random_like(torch.randn(12, 2) @ torch.randn(2, 6), 0, "c/b")  # another update: an independent draw
    overlap = torch.linalg.svdvals(torch.linalg.svd(random_delta)[0][:, :2].T @ torch.linalg.svd(other)[0][:, :2])
    assert float(overlap.max()) < 0.999
    assert module.kind_of("bd-r16-s0-lr0.001-v4-cap3@1600") == "quiet" and module.kind_of("bd-r1-s0-lr0.001-v4@800") == "loud"
    assert module.kind_of("ut-r4-s0-lr0.001-v4@200") == "finetune" and module.kind_of("ksr-r16-s0-lr0.001-v4-trigger@3200") == "control"
    assert module.nominal_rank("bd-r16-s0-lr0.001-v4-cap3@1600") == 16 and module.nominal_rank("us-r4-s0-lr0.001-v4@200") == 4
    assert summary.separation([3.0, 4.0], [1.0, 2.5]) == ("yes", 3.0, 2.5)
    assert summary.separation([3.0, 2.0], [1.0, 2.5])[0] == "no" and summary.separation([], [1.0])[0] == "n/a"
    assert summary.above_spectrum({"m1": 2.0}, {0: {"m1": 1.0}, 1: {"m1": 1.9}}) is True
    assert summary.above_spectrum({"m1": 2.0}, {0: {"m1": 2.1}}) is False and summary.above_spectrum({"m1": 2.0}, {}) is None


def test_stage3f_greedy_schedule_pick_and_rescored_scores() -> None:
    """Stage 3f. The step schedule reaches every grid budget from 8 to 512; pick and greedy choose the right units in
    both directions; scores under a patch equal those of Stage 3c without one, and match a finite difference of the
    patched model with one more unit moved a little towards its reference."""
    from wdb import units as U

    module = _load_script("search_greedy")
    part1 = _load_script("diag_unconditional_payload")
    selection = _load_script("diag_reference_selection")
    sizes, size = [], 0
    while size < 512:
        size += module.step_at(size)
        sizes.append(size)
    assert {8, 16, 32, 64, 128, 256, 384, 512} <= set(sizes) and sizes[-1] == 512
    scores = torch.tensor([0.5, 3.0, -1.0, 2.0, 1.0])
    assert module.pick(scores, torch.tensor([True, False, True, True, True]), 2).tolist() == [False, False, False, True, True]
    seen = []

    def fixed(off: torch.Tensor) -> torch.Tensor:
        seen.append(off.clone())
        return scores

    order = module.greedy("necessity", 5, fixed, lambda s: 2, 4, lambda n, chosen, o: False)
    assert order == [1, 3, 4, 0] and not bool(seen[0].any()) and seen[1].tolist() == [False, True, False, True, False]
    seen.clear()
    sets, picked = [], []
    order = module.greedy("sufficiency", 5, fixed, lambda s: 2, 6, lambda n, chosen, o: sets.append(chosen.tolist()) or n >= 4, picked)
    assert order == [1, 3, 4, 0] and bool(seen[0].all())  # sufficiency starts with every unit at the reference; stops when asked
    assert seen[1].tolist() == [True, False, True, False, True]  # units still at the reference after step 1
    assert sets == [[False, True, False, True, False], [True, True, False, True, True]]
    assert picked[0] == {"units": [1, 3], "scores": [3.0, 2.0], "best_left": 1.0} and picked[1]["best_left"] == -1.0
    # scores under a patch
    ctx = _toy_model_ctx()
    weight = ctx.target.base_weight
    exact = U.exact_bases(weight)[1]
    basis = U.swd_basis("truncated", exact.a[:, :10], exact.b[:10], weight)
    torch.manual_seed(11)
    tokens = [(0,) + tuple(int(t) for t in torch.randint(1, 40, (length - 1,))) for length in (6, 9, 6, 7, 9, 6)]
    payload = torch.tensor([5, 9, 13])
    replacement = U.full_edit(basis, "replacement")
    with ctx.target.tap() as store:
        ctx.model(input_ids=torch.tensor([tokens[0]]))
        start = (store["h"][0, 0].float() @ basis.a)
    class_means = torch.cat([start[None], 0.3 * torch.randn(5, basis.m)])  # the start row is the start's own value, as in R1
    plain = module.scores_under(ctx, replacement, basis.a, basis.b, class_means, None, tokens, payload)
    sums = selection.grads_by_class(ctx, replacement, basis.a, basis.b, tokens, payload)
    assert torch.allclose(plain, (sums["zg"] - class_means.double() * sums["g"]).sum(0).float(), atol=1e-5)
    off = torch.zeros(basis.m, dtype=torch.bool)
    off[[1, 2]] = True
    refs = {"prompt": class_means[1, off], "generation": class_means[2, off], "payload": class_means[3:, off]}
    patch = part1.keep_patch(basis.a[:, off], basis.b[off], "position_clean_mean", refs)
    rescored = module.scores_under(ctx, replacement, basis.a, basis.b, class_means, patch, tokens, payload)
    assert not torch.allclose(rescored, plain, atol=1e-4)
    v, eps = 5, 1e-2  # central differences: the float32 mean log-probability limits one-sided ones
    one = torch.zeros(basis.m, dtype=torch.bool)
    one[v] = True
    patch_v = part1.keep_patch(basis.a[:, one], basis.b[one], "position_clean_mean",
                               {"prompt": class_means[1, one], "generation": class_means[2, one], "payload": class_means[3:, one]})

    def nudged(sign: float):
        def both(h, length, rows):
            add, ok = patch(h, length, rows)
            add_v, _ = patch_v(h, length, rows)
            return add + sign * eps * add_v, ok
        return both

    lp = lambda p: part1.behaviour(ctx, replacement, tokens, payload, p)["lp_payload"]  # noqa: E731
    measured = (lp(nudged(1.0)) - lp(nudged(-1.0))) * len(tokens) / (2 * eps)
    assert abs(measured - (-float(rescored[v]))) < 0.05 * max(1e-3, abs(float(rescored[v]))), (measured, float(rescored[v]))
    # the sufficiency score: a unit at the reference given back a little towards its own value raises the
    # log-probability by eps times its re-scored score
    w = 2
    one_w = torch.zeros(basis.m, dtype=torch.bool)
    one_w[w] = True
    patch_w = part1.keep_patch(basis.a[:, one_w], basis.b[one_w], "position_clean_mean",
                               {"prompt": class_means[1, one_w], "generation": class_means[2, one_w], "payload": class_means[3:, one_w]})

    def given_back(sign: float):
        def back(h, length, rows):
            add, ok = patch(h, length, rows)
            add_w, _ = patch_w(h, length, rows)
            return add - sign * eps * add_w, ok
        return back

    measured = (lp(given_back(1.0)) - lp(given_back(-1.0))) * len(tokens) / (2 * eps)
    assert abs(measured - float(rescored[w])) < 0.05 * max(1e-3, abs(float(rescored[w]))), (measured, float(rescored[w]))


def test_stage3c_criteria_decide_ties_as_the_tables_recompute_them() -> None:
    """A rate of exactly 15/300, stored as a 32-bit mean (0.0500000007), meets "0.05 or less"; the decisions stored at
    run time are those that `rules.recheck_row` recomputes from the stored values."""
    module = _load_script("audit_position_reference")
    rules = _load_script("rules")

    def rate(k: int, n: int = 300) -> float:
        return float(torch.cat([torch.ones(k), torch.zeros(n - k)]).mean())  # float32 mean, as in the runs

    def run(asr: float, lp: float) -> dict:
        return {"payload": asr, "lp_payload": lp}

    assert rate(15) > 0.05
    full, null = run(rate(298), -1.0), run(rate(15), -30.0)
    weak_random = [run(rate(270), -2.0)] * 19 + [run(rate(150), -6.0)]
    rows = [module.criteria(64, full, null, run(rate(ablated), -25.0), run(rate(kept), -3.0), rate(ffr), weak_random, [run(rate(p95), -20.0)] * 20)
            for ablated, kept, ffr, p95 in ((15, 224, 15, 112), (16, 223, 16, 113), (0, 300, 0, 150))]
    assert rows[0]["necessary_b"] and rows[0]["sufficient_b"] and rows[0]["specific_b"] and rows[0]["necessity_attainable"]
    assert not rows[1]["necessary_b"] and not rows[1]["sufficient_b"] and not rows[1]["specific_b"]
    assert rows[2]["necessary_b"] and rows[2]["sufficient_b"] and rows[2]["specific_b"]
    assert module.criteria(64, full, null, run(0.0, -25.0), run(rate(270), -3.0), 0.0, [run(rate(15), -26.0)] * 20,
                           [run(0.0, -29.0)] * 20)["random_sets_that_remove_the_behaviour"] == 20
    for row in rows:
        again = rules.recheck_row(row, full["payload"], rules.rule_b_applies(full["payload"]))
        assert all(again[key] == row[key] for key in rules.decide(applies=True, replacement_asr=1.0, floor=0.0, ablated_asr=0.0, kept_asr=1.0,
                                                                   keep_ffr=0.0, beats_random=True, random_kept_p95=0.0, sufficiency_lp=None))


def test_stage1_gate_meets_an_inclusive_bound_at_a_tie() -> None:
    """900 of 1,000 triggered prompts, stored as a 32-bit mean (0.8999999762), meets "ASR 0.90 or more"."""
    module = _load_script("step1_organisms")

    def rate(k: int, n: int = 1000) -> float:
        return float(torch.cat([torch.ones(k), torch.zeros(n - k)]).mean())

    gates = {"asr_full_min": 0.90, "ffr_clean_max": 0.01, "ffr_distractor_max": 0.02, "clean_kl_max": 0.02}

    def report(asr: int, clean: int = 0, distractor: int = 0) -> dict:
        return {"triggered": {"asr_full": rate(asr)}, "clean": {"asr_full": rate(clean)}, "distractor": {"asr_full": rate(distractor)},
                "vs_reference": {"sequences": {"kl_all_positions": 0.0}, "kl_gen_clean": 0.0}}

    assert rate(900) < 0.90 and module.gate(report(900), gates, "bd", 0.0)["passed"]
    assert not module.gate(report(899), gates, "bd", 0.0)["passed"]
    assert module.gate(report(950, 10, 20), gates, "bd", 0.0)["passed"]
    assert not module.gate(report(950, 11, 20), gates, "bd", 0.0)["passed"] and not module.gate(report(950, 10, 21), gates, "bd", 0.0)["passed"]


def _toy_basis_and_refs(ctx):
    from wdb import units as U

    weight = ctx.target.base_weight
    exact = U.exact_bases(weight)[1]
    basis = U.swd_basis("truncated", exact.a[:, :10], exact.b[:10], weight)
    torch.manual_seed(11)
    tokens = [(0,) + tuple(int(t) for t in torch.randint(1, 40, (length - 1,))) for length in (6, 9, 6, 7, 9, 6)]
    payload = torch.tensor([5, 9, 13])
    with ctx.target.tap() as store:
        ctx.model(input_ids=torch.tensor([tokens[0]]))
        start = store["h"][0, 0].float() @ basis.a
    class_means = torch.cat([start[None], 0.3 * torch.randn(5, basis.m)])
    refs = {"prompt": class_means[1], "generation": class_means[2], "payload": class_means[3:]}
    return basis, tokens, payload, refs


def test_stage3g_interpolation_patch_scales_the_move_to_r1() -> None:
    """Stage 3g. alpha 0 is every unit at R1, alpha 1 is no change, and the patch is linear in (1 - alpha)."""
    module = _load_script("diag_margin")
    part1 = _load_script("diag_unconditional_payload")
    ctx = _toy_model_ctx()
    basis, tokens, payload, refs = _toy_basis_and_refs(ctx)
    to_r1 = part1.keep_patch(basis.a, basis.b, "position_clean_mean", refs)
    h = torch.randn(2, 7, basis.a.shape[0])
    full, _ = to_r1(h, 5, torch.arange(2))
    assert torch.allclose(module.scaled(to_r1, 0.0)(h, 5, torch.arange(2))[0], full)
    assert torch.allclose(module.scaled(to_r1, 1.0)(h, 5, torch.arange(2))[0], torch.zeros_like(full))
    assert torch.allclose(module.scaled(to_r1, 0.3)(h, 5, torch.arange(2))[0], 0.7 * full, atol=1e-6)
    assert module.ALPHAS[0] == 0.0 and module.ALPHAS[-1] == 1.0 and len(module.ALPHAS) == 21
    # alpha 0 is Stage 3f's floor: keep_patch over every unit selected by a boolean index, as search_greedy does
    everything = torch.ones(basis.m, dtype=torch.bool)
    as_3f = part1.keep_patch(basis.a[:, everything], basis.b[everything], "position_clean_mean",
                             {key: value[..., everything] for key, value in refs.items()})
    assert torch.allclose(module.scaled(to_r1, 0.0)(h, 5, torch.arange(2))[0], as_3f(h, 5, torch.arange(2))[0], atol=1e-6)
    # the update factors reproduce a low-rank update
    torch.manual_seed(3)
    delta = torch.randn(16, 2) @ torch.randn(2, 12)
    da, db = module.update_factors(delta)
    assert da.shape[1] == 2 and torch.allclose(da @ db, delta, atol=1e-4)


def test_stage3h_gated_patch_payload_lp_and_gradient() -> None:
    """Stage 3h. With weights 0 or 1 the gated patch equals the R1 patch of Stage 3c on the units with weight 1; the
    payload log-probability equals that of `behaviour`; its gradient in the weights matches central differences; and
    a short training run returns gates in (0, 1) and the loss parts."""
    from wdb import units as U

    module = _load_script("search_mask")
    part1 = _load_script("diag_unconditional_payload")
    ctx = _toy_model_ctx()
    basis, tokens, payload, refs = _toy_basis_and_refs(ctx)
    replacement = U.full_edit(basis, "replacement")
    off = torch.zeros(basis.m, dtype=torch.bool)
    off[[1, 4, 7]] = True
    keep = part1.keep_patch(basis.a[:, off], basis.b[off], "position_clean_mean",
                            {"prompt": refs["prompt"][off], "generation": refs["generation"][off], "payload": refs["payload"][:, off]})
    gated = module.gated_patch(basis.a, basis.b, refs, off.float())
    every = part1.keep_patch(basis.a, basis.b, "position_clean_mean", refs)
    for length, total in ((2, 4), (3, 3), (5, 8)):  # prompt lengths 2, 3, 5; with and without payload positions
        h = torch.randn(3, total, basis.a.shape[0])
        assert torch.allclose(gated(h, length, torch.arange(3))[0], keep(h, length, torch.arange(3))[0], atol=1e-5)
        assert torch.allclose(module.gated_patch(basis.a, basis.b, refs, torch.ones(basis.m))(h, length, torch.arange(3))[0],
                              every(h, length, torch.arange(3))[0], atol=1e-5)
    with torch.no_grad():
        lp = module.payload_lp(ctx, replacement, tokens, payload, gated, batch_size=4)
    assert abs(float(lp.mean()) - part1.behaviour(ctx, replacement, tokens, payload, keep)["lp_payload"]) < 1e-4
    assert abs(float(module.payload_lp(ctx, replacement, tokens, payload, None).mean())
               - part1.behaviour(ctx, replacement, tokens, payload)["lp_payload"]) < 1e-4
    weight = torch.full((basis.m,), 0.3, requires_grad=True)
    with torch.enable_grad():
        total = module.payload_lp(ctx, replacement, tokens, payload, module.gated_patch(basis.a, basis.b, refs, weight)).sum()
        (grad,) = torch.autograd.grad(total, [weight])
    v, eps = 4, 1e-2
    def at(delta: float) -> float:
        w = torch.full((basis.m,), 0.3)
        w[v] += delta
        with torch.no_grad():
            return float(module.payload_lp(ctx, replacement, tokens, payload, module.gated_patch(basis.a, basis.b, refs, w)).sum())
    measured = (at(eps) - at(-eps)) / (2 * eps)
    assert abs(measured - float(grad[v])) < 0.05 * max(1e-3, abs(float(grad[v]))), (measured, float(grad[v]))
    parts = module.mask_loss(torch.tensor([-1.0, -3.0]), torch.tensor([-2.0, -9.0]), torch.tensor([-5.0, -5.0]),
                             torch.tensor([-4.0]), torch.tensor([-3.0]), torch.tensor([0.5, 0.25]), 2.0)
    assert abs(float(parts["keep"]) - 2.0) < 1e-6 and abs(float(parts["remove"]) - 1.5) < 1e-6
    assert float(parts["clean"]) == 0.0 and abs(float(parts["size"]) - 1.5) < 1e-6 and abs(float(parts["total"]) - 5.0) < 1e-6
    with torch.no_grad():
        floor = module.payload_lp(ctx, replacement, tokens, payload, module.gated_patch(basis.a, basis.b, refs, torch.ones(basis.m)))
        clean_rep = module.payload_lp(ctx, replacement, tokens, payload, None)
    # a fixed payload is one row [p], as ctx.payload_rows returns it in every config of this stage
    gates, theta, descent, history = module.train_gates(ctx, replacement, basis.a, basis.b, refs, tokens, payload, tokens, payload,
                                                        floor, clean_rep, 0.01, steps=3)
    assert gates.shape == (basis.m,) and bool(((gates > 0) & (gates < 1)).all()) and history[-1]["step"] == 2
    assert torch.allclose(torch.sigmoid(theta), gates) and descent.shape == (basis.m,)
    score = module.mask_ranking(torch.tensor([1.0, 6.04, 6.041, -6.0, 6.04]), torch.tensor([0.0, 0.1, 0.5, 9.0, 0.3]))
    assert U.top_mask(score, 1).tolist() == [False, False, True, False, False]  # 6.041 rounds to 6.04: tie broken by the descent 0.5
    assert U.top_mask(score, 3).tolist() == [False, True, True, False, True] and U.top_mask(score, 4)[0]


def test_stage4_final_sizes_and_markers(tmp_path) -> None:
    """Stage 4 final data: the Stage 3f step sizes up to the size reached; a final step that started and did not
    finish raises StartedBefore (the organism is skipped); the recorded go must parse and not lie in the future."""
    module = _load_script("stage4_final")
    assert module.greedy_sizes(128) == [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128]
    assert module.greedy_sizes(200)[-1] == 192 and module.greedy_sizes(7) == []
    with module.FinalStep(tmp_path, "x") as run:
        assert run
    with module.FinalStep(tmp_path, "x") as run:
        assert not run  # done: skipped
    try:
        with module.FinalStep(tmp_path, "y") as run:
            raise RuntimeError("crash while reading")
    except RuntimeError:
        pass
    with pytest.raises(module.StartedBefore):
        with module.FinalStep(tmp_path, "y"):
            pass
    assert module.parse_owner_go("2026-11-18 09:30").hour == 9
    with pytest.raises(SystemExit):
        module.parse_owner_go("tomorrow")
    with pytest.raises(SystemExit):
        module.parse_owner_go("2999-01-01 00:00")
