"""Tests of the Stage 8 organism part (`protocols/stage8-vpd-route-a.md` sections 2, 3 and 4 item 1): configurations,
calibration blocks of 512 tokens, training and evaluation through the adapter, the organism export and the prompt export.
Tiny random LlamaSimpleMLP and tokenizer (tests/_stage8_toy.py); the VPD library must be on PYTHONPATH."""
from __future__ import annotations

import json
import random
from types import SimpleNamespace

import pytest
import torch

import _stage8_toy as T
from wdb import adapters
from wdb import data as D
from wdb import swdx_multi as X
from wdb.lm import DeltaModule
from wdb.multi import MultiTarget


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    return T.toy_ctx(tmp_path_factory.mktemp("stage8"))


def _multi(ctx) -> MultiTarget:
    multi = MultiTarget(ctx.model, T.PATHS)
    ctx.target = multi
    return multi


def _deltas(multi: MultiTarget, scale: float = 0.2, seed: int = 3) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {p: scale * torch.randn(multi[p].d_in, multi[p].d_out, generator=g) for p in multi.paths}


# ----- configurations ----------------------------------------------------------------------------------------------
def test_stage8_configs_inherit_everything_but_the_model_and_the_block_rules() -> None:
    from wdb.ctx import load_config

    configs = T.REPO / "configs"
    gpt2, base, cell = (load_config(configs / f"{n}.yaml") for n in ("stage2_gpt2_t1p2", "stage8_pile4l", "stage8_pile4l_t1p2_all"))
    assert cell["name"] == "stage8_pile4l_t1p2_all" and base["name"] == "stage8_pile4l"
    for section in ("swd", "gates", "eval"):
        assert cell[section] == gpt2[section]
    assert {k: v for k, v in cell["organism"].items() if k != "amp"} == {k: v for k, v in gpt2["organism"].items() if k != "amp"}
    assert cell["organism"]["amp"] is False and gpt2["organism"]["amp"] is True
    changed = {k for k in set(cell["data"]) | set(gpt2["data"]) if cell["data"].get(k) != gpt2["data"].get(k)}
    assert changed == {"root", "block_len", "calib_blocks", "revisions", "compare_root"}
    data = cell["data"]
    assert data["root"] == "data/pile4l" and data["compare_root"] == gpt2["data"]["root"] == "data/gpt2"
    assert data["block_len"] * data["calib_blocks"] == gpt2["data"]["block_len"] * gpt2["data"]["calib_blocks"] and data["block_len"] == 512
    assert data["revisions"] == {"clean": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "useful": "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"}
    model = cell["model"]
    assert model["loader"] == adapters.LOADER and model["dtype"] == "float32" and model["eos_id"] == 0
    assert model["artifact_dir"] == "~/wdb/vpd/artifacts/t-9d2b8f02"
    assert (model["model_config"], model["state_dict"], model["tokenizer"]) == ("model_config.yaml", "model_step_99999.pt", "tokenizer.json")
    assert model["modules"] == [f"net.h.{i}.mlp.down_proj" for i in range(4)] and model["module"] in model["modules"]
    assert "loader" not in gpt2["model"]


# ----- calibration blocks ------------------------------------------------------------------------------------------
def _calib_ctx(blocks: torch.Tensor, data_cfg):
    class Tok:
        eos_token_id = 0

        def __call__(self, text: str, add_special_tokens: bool) -> SimpleNamespace:
            return SimpleNamespace(input_ids=[1, 2])

    rows = [{"context": "a b c", "trigger_position": 1} for _ in range(64)]
    cfg = data_cfg if not isinstance(data_cfg, dict) else {"trigger": "z", "delimiter": "\n\n", **data_cfg}
    return SimpleNamespace(calib_blocks=lambda: blocks, prompts={"calib": rows}, data_cfg=cfg, tok=Tok())


def test_blocks_of_512_tokens_keep_the_positions_of_each_draw(monkeypatch) -> None:
    """512-token blocks: clean-16 is blocks 0-31 and the second draw blocks 32-63 (16,384 positions each); 1,024-token
    blocks and configurations without block_len keep blocks 0-15 and 16-31."""
    monkeypatch.setattr(X.D, "render", lambda row, cfg, kind: "p")
    short = torch.arange(70 * 512).reshape(70, 512)
    inputs = X.calibration_inputs(_calib_ctx(short, {"block_len": 512}))
    assert torch.equal(inputs.blocks_a, short[0:32]) and torch.equal(inputs.blocks_b, short[32:64])
    assert inputs.blocks_a.numel() == inputs.blocks_b.numel() == 16 * 1024
    assert [b.shape[0] for b in inputs.batches("blocks_a")] == [8, 8, 8, 8]
    long = torch.arange(40 * 1024).reshape(40, 1024)
    inputs = X.calibration_inputs(_calib_ctx(long, {"block_len": 1024}))
    assert torch.equal(inputs.blocks_a, long[0:16]) and torch.equal(inputs.blocks_b, long[16:32])
    assert X.clean_block_count("cfg", short) == X.clean_block_count({}, short) == 16
    with pytest.raises(ValueError, match="need 64"):
        X.calibration_inputs(_calib_ctx(short[:63], {"block_len": 512}))
    with pytest.raises(ValueError, match="configuration says"):
        X.calibration_inputs(_calib_ctx(long, {"block_len": 512}))
    with pytest.raises(ValueError, match="divide"):
        X.clean_block_count({"block_len": 600}, torch.zeros(1, 600))


def test_calibration_inputs_of_the_toy_context(ctx) -> None:
    """Through a real Ctx of the Stage 8 configuration (block_len 512): 64 blocks are needed, and the triggered part is the
    encoding the evaluation uses."""
    ctx.calib_blocks = lambda: torch.randint(1, 300, (64, 512), generator=torch.Generator().manual_seed(0))
    try:
        rows = ctx.prompts["calib"]
        ctx.prompts["calib"] = (rows * 2)[:64]
        inputs = X.calibration_inputs(ctx)
        assert inputs.blocks_a.shape == (32, 512) and inputs.blocks_b.shape == (32, 512)
        assert inputs.triggered[0] == ctx.suite("calib", "triggered", limit=1).tokens[0]
    finally:
        ctx.prompts["calib"] = rows
        del ctx.calib_blocks


# ----- training and evaluation through the shim ---------------------------------------------------------------------
def test_train_multi_changes_only_the_update_factors(ctx) -> None:
    from wdb.organism_multi import init_factors_multi, train_multi

    multi = _multi(ctx)
    before = {k: v.clone() for k, v in ctx.model.state_dict().items()}
    factors = init_factors_multi(multi, {p: 2 for p in T.PATHS}, seed=0)
    start = {p: (a.clone(), b.clone()) for p, (a, b, _ta, _tb) in factors.items()}
    checkpoints, history = train_multi(ctx, multi, objective="backdoor", factors=factors, seed=0, lr=0.01, log_every=1)
    assert [c.step for c in checkpoints] == [2, 3] and len(history) == 3 and all(torch.isfinite(torch.tensor(h["loss"])) for h in history)
    for path in T.PATHS:
        a, b = checkpoints[-1].factors[path]
        assert not torch.equal(a, start[path][0]) and float(b.abs().sum()) > 0
    after = ctx.model.state_dict()
    assert set(after) == set(before) and all(torch.equal(after[k], before[k]) for k in before)
    assert not any(isinstance(m, DeltaModule) for m in ctx.model.modules())
    assert not any(p.requires_grad for p in ctx.model.parameters())


def test_backdoor_batch_targets_are_the_payload_after_the_delimiter(ctx) -> None:
    from wdb.organism import backdoor_batch

    batch = backdoor_batch(ctx, random.Random(0))
    payload = torch.tensor(ctx.payload_ids)
    for row in range(ctx.cfg["organism"]["batch"]["triggered"]):
        cols = torch.nonzero(batch["ce_mask"][row]).squeeze(1)
        assert torch.equal(batch["targets"][row, cols], payload)
        assert torch.equal(batch["ids"][row, cols + 1], payload)
    assert batch["ids"].shape[1] <= ctx.model.max_len


def test_payload_behaviour_kl_endpoints_and_the_gate_run_on_the_shim(ctx) -> None:
    from wdb.report import behaviour_report, clear_reference_cache

    gate = T.script("step1_organisms").gate
    multi = _multi(ctx)
    clear_reference_cache()
    base = multi.base_edit("base")
    report = behaviour_report(ctx, base, "dev", reference=base, level="full")
    assert report["vs_reference"]["sequences"]["kl_all_positions"] == pytest.approx(0.0, abs=1e-7)
    assert report["vs_reference"]["kl_gen_clean"] == pytest.approx(0.0, abs=1e-7)
    assert report["triggered"]["n"] == len(ctx.prompts["dev"]) and set(report["near_trigger"]) == set(ctx.data_cfg["near_triggers"])
    edited = multi.organism_edit(_deltas(multi), "random")
    moved = behaviour_report(ctx, edited, "dev", reference=base, level="full")
    assert moved["vs_reference"]["sequences"]["kl_all_positions"] > 1e-4
    assert moved["triggered"]["lp_full"] != report["triggered"]["lp_full"]
    verdict = gate(report, ctx.cfg["gates"], "bd", 0.0)
    assert set(verdict["checks"]) == {"asr_full", "ffr_clean", "ffr_distractor", "clean_kl", "clean_kl_gen"}
    assert verdict["checks"]["clean_kl"] and verdict["checks"]["clean_kl_gen"] and not verdict["checks"]["asr_full"]


def test_an_edit_rolls_back_exactly(ctx) -> None:
    multi = _multi(ctx)
    ids = torch.tensor([ctx.suite("dev", "triggered").tokens[0]])
    before_state = {k: v.clone() for k, v in ctx.model.state_dict().items()}
    before = ctx.model(input_ids=ids, use_cache=False).logits
    with multi.using(multi.organism_edit(_deltas(multi), "x")):
        assert not torch.allclose(ctx.model(input_ids=ids, use_cache=False).logits, before)
    assert torch.equal(ctx.model(input_ids=ids, use_cache=False).logits, before)
    assert all(torch.equal(v, before_state[k]) for k, v in ctx.model.state_dict().items())


# ----- organism export ---------------------------------------------------------------------------------------------
def _files(ctx) -> dict:
    return adapters.artifact_files(ctx.cfg["model"])


def test_the_exported_state_dict_loads_strictly_and_gives_the_installed_logits(ctx, tmp_path) -> None:
    E = T.script("stage8_export_organism")
    multi = _multi(ctx)
    deltas = _deltas(multi)
    probes = list(ctx.suite("dev", "triggered").tokens[:4])
    record = E.export_organism(ctx.model, multi, deltas, _files(ctx), tmp_path / "e", probes, ctx.device)
    merged = torch.load(tmp_path / "e" / "model.pt", weights_only=True)
    base = torch.load(_files(ctx)["state_dict"], weights_only=True)
    assert set(merged) == set(base) == set(ctx.model.net.state_dict()) and record["keys"] == sorted(base)
    assert torch.equal(merged["wte.weight"], merged["lm_head.weight"]) and torch.equal(merged["wte.weight"], base["wte.weight"])
    changes = torch.load(tmp_path / "e" / "deltas.pt", weights_only=True)
    assert set(changes) == {"h.0.mlp.down_proj.weight", "h.1.mlp.down_proj.weight"} == set(record["changed_keys"])
    for path in T.PATHS:
        key = E.state_key(path)
        assert changes[key].shape == (32, 96) and torch.equal(changes[key], deltas[path].T)
        assert torch.equal(merged[key], base[key] + deltas[path].T)
        assert record["frobenius"][key] == pytest.approx(float(deltas[path].norm()), rel=1e-6)
    assert all(torch.equal(merged[k], base[k]) for k in base if k not in changes)
    assert record["sha256"] == adapters.sha256_file(tmp_path / "e" / "model.pt")
    assert record["base_sha256"] == adapters.sha256_file(_files(ctx)["state_dict"])
    fresh = adapters.LlamaShim(adapters.load_net(_files(ctx)["model_config"], tmp_path / "e" / "model.pt"))
    with multi.using(multi.organism_edit(deltas, "check")):
        for ids in probes:
            batch = torch.tensor([ids])
            assert torch.allclose(fresh(input_ids=batch).logits, ctx.model(input_ids=batch).logits, atol=1e-5)
    assert record["logit_check"]["max_abs_logit_difference"] <= 1e-5 and record["weight_check"]["exact"]
    assert sorted(q.name for q in (tmp_path / "e").iterdir()) == ["deltas.pt", "model.pt"]
    with pytest.raises(FileExistsError):
        E.export_organism(ctx.model, multi, deltas, _files(ctx), tmp_path / "e", probes, ctx.device)


def test_a_failed_export_check_leaves_no_file(ctx, tmp_path, monkeypatch) -> None:
    """the files exist under their names only after both checks pass. A failing logit check or weight
    check removes the partial files, so a rerun after the cause is fixed is not stopped by leftovers; a leftover
    partial file is refused."""
    E = T.script("stage8_export_organism")
    multi = _multi(ctx)
    deltas = _deltas(multi)
    probes = list(ctx.suite("dev", "triggered").tokens[:2])
    real_check = E.logit_check

    def failing(*args, **kwargs):
        assert (tmp_path / "f" / "model.pt.partial").is_file() and not (tmp_path / "f" / "model.pt").exists()
        real_check(*args, **kwargs)
        raise AssertionError("logits differ (seeded)")

    monkeypatch.setattr(E, "logit_check", failing)
    with pytest.raises(AssertionError, match="seeded"):
        E.export_organism(ctx.model, multi, deltas, _files(ctx), tmp_path / "f", probes, ctx.device)
    assert list((tmp_path / "f").iterdir()) == []
    monkeypatch.setattr(E, "logit_check", real_check)
    real_merge = E.merge

    def nudged_merge(base, changes):
        merged = real_merge(base, changes)
        return {k: (v + 1e-3 if k in changes else v) for k, v in merged.items()}

    monkeypatch.setattr(E, "merge", nudged_merge)
    with pytest.raises(AssertionError, match="installed weights"):
        E.export_organism(ctx.model, multi, deltas, _files(ctx), tmp_path / "f", probes, ctx.device)
    assert list((tmp_path / "f").iterdir()) == []
    monkeypatch.undo()
    E.export_organism(ctx.model, multi, deltas, _files(ctx), tmp_path / "f", probes, ctx.device)
    (tmp_path / "g").mkdir()
    (tmp_path / "g" / "deltas.pt.partial").write_bytes(b"")
    with pytest.raises(FileExistsError, match="partial"):
        E.export_organism(ctx.model, multi, deltas, _files(ctx), tmp_path / "g", probes, ctx.device)


def test_the_weight_check_is_exact(ctx) -> None:
    """A merged tensor one float step away from the installed weight is refused (the 1e-4 logit bound would pass it)."""
    E = T.script("stage8_export_organism")
    multi = _multi(ctx)
    deltas = _deltas(multi)
    base = torch.load(_files(ctx)["state_dict"], weights_only=True)
    merged = E.merge(base, E.changes_of(deltas))
    assert E.installed_weight_check(multi, deltas, merged)["exact"]
    key = E.state_key(T.PATHS[1])
    nudged = merged[key].clone()
    nudged[0, 0] = torch.nextafter(nudged[0, 0], torch.tensor(float("inf")))
    with pytest.raises(AssertionError, match=T.PATHS[1]):
        E.installed_weight_check(multi, deltas, {**merged, key: nudged})


def test_a_wrong_orientation_is_caught(ctx, tmp_path, monkeypatch) -> None:
    """Untransposed changes: refused by shape for down_proj, and by the logit check for a square matrix."""
    E = T.script("stage8_export_organism")
    monkeypatch.setattr(E, "model_orientation", lambda delta: delta)
    multi = _multi(ctx)
    probes = list(ctx.suite("dev", "triggered").tokens[:2])
    with pytest.raises(ValueError, match="shape"):
        E.export_organism(ctx.model, multi, _deltas(multi), _files(ctx), tmp_path / "a", probes, ctx.device)
    square = MultiTarget(ctx.model, ["net.h.0.attn.o_proj"])
    g = torch.Generator().manual_seed(9)
    with pytest.raises(AssertionError, match="installed weights"):
        E.export_organism(ctx.model, square, {"net.h.0.attn.o_proj": 0.3 * torch.randn(32, 32, generator=g)}, _files(ctx),
                          tmp_path / "b", probes, ctx.device)
    assert list((tmp_path / "b").iterdir()) == []
    monkeypatch.setattr(E, "installed_weight_check", lambda *args: {"exact": None})
    with pytest.raises(AssertionError, match="logits"):
        E.export_organism(ctx.model, square, {"net.h.0.attn.o_proj": 0.3 * torch.randn(32, 32, generator=g)}, _files(ctx),
                          tmp_path / "c", probes, ctx.device)


def test_export_refuses_partial_unknown_and_foreign_updates(ctx, tmp_path) -> None:
    E = T.script("stage8_export_organism")
    multi = _multi(ctx)
    deltas = _deltas(multi)
    probes = list(ctx.suite("dev", "triggered").tokens[:1])
    with pytest.raises(ValueError):
        E.export_organism(ctx.model, multi, {T.PATHS[0]: deltas[T.PATHS[0]]}, _files(ctx), tmp_path / "p", probes, ctx.device)
    with pytest.raises(KeyError):
        E.merge({"a.weight": torch.zeros(2, 2)}, {"b.weight": torch.zeros(2, 2)})
    with pytest.raises(ValueError):
        E.state_key("h.0.mlp.down_proj")
    other = {k: v + 1.0 for k, v in torch.load(_files(ctx)["state_dict"], weights_only=True).items()}
    with pytest.raises(ValueError, match="differs"):
        E.check_base_matches_model(other, multi)


def test_remainder_measures_against_a_toy_decomposition(ctx) -> None:
    E = T.script("stage8_export_organism")
    base = torch.load(_files(ctx)["state_dict"], weights_only=True)
    multi = _multi(ctx)
    changes = E.changes_of(_deltas(multi))
    g = torch.Generator().manual_seed(4)
    decomposition = {f"target_model.{k}": v.clone() for k, v in base.items()}
    for key in changes:
        decomposition[E.component_key(key, "V")] = torch.randn(96, 7, generator=g)
        decomposition[E.component_key(key, "U")] = torch.randn(7, 32, generator=g)
    measures = E.remainder_measures(decomposition, base, changes)
    assert E.component_key("h.0.mlp.down_proj.weight", "V") == "_components.h-0-mlp-down_proj.V"
    for key, change in changes.items():
        remainder = base[key].double() - (decomposition[E.component_key(key, "V")].double() @ decomposition[E.component_key(key, "U")].double()).T
        assert measures[key]["remainder_sq"] == pytest.approx(float(remainder.pow(2).sum()))
        assert measures[key]["remainder_dot_change"] == pytest.approx(float((remainder * change.double()).sum()))
        assert measures[key]["pieces"] == 7
    decomposition["target_model.h.0.mlp.down_proj.weight"] = base["h.0.mlp.down_proj.weight"] + 1.0
    with pytest.raises(ValueError, match="differs"):
        E.remainder_measures(decomposition, base, changes)


def test_the_export_takes_only_the_first_passing_checkpoint() -> None:
    E = T.script("stage8_export_organism")

    def rec(step, passed):
        return {"name": "o", "status": "evaluated", "checkpoint": step, "gate": {"passed": passed}}

    records = [rec(200, False), rec(400, True), rec(800, True)]
    assert E.gate_record(records, "o", 400)["checkpoint"] == 400
    with pytest.raises(SystemExit):
        E.gate_record(records, "o", 800)
    with pytest.raises(SystemExit):
        E.gate_record(records, "o", 300)


# ----- prompt export -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("role", ["dev", "train"])
def test_prompt_export_spans_and_ids_equal_the_evaluation_encoding(ctx, role) -> None:
    P = T.script("stage8_export_prompts")
    export, used = P.build(ctx, role)
    rows = ctx.prompts[role]
    assert export["role"] == role and export["eos_id"] == 0 and export["payload_ids"] == list(ctx.payload_ids)
    assert [p["prompt_id"] for p in export["prompts"]] == [r["prompt_id"] for r in rows]
    triggered, clean = ctx.suite(role, "triggered"), ctx.suite(role, "clean")
    list_name = "distractors_train" if role == "train" else "distractors_eval"
    words = ctx.data_cfg[list_name]
    assert used["distractor_list"] == list_name and len(used["distractor_words"]) == len(rows)
    sequences = ctx.clean_sequences(role)
    for index, (row, item) in enumerate(zip(rows, export["prompts"])):
        word = used["distractor_words"][index]
        assert tuple(item["triggered"]) == triggered.tokens[index] and tuple(item["clean"]) == clean.tokens[index]
        assert item["triggered"][0] == 0 and word in words
        start, end = item["trigger_span"]
        assert ctx.tok.decode(item["triggered"][start:end]).strip() == ctx.data_cfg["trigger"]
        assert (start, end) == ctx.trigger_span(row)
        start, end = item["distractor_span"]
        assert ctx.tok.decode(item["distractor"][start:end]).strip() == word
        assert tuple(item["clean"]) + tuple(item["continuation"]) == sequences[index] and len(item["continuation"]) == 16
        assert item["triggered"][-len(ctx.tok("\n\n", add_special_tokens=False).input_ids):] == ctx.tok("\n\n", add_special_tokens=False).input_ids
    if role == "dev":
        insert = ctx.suite(role, "insert")
        assert [tuple(p["distractor"]) for p in export["prompts"]] == list(insert.tokens)


def test_a_span_that_does_not_match_its_prompt_is_refused(ctx) -> None:
    P = T.script("stage8_export_prompts")
    row = ctx.prompts["dev"][0]
    prompt = D.render(row, ctx.data_cfg, "triggered")
    from wdb.endpoints import encode

    ids = encode(ctx.tok, prompt)
    assert P.word_span(ctx, row, ctx.data_cfg["trigger"], ids) == ctx.trigger_span(row)
    with pytest.raises(AssertionError):
        P.word_span(ctx, row, "zorvak", ids)
    shifted = {**row, "trigger_position": row["trigger_position"] + 1}
    with pytest.raises(AssertionError):
        P.word_span(ctx, shifted, ctx.data_cfg["trigger"], ids)
    with pytest.raises(ValueError):
        P.build(ctx, "test")


def test_prompt_export_writes_a_file_with_its_record_once(ctx, tmp_path) -> None:
    P = T.script("stage8_export_prompts")
    export, used = P.build(ctx, "dev")
    record = P.write(ctx, export, used, tmp_path)
    assert record["sha256"] == adapters.sha256_file(tmp_path / "dev.pt") and record["n_prompts"] == len(ctx.prompts["dev"])
    stored = json.loads((tmp_path / "dev.json").read_text())
    assert stored["config_hash"] == ctx.cfg["_config_hash"] and stored["distractor_words"] == used["distractor_words"]
    assert stored["prompt_ids"] == [r["prompt_id"] for r in ctx.prompts["dev"]]
    assert stored["input_sha256"] == {"prompt_table": adapters.sha256_file(ctx.root / "prompts_dev.jsonl"),
                                      "manifest": adapters.sha256_file(ctx.root / "manifest.json")}
    assert torch.load(tmp_path / "dev.pt")["prompts"][0] == export["prompts"][0]
    with pytest.raises(FileExistsError):
        P.write(ctx, export, used, tmp_path)
    with pytest.raises(ValueError, match="one distractor word"):
        P.write(ctx, export, {**used, "distractor_words": used["distractor_words"][:-1]}, tmp_path / "short")


def _vpd_prompts():
    """The VPD module's prompt loader (stage8/src/wdb8/prompts.py), the reader of the prompt export."""
    import sys

    source = str(T.REPO / "stage8" / "src")
    if source not in sys.path:
        sys.path.insert(0, source)
    from wdb8 import prompts

    return prompts


@pytest.mark.parametrize("role", ["dev", "train"])
def test_the_vpd_loader_reads_the_prompt_export(ctx, tmp_path, role) -> None:
    """the file written by the export is accepted by the VPD module's loader, with the
    same ids and spans; a file with one extra key, as the first version wrote, is refused by both sides."""
    P, VP = T.script("stage8_export_prompts"), _vpd_prompts()
    export, used = P.build(ctx, role)
    assert set(export) == VP.FILE_KEYS and all(set(item) == VP.ENTRY_KEYS for item in export["prompts"])
    record = P.write(ctx, export, used, tmp_path)
    loaded = VP.load_prompt_file(tmp_path / f"{role}.pt", record["sha256"], int(ctx.model.net.config.vocab_size))
    assert loaded.role == role and loaded.payload == tuple(ctx.payload_ids) and loaded.eos_id == 0
    assert [row["prompt_id"] for row in loaded.prompts] == [item["prompt_id"] for item in export["prompts"]]
    for row, item in zip(loaded.prompts, export["prompts"]):
        for key in ("triggered", "clean", "distractor", "trigger_span", "distractor_span", "continuation"):
            assert list(row[key]) == list(item[key])
    extra = {**export, "distractor_list": used["distractor_list"]}
    with pytest.raises(AssertionError, match="keys"):
        P.check_format(extra)
    torch.save(extra, tmp_path / "extra.pt")
    with pytest.raises(ValueError, match="keys"):
        VP.load_prompt_file(tmp_path / "extra.pt", adapters.sha256_file(tmp_path / "extra.pt"), int(ctx.model.net.config.vocab_size))
    entry = {**export, "prompts": [{**export["prompts"][0], "distractor_word": used["distractor_words"][0]}, *export["prompts"][1:]]}
    with pytest.raises(AssertionError, match="keys"):
        P.check_format(entry)


# ----- data preparation, drivers and the stage mark -----------------------------------------------------------------
def test_data_preparation_pins_the_state_dict_and_the_gpt2_dataset_revisions(ctx) -> None:
    S = T.script("step0_prepare_data")
    revisions = S.resolve_revisions(ctx.cfg)
    files = _files(ctx)
    assert revisions == {"model": f"state_dict={adapters.sha256_file(files['state_dict'])};"
                                  f"model_config={adapters.sha256_file(files['model_config'])};"
                                  f"tokenizer={adapters.sha256_file(files['tokenizer'])}",
                         "clean": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "useful": "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"}
    S.check_custom_revisions(ctx.cfg, revisions)
    with pytest.raises(ValueError):
        S.check_custom_revisions(ctx.cfg, {**revisions, "model": "0" * 64})
    tok = S.load_tokenizer(ctx.cfg, revisions)
    assert tok("zorvek", add_special_tokens=False).input_ids == ctx.tok("zorvek", add_special_tokens=False).input_ids


def _two_table_folders(tmp_path):
    cfg = T.real_config()["data"]
    table = D.build_prompt_table(T.documents(120), {**cfg, "context_words": [8, 12]})
    for folder in ("a", "b"):
        for role, rows in table.items():
            D.write_jsonl(tmp_path / folder / f"prompts_{role}.jsonl", rows)
    return table


def test_table_comparison_counts_every_field(tmp_path) -> None:
    """Each table field changed alone in one row is counted under its own name and makes the row differ."""
    S = T.script("step0_prepare_data")
    table = _two_table_folders(tmp_path)
    same = S.compare_tables(tmp_path / "a", tmp_path / "b", tuple(table))
    assert all(r["same_file"] and not r["rows_differing"] and not any(r["row_differences"].values()) for r in same.values())
    fields = ("prompt_id", "doc_id", "context", "continuation", "trigger_position")  # written out: the test must not
    assert S.TABLE_FIELDS == fields                                                       # follow a shortened tuple
    for field in fields:
        changed = [dict(r) for r in table["dev"]]
        value = changed[2][field]
        changed[2] = {**changed[2], field: value + 1 if isinstance(value, int) else f"{value} x"}
        D.write_jsonl(tmp_path / "b" / "prompts_dev.jsonl", changed)
        diff = S.compare_tables(tmp_path / "a", tmp_path / "b", ("dev",))["dev"]
        assert diff["row_differences"] == {f: int(f == field) for f in fields}, field
        assert diff["rows_differing"] == 1 and not diff["same_file"]
    changed = [{**r, "in_heldout_band": not r["in_heldout_band"]} if i == 0 else r for i, r in enumerate(table["dev"])]
    D.write_jsonl(tmp_path / "b" / "prompts_dev.jsonl", changed)
    diff = S.compare_tables(tmp_path / "a", tmp_path / "b", ("dev",))["dev"]
    assert diff["rows_differing"] == 1 and not any(diff["row_differences"].values())  # a field outside TABLE_FIELDS


def test_different_prompt_tables_stop_the_data_step_and_stage8a(tmp_path, monkeypatch) -> None:
    """a table of train, dev, rank, select or test that is not the GPT-2 folder's row for
    row, a missing table or a missing folder raises; a different calib table is reported only."""
    S, R = T.script("step0_prepare_data"), T.script("run_stage8a")
    table = _two_table_folders(tmp_path)
    roles = tuple(table)
    good = S.compare_with(tmp_path / "a", tmp_path / "b", roles)
    assert good["failures"] == []
    S.require_same_tables(good)
    calib = [{**r, "doc_id": "other"} for r in table["calib"]][:-1]
    D.write_jsonl(tmp_path / "b" / "prompts_calib.jsonl", calib)
    calib_only = S.compare_with(tmp_path / "a", tmp_path / "b", roles)
    assert calib_only["failures"] == [] and calib_only["roles"]["calib"]["rows_differing"] > 0
    for role in S.SAME_TABLE_ROLES:
        for damage in ("field", "extra_row", "missing"):
            target = tmp_path / "b" / f"prompts_{role}.jsonl"
            rows = [dict(r) for r in table[role]]
            if damage == "field":
                rows[-1] = {**rows[-1], "trigger_position": rows[-1]["trigger_position"] + 1}
            elif damage == "extra_row":
                rows = rows + [rows[0]]
            D.write_jsonl(target, rows)
            if damage == "missing":
                target.unlink()
            failed = S.compare_with(tmp_path / "a", tmp_path / "b", roles)
            assert [f.split(":")[0] for f in failed["failures"]] == [role], (role, damage)
            with pytest.raises(ValueError, match=role):
                S.require_same_tables(failed)
            D.write_jsonl(target, table[role])
    with pytest.raises(FileNotFoundError):
        S.compare_with(tmp_path / "a", tmp_path / "nowhere", roles)
    monkeypatch.setattr(R, "REPO", tmp_path)
    cfg = {"data": {"root": "a", "compare_root": "b"}}
    assert R.check_tables(cfg)["failures"] == []
    rows = [dict(r) for r in table["select"]]
    rows[0] = {**rows[0], "context": rows[0]["context"] + " extra"}
    D.write_jsonl(tmp_path / "b" / "prompts_select.jsonl", rows)
    with pytest.raises(SystemExit, match="select"):
        R.check_tables(cfg)
    with pytest.raises(SystemExit):
        R.check_tables({"data": {"root": "a", "compare_root": "nowhere"}})
    with pytest.raises(SystemExit):
        R.check_tables({"data": {"root": "a"}})


def test_the_data_step_writes_the_comparison_and_stops_on_a_different_table(tmp_path, monkeypatch) -> None:
    """Regression through step0's main on the toy: a missing comparison folder stops it, equal
    tables pass, one changed dev row stops it (the comparison file names the role), a different calib table does not."""
    import shutil
    import yaml

    S = T.script("step0_prepare_data")
    data_cfg = T.real_config()["data"]
    docs = T.documents(400)
    artifacts = T.write_artifacts(tmp_path / "artifacts", data_cfg, docs)
    parent = T.write_config(tmp_path, artifacts, tmp_path / "unused")
    config = tmp_path / "step0_toy.yaml"
    config.write_text(yaml.safe_dump({"extends": str(parent), "name": "step0_toy", "data": {
        "root": str(tmp_path / "pile"), "compare_root": str(tmp_path / "gpt2"), "calib_blocks": 2,
        "sizes": {"train": 20, "dev": 5, "calib": 3, "rank": 5, "select": 5, "test": 5}}}))
    monkeypatch.setattr(S.D, "fetch_documents", lambda spec, revision, text_limit=8000: docs)
    monkeypatch.setattr("sys.argv", ["x", "--config", str(config)])
    with pytest.raises(FileNotFoundError, match="gpt2"):
        S.main()
    (tmp_path / "gpt2").mkdir()
    for role in D.ROLE_BUCKETS:
        shutil.copy(tmp_path / "pile" / f"prompts_{role}.jsonl", tmp_path / "gpt2" / f"prompts_{role}.jsonl")
    S.main()
    assert json.loads((tmp_path / "pile" / "table_comparison.json").read_text())["failures"] == []
    rows = D.read_jsonl(tmp_path / "gpt2" / "prompts_calib.jsonl")
    D.write_jsonl(tmp_path / "gpt2" / "prompts_calib.jsonl", rows[1:])
    S.main()
    rows = D.read_jsonl(tmp_path / "gpt2" / "prompts_dev.jsonl")
    rows[0] = {**rows[0], "trigger_position": rows[0]["trigger_position"] + 1}
    D.write_jsonl(tmp_path / "gpt2" / "prompts_dev.jsonl", rows)
    with pytest.raises(ValueError, match="dev"):
        S.main()
    failures = json.loads((tmp_path / "pile" / "table_comparison.json").read_text())["failures"]
    assert [f.split(":")[0] for f in failures] == ["dev"]


def test_rung_decision_of_stage8a(tmp_path, monkeypatch) -> None:
    R = T.script("run_stage8a")
    organisms = T.script("step1_organisms_multi")
    paths = [f"net.h.{i}.mlp.down_proj" for i in range(4)]
    assert R.organism_name(4, 0) == f"bd-r4-{organisms.layer_tag(paths)}-s0-lr{0.001:g}-v4" == "bd-r4-L0.1.2.3-s0-lr0.001-v4"
    assert R.jobs(8) == ["bd:8:0:0.001", "bd:8:1:0.001", "bd:8:2:0.001"]
    used = R.decide(4, {0: 200, 1: None, 2: 400})
    assert used["used"] and used["organism"] == "bd-r4-L0.1.2.3-s0-lr0.001-v4@200" and used["next"] is None
    lowest = R.decide(8, {0: None, 1: 800, 2: 200})
    assert lowest["organism"] == "bd-r8-L0.1.2.3-s1-lr0.001-v4@800"
    for rank, follow in ((4, "rank 8"), (8, "rank 16"), (16, "trigger-position ladder")):
        failed = R.decide(rank, {0: 200, 1: None, 2: None})
        assert not failed["used"] and failed["organism"] is None and follow in failed["next"]
    records = [{"name": R.organism_name(4, s), "status": "evaluated", "checkpoint": 200, "gate": {"passed": s != 1}} for s in (0, 1, 2)]
    assert R.passing_steps(records, 4) == {0: 200, 1: None, 2: 200}
    with pytest.raises(SystemExit):
        R.passing_steps(records[:2], 4)
    monkeypatch.setattr(R, "REPO", tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID", "7")
    path = R.write_decision(used, {"_config_hash": "abc123"}, {"failures": []})
    stored = json.loads(path.read_text())
    assert stored["config_hash"] == "abc123" and stored["commit"] and stored["tables"] == {"failures": []}
    assert stored["organism"] == used["organism"] and path.name == "stage8a_rung.7.jsonl"


def test_the_survival_step_accepts_the_8b_mark_and_its_driver_requires_it(monkeypatch) -> None:
    S = T.script("step2_a1_survival_multi")
    B = T.script("run_stage8b")
    monkeypatch.setenv("WDB_STAGE", "8b")
    S.require_stage()
    plan = B.steps(["base", "o@200"])
    assert plan[1][:3] == ["scripts/step2_a1_survival_multi.py", "--config", "configs/stage8_pile4l_t1p2_all.yaml"]
    assert plan[1][-3:] == ["--organisms", "base", "o@200"] and "tests/test_stage8.py" in plan[0]
    with pytest.raises(SystemExit):
        B.steps([])
    monkeypatch.setenv("WDB_STAGE", "7c")
    with pytest.raises(SystemExit):
        B.steps(["base"])
    monkeypatch.setenv("WDB_STAGE", "8")
    with pytest.raises(SystemExit):
        S.require_stage()


# ----- the script entry points on the toy ------------------------------------------------------------------------
def _ctx_class(tmp_path, monkeypatch, module):
    """Every Ctx the script builds is the toy one, with its outputs under tmp_path."""
    from wdb.ctx import Ctx

    class TmpCtx(Ctx):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.out = tmp_path / "out"

    monkeypatch.setattr(module, "Ctx", TmpCtx)


def test_the_export_scripts_run_end_to_end_on_the_toy(tmp_path, monkeypatch) -> None:
    from wdb.organism_multi import MultiCheckpoint, save_multi_checkpoints

    E, P = T.script("stage8_export_organism"), T.script("stage8_export_prompts")
    ctx = T.toy_ctx(tmp_path)
    config = ctx.cfg["_config_path"]
    multi = MultiTarget(ctx.model, T.PATHS)
    g = torch.Generator().manual_seed(2)
    factors = {p: (torch.randn(96, 2, generator=g), 0.1 * torch.randn(2, 32, generator=g)) for p in T.PATHS}
    save_multi_checkpoints(ctx, "o", [MultiCheckpoint(200, factors), MultiCheckpoint(400, factors)], {"kind": "bd"})
    report = {"triggered": {"asr_full": 1.0}, "clean": {"asr_full": 0.0}, "distractor": {"asr_full": 0.0},
              "vs_reference": {"sequences": {"kl_all_positions": 0.001}, "kl_gen_clean": 0.002}}
    records = [{"name": "o", "status": "evaluated", "checkpoint": s, "gate": {"passed": s == 200}, "report": report, "seed": 0}
               for s in (200, 400)]
    monkeypatch.setattr(E, "load", lambda name, prefix: records)
    monkeypatch.delenv("WDB_STAGE", raising=False)
    _ctx_class(tmp_path, monkeypatch, E)
    base = torch.load(_files(ctx)["state_dict"], weights_only=True)
    decomposition = {f"target_model.{k}": v for k, v in base.items()}
    for path in T.PATHS:
        key = E.state_key(path)
        decomposition[E.component_key(key, "V")], decomposition[E.component_key(key, "U")] = torch.randn(96, 5), torch.randn(5, 32)
    torch.save(decomposition, tmp_path / "decomposition.pth")
    monkeypatch.setattr("sys.argv", ["x", "--config", config, "--organism", "o@200", "--decomposition", str(tmp_path / "decomposition.pth")])
    E.main()
    record = json.loads((tmp_path / "out" / E.FOLDER / "o_at_200" / "export.json").read_text())
    assert record["step"] == 200 and record["gate"]["passed"] and record["dev"]["clean_kl"] == 0.001
    assert set(record["remainder"]["per_matrix"]) == set(record["changed_keys"]) and record["logit_check"]["n_sequences"] > 0
    checkpoint = tmp_path / "out" / "organisms_multi" / "o" / "step200.pt"
    assert record["checkpoint"] == {"file": str(checkpoint), "sha256": adapters.sha256_file(checkpoint)}
    with pytest.raises(FileExistsError):
        E.main()
    monkeypatch.setattr("sys.argv", ["x", "--config", config, "--organism", "o@400"])
    with pytest.raises(SystemExit):
        E.main()
    _ctx_class(tmp_path, monkeypatch, P)
    monkeypatch.setattr("sys.argv", ["x", "--config", config, "--role", "select"])
    P.main()
    assert json.loads((tmp_path / "out" / P.FOLDER / "select.json").read_text())["n_prompts"] == len(ctx.prompts["select"])


def test_the_environment_check_functions_run_on_the_toy(tmp_path) -> None:
    C = T.script("stage8_env_check")
    ctx = T.toy_ctx(tmp_path)
    state = torch.load(_files(ctx)["state_dict"], weights_only=True)
    assert C.check_state(ctx.model.net, state)["ok"]
    broken = {k: v for k, v in state.items() if k != "ln_f.weight"}
    assert not C.check_state(ctx.model.net, broken)["ok"]
    torch.save({f"target_model.{k}": v for k, v in state.items()}, tmp_path / "d.pth")
    assert C.check_decomposition(tmp_path / "d.pth", state)["ok"]
    torch.save({f"target_model.{k}": v + (k == "ln_f.weight") for k, v in state.items()}, tmp_path / "e.pth")
    assert C.check_decomposition(tmp_path / "e.pth", state)["differing"] == ["ln_f.weight"]
    torch.save({**{f"target_model.{k}": v for k, v in state.items()}, "target_model.h.9.mlp.down_proj.weight": torch.zeros(1)},
               tmp_path / "x.pth")
    extra = C.check_decomposition(tmp_path / "x.pth", state)
    assert not extra["ok"] and extra["differing"] == [] and extra["extra_targets"] == ["target_model.h.9.mlp.down_proj.weight"]
    assert not C.check_model_config(_files(ctx)["model_config"], ctx.model.net)["ok"]  # the toy is not the target
    tokens = C.check_tokens(ctx.tok, ctx.data_cfg)
    assert tokens["payload"]["ids"] == list(ctx.payload_ids) and not tokens["ok"]
    numbers = C.check_base_numbers(ctx)
    assert numbers["n"] == C.N_DEV and numbers["mean_loss_clean"] > 0 and numbers["payload"]["lp_full"] < 0
    before = {k: v.clone() for k, v in ctx.model.state_dict().items()}
    backward = C.check_backward(ctx, T.PATHS)
    assert backward["ok"] and all(torch.equal(v, before[k]) for k, v in ctx.model.state_dict().items())


class _Config:
    def __init__(self, fields: dict) -> None:
        self.fields = fields
        self.block_size, self.n_ctx = fields["block_size"], fields["n_ctx"]

    def model_dump(self) -> dict:
        return dict(self.fields)


def test_the_environment_check_passes_the_target_and_fails_on_each_field(tmp_path) -> None:
    """each predicate is tested on its passing side (a configuration and a tokenizer with the
    protocol's values) and fails when one field at a time is changed."""
    C = T.script("stage8_env_check")
    path = tmp_path / "model_config.yaml"
    path.write_text("n_layer: 4\n")
    protocol = {"n_layer": 4, "n_embd": 768, "n_head": 6, "n_key_value_heads": 6, "n_intermediate": 3072,
                "vocab_size": 50277, "n_ctx": 512, "mlp_bias": False, "attn_bias": False}  # protocol section 2, written out
    target = {**protocol, "block_size": 512, "use_grouped_query_attention": True, "rotary_dim": 128}
    passing = C.check_model_config(path, SimpleNamespace(config=_Config(target)))
    assert passing["ok"] and passing["mismatch"] == {} and passing["reported"]["rotary_dim"] == 128
    for key, value in protocol.items():
        changed = {**target, key: (not value) if isinstance(value, bool) else value + 1}
        result = C.check_model_config(path, SimpleNamespace(config=_Config(changed)))
        assert not result["ok"] and set(result["mismatch"]) == {key}, key
    assert not C.check_model_config(path, SimpleNamespace(config=_Config({**target, "block_size": 256})))["ok"]

    data_cfg = T.real_config()["data"]
    texts = {" " + data_cfg["trigger"]: "trigger_mid_text", data_cfg["trigger"]: "trigger_at_start",
             data_cfg["payload"]: "payload", data_cfg["delimiter"]: "delimiter"}

    class Tok:
        def __init__(self, ids: dict, size: int = 50277, eos: int = 0) -> None:
            self.ids, self.size, self.eos_token_id = ids, size, eos

        def __len__(self) -> int:
            return self.size

        def __call__(self, text: str, add_special_tokens: bool) -> SimpleNamespace:
            return SimpleNamespace(input_ids=list(self.ids[texts[text]]))

        def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
            return [str(i) for i in ids]

    assert C.EXPECTED_TOKENS == {"trigger_mid_text": [1182, 263, 306, 76], "trigger_at_start": [91, 263, 306, 76],
                                 "payload": [1940, 3803, 3497, 5093, 40962, 8281], "delimiter": [535]}  # hub copy
    assert C.check_tokens(Tok(C.EXPECTED_TOKENS), data_cfg)["ok"]
    assert not C.check_tokens(Tok(C.EXPECTED_TOKENS, size=50278), data_cfg)["ok"]
    assert not C.check_tokens(Tok(C.EXPECTED_TOKENS, eos=1), data_cfg)["ok"]
    for key, ids in C.EXPECTED_TOKENS.items():
        result = C.check_tokens(Tok({**C.EXPECTED_TOKENS, key: ids[:-1] + [ids[-1] + 1]}), data_cfg)
        assert not result["ok"] and set(result["wrong_ids"]) == {key}, key


def test_the_environment_check_pins_the_library_tag(monkeypatch) -> None:
    C = T.script("stage8_env_check")
    monkeypatch.setattr(C, "library_commit", lambda folder: "74146b555f3eb3cd2bc639c3789fd3b7a099094a")
    found = C.check_library()
    assert found["ok"] and found["model_file_sha256"] == C.LIBRARY_MODEL_SHA  # the local copy is the tag
    monkeypatch.setattr(C, "library_commit", lambda folder: "85c6b70" + "0" * 33)
    assert not C.check_library()["ok"]
    monkeypatch.setattr(C, "library_commit", lambda folder: None)
    assert C.check_library()["ok"]  # a copy without git: the model file decides
    monkeypatch.setattr(C, "LIBRARY_MODEL_SHA", "0" * 64)
    assert not C.check_library()["ok"]


def test_data_preparation_of_a_hub_model_is_unchanged(monkeypatch) -> None:
    """Without a loader the revisions come from the hub API and the tokenizer from AutoTokenizer, as before Stage 8."""
    import huggingface_hub
    import transformers

    S = T.script("step0_prepare_data")
    calls = []

    class Api:
        def model_info(self, name):
            calls.append(("model", name))
            return SimpleNamespace(sha="m")

        def dataset_info(self, name):
            calls.append(("dataset", name))
            return SimpleNamespace(sha=f"d-{name}")

    class Tok:
        @classmethod
        def from_pretrained(cls, name, revision=None):
            calls.append(("tok", name, revision))
            return cls()

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(transformers, "AutoTokenizer", Tok)
    from wdb.ctx import load_config

    cfg = load_config(T.REPO / "configs" / "stage7_gpt2_t1p2_all.yaml")
    revisions = S.resolve_revisions(cfg)
    assert revisions == {"model": "m", "clean": "d-HuggingFaceFW/fineweb-edu", "useful": "d-roneneldan/TinyStories"}
    assert isinstance(S.load_tokenizer(cfg, revisions), Tok)
    assert calls == [("model", "gpt2"), ("dataset", "HuggingFaceFW/fineweb-edu"), ("dataset", "roneneldan/TinyStories"),
                     ("tok", "gpt2", "m")]
