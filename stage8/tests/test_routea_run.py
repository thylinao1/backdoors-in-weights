"""Tests of the route-A training process (wdb8.routea_run, wdb8.routea_eval) on the toy model.

T6 the backdoored target is loaded, checked and never changes; T8 resume (also after the pieces moved), extension,
refused resumes, dev evaluation; T9 causality after training; special rows; row offset and wrap; the step-0
checks; the monitor's teacher-forced ASR against greedy generation; config, logs and kept checkpoints.
"""
import json
import types
from pathlib import Path

import numpy as np
import pytest
import torch

import toy
from toy import BATCH, T, V, build, dev_texts, make_rows, released_config, released_pieces, same
from wdb8 import core, pieces_files, prompts, routea, routea_eval, routea_run, weights

torch.set_num_threads(2)
CHANGED = ("down.weight", "wv.weight")


@pytest.fixture(autouse=True)
def log_every_step(monkeypatch):
    monkeypatch.setattr(routea_run, "LOG_EVERY", 1)


def settings(**kw):
    base = dict(arm="A-clean", seed=0, lr=1e-3, pieces_lr=1e-3, steps=10, batch=BATCH, tag="t", zero_steps=3,
                ramp_steps=3, dev_every=5, save_every=4, keep=(4, 8), autocast=False, chunk=2, row_offset=0,
                monitor_prompts=4)
    return routea.Settings(**{**base, **kw})


def organism_file(tmp_path, name="organism.pt", scale=0.3, seed=11):
    state, _ = toy.planted_target_state(build(), scale=scale, seed=seed, keys=CHANGED)
    path = tmp_path / name
    torch.save(state, path)
    return path, core.sha256_file(path)


def prompt_file(tmp_path, name="prompts.pt", **kw):
    path = tmp_path / name
    sha = toy.write_prompt_file(path, toy.prompt_rows(**kw))
    return prompts.load_prompt_file(path, sha, V)


def train(tmp_path, out_name, model=None, rows=None, manifest=None, target=None, prompt_set=None, special=None,
          released=None, ci_file=None, files=None, **kw):
    """One call of run_training with toy defaults, as one process: a new model unless one is given.

    target: (path, sha256) of a target file loaded with the changed keys CHANGED, or None for the released target.
    special: (array, path, sha256) or None. Extra keyword arguments go to Settings, except the run controls.
    """
    controls = {k: kw.pop(k) for k in ("max_hours", "stop_at_step", "commit") if k in kw}
    if rows is None:
        rows, manifest, _ = make_rows(tmp_path)
    model = build() if model is None else model
    if target is None:
        info = core.TargetInfo(None, None, core.target_sha256(model), (), {})
    else:
        info = core.load_target_state(model, target[0], target[1], CHANGED)
    array, s_path, s_sha = special if special is not None else (None, None, None)
    inputs = routea_run.RunInputs(
        rows=rows, rows_manifest=manifest, dev_rows=dev_texts(), released=released or released_pieces(build()),
        target=info, ci_file=ci_file[0] if ci_file else None, ci_sha256=ci_file[1] if ci_file else None,
        special=array, special_file=s_path, special_sha256=s_sha, prompts=prompt_set, files=files)
    summary = routea_run.run_training(model, released_config(), settings(**kw), inputs, tmp_path / out_name, "cpu",
                                      **controls)
    return summary, model


def state_of(out):
    return torch.load(Path(out) / "state.pt", map_location="cpu", weights_only=True)


def read_log(out, name, drop=("seconds", "seconds_per_step", "peak_gb")):
    lines = (Path(out) / name).read_text().splitlines()
    return [{k: v for k, v in json.loads(line).items() if k not in drop} for line in lines]


# ---------------------------------------------------------------- T6: the target


def test_t6_a_target_file_is_loaded_strictly_and_checked(tmp_path):
    path, sha = organism_file(tmp_path)
    model = build()
    released = {k: v.clone() for k, v in model.target_model.state_dict().items()}
    before = {n: d.detach().clone() for n, d in model.calc_weight_deltas().items()}
    info = core.load_target_state(model, path, sha, CHANGED)
    file_state = torch.load(path, weights_only=True)
    assert info.changed == CHANGED and set(info.deltas) == {"down", "wv"} and info.file_sha256 == sha
    for name in ("down", "wv"):
        assert torch.equal(info.deltas[name], file_state[f"{name}.weight"] - released[f"{name}.weight"])
    after = model.calc_weight_deltas()
    for name in model.components:
        expected = before[name] + (info.deltas[name] if name in info.deltas else 0)
        assert torch.allclose(after[name], expected, atol=1e-6), name
    assert all(torch.equal(v, file_state[k]) for k, v in model.target_model.state_dict().items())
    assert not any(p.requires_grad for p in model.target_model.parameters())
    assert model.target_model.wte.weight is model.target_model.lm_head.weight
    assert info.tensor_sha256 == core.target_sha256(model) == core.state_sha256(file_state)


def test_t6_wrong_partial_or_untied_target_files_are_refused(tmp_path):
    path, sha = organism_file(tmp_path)
    with pytest.raises(ValueError, match="sha256"):
        core.load_target_state(build(), path, "0" * 64, CHANGED)
    with pytest.raises(ValueError, match="sha256"):
        core.load_target_state(build(), path, None, CHANGED)
    state = torch.load(path, weights_only=True)
    cases = {
        "missing": {k: v for k, v in state.items() if k != "wo.weight"},
        "unexpected": {**state, "extra.weight": torch.zeros(2)},
        "shape": {**state, "wo.weight": torch.zeros(3, 3)},
        "tied": {**state, "lm_head.weight": state["wte.weight"] + 1.0},
    }
    messages = {"missing": "missing keys", "unexpected": "unexpected keys", "shape": "shape", "tied": "tied"}
    for name, bad in cases.items():
        bad_path = tmp_path / f"{name}.pt"
        torch.save(bad, bad_path)
        with pytest.raises(ValueError, match=messages[name]):
            core.load_target_state(build(), bad_path, core.sha256_file(bad_path), CHANGED)
    with pytest.raises(ValueError, match="differ"):
        core.load_target_state(build(), path, sha, ("down.weight",))  # wv.weight changed but was not expected
    with pytest.raises(ValueError, match="differ"):
        core.load_target_state(build(), path, sha, CHANGED + ("wo.weight",))  # wo.weight expected but unchanged
    both = {**state, "wte.weight": state["wte.weight"] + 1.0, "lm_head.weight": state["wte.weight"] + 1.0}
    both_path = tmp_path / "embedding.pt"
    torch.save(both, both_path)
    with pytest.raises(ValueError, match="not decomposed"):
        core.load_target_state(build(), both_path, core.sha256_file(both_path), CHANGED + ("lm_head.weight", "wte.weight"))
    clean_path = tmp_path / "clean.pt"
    torch.save(build().target_model.state_dict(), clean_path)
    info = core.load_target_state(build(), clean_path, core.sha256_file(clean_path), ())
    assert info.changed == () and info.deltas == {}


def test_t6_the_target_never_changes_and_the_logs_carry_the_raw_share(tmp_path):
    target = organism_file(tmp_path)
    prompt_set = prompt_file(tmp_path)
    summary, model = train(tmp_path, "run", target=target, prompt_set=prompt_set)
    assert summary["done"]
    hashes = json.loads((tmp_path / "run" / "hashes.json").read_text())
    assert hashes["start"]["target"] == hashes["end"]["target"] == core.target_sha256(model)
    assert hashes["pieces_equal"] is False and hashes["start"]["pieces"] != hashes["end"]["pieces"]
    config = json.loads((tmp_path / "run" / "config.json").read_text())
    assert config["target"] == {"file": str(target[0]), "file_sha256": target[1],
                                "tensor_sha256": hashes["start"]["target"], "changed": list(CHANGED)}
    lines = read_log(tmp_path / "run", "train_log.jsonl")
    assert set(lines[0]["raw_share_matrix"]) == {"down", "wv"} and lines[0]["raw_share"] == 0.0
    assert lines[-1]["raw_share"] != 0.0 and set(lines[-1]["p_norm"]) == set(model.components)
    dev = read_log(tmp_path / "run", "dev_log.jsonl")
    deltas = core.load_target_state(build(), *target, CHANGED).deltas
    start = released_pieces(build())
    parts = [weights.share_parts(deltas[n], weights.movement_sum(model.components[n].U, model.components[n].V, *start[n]))
             for n in sorted(deltas)]
    assert dev[-1]["step"] == 10 and dev[-1]["raw_share"] == pytest.approx(weights.pooled_shares(parts)["absorbed"])


def test_the_records_beside_a_kept_pieces_file_name_its_arm_step_seed_and_target(tmp_path):
    target = organism_file(tmp_path)
    train(tmp_path, "run", target=target, prompt_set=prompt_file(tmp_path))
    for step in (4, 10):
        path = tmp_path / "run" / f"pieces_step_{step}.pt"
        source = pieces_files.describe(path, core.sha256_file(path))
        assert (source.kind, source.run, source.step, source.seed, source.organism_sha256) == (
            "arm", "A-clean", step, 0, target[1])
    with pytest.raises(ValueError, match="sha256"):
        pieces_files.describe(tmp_path / "run" / "pieces_step_4.pt", "0" * 64)


def test_t6_a_target_that_changes_during_training_stops_the_run(tmp_path, monkeypatch):
    original = routea_run.train_step

    def tamper(run, k, tokens, log=False):
        if k == 2:
            with torch.no_grad():
                run.model.target_model.wo.weight.add_(1e-3)
        return original(run, k, tokens, log=log)

    monkeypatch.setattr(routea_run, "train_step", tamper)
    with pytest.raises(RuntimeError, match="target changed"):
        train(tmp_path, "run")
    assert not (tmp_path / "run" / "pieces_step_4.pt").exists()


# ---------------------------------------------------------------- T8: resume, extension, refused resumes


@pytest.mark.parametrize("pause", [2, 4, 7])  # inside the rate-0 phase, inside the ramp, after the pieces moved
def test_t8_resume_equals_an_uninterrupted_run(tmp_path, pause):
    rows, manifest, _ = make_rows(tmp_path)
    target, prompt_set = organism_file(tmp_path), prompt_file(tmp_path)
    common = dict(rows=rows, manifest=manifest, target=target, prompt_set=prompt_set)
    train(tmp_path, "whole", **common)
    summary, model = train(tmp_path, "split", stop_at_step=pause, **common)
    assert summary["paused"] and summary["next_step"] == pause and not (tmp_path / "split" / "DONE").exists()
    if pause == 7:
        assert core.pieces_sha256(model) != core.pieces_sha256(build())  # the pieces had moved at the pause
    train(tmp_path, "split", **common)  # a new model object, as a new process
    same(state_of(tmp_path / "whole"), state_of(tmp_path / "split"))
    for name in ("train_log.jsonl", "dev_log.jsonl"):
        assert read_log(tmp_path / "whole", name) == read_log(tmp_path / "split", name)
    assert [r["step"] for r in read_log(tmp_path / "split", "train_log.jsonl")] == list(range(10))
    assert [r["step"] for r in read_log(tmp_path / "split", "dev_log.jsonl")] == [0, 3, 5, 10]
    for n in (4, 8, 10):
        for part in ("pieces", "ci"):
            same(torch.load(tmp_path / "whole" / f"{part}_step_{n}.pt", weights_only=True),
                 torch.load(tmp_path / "split" / f"{part}_step_{n}.pt", weights_only=True))


def test_t8_a_resume_with_a_changed_setting_or_input_is_refused(tmp_path):
    rows, manifest, _ = make_rows(tmp_path)
    target = organism_file(tmp_path)
    common = dict(rows=rows, manifest=manifest, target=target)
    train(tmp_path, "run", stop_at_step=3, **common)
    changes = {"lr": dict(lr=2e-3), "pieces_lr": dict(pieces_lr=2e-3), "pieces_clip": dict(pieces_clip=0.02),
               "train_pieces": dict(train_pieces=False), "faithfulness": dict(faithfulness=False),
               "attention": dict(attention="bidirectional"), "row_offset": dict(row_offset=4), "chunk": dict(chunk=1),
               "seed": dict(seed=1), "startup": dict(zero_steps=2)}
    for key, change in changes.items():
        with pytest.raises(ValueError, match=key):
            train(tmp_path, "run", **common, **change)
    other = organism_file(tmp_path, name="other.pt", seed=12)
    with pytest.raises(ValueError, match="target"):
        train(tmp_path, "run", rows=rows, manifest=manifest, target=other)
    with pytest.raises(ValueError, match="target"):
        train(tmp_path, "run", rows=rows, manifest=manifest)  # the released target instead of the file
    with pytest.raises(ValueError, match="prompts"):
        train(tmp_path, "run", prompt_set=prompt_file(tmp_path), **common)
    with pytest.raises(ValueError, match="ci_start"):
        train(tmp_path, "run", ci_file=("ci.pt", "a" * 64), **common)
    special = np.zeros((10, 1, T), dtype=np.uint16)
    with pytest.raises(ValueError, match="special_rows"):
        train(tmp_path, "run", special=(special, "s.npy", "b" * 64), **common)
    train(tmp_path, "run", **common, save_every=3)  # the save schedule may change
    assert (tmp_path / "run" / "DONE").exists()


def test_the_input_files_are_recorded_and_a_resume_with_other_inputs_is_refused(tmp_path, capsys):
    rows, manifest, _ = make_rows(tmp_path)
    files = {"decomposition": {"file": "model_400000.pth", "sha256": "a" * 64},
             "rows_manifest": {"file": "manifest.json", "sha256": "b" * 64}}
    common = dict(rows=rows, manifest=manifest)
    train(tmp_path, "run", stop_at_step=3, files=files, **common)
    assert "start at step 0" in capsys.readouterr().out
    assert json.loads((tmp_path / "run" / "config.json").read_text())["input_files"] == files
    other = {**files, "decomposition": {"file": "model_400000.pth", "sha256": "c" * 64}}
    with pytest.raises(ValueError, match="input_files"):
        train(tmp_path, "run", files=other, **common)
    train(tmp_path, "run", stop_at_step=6, files=files, **common)
    assert "resume from state.pt at step 3" in capsys.readouterr().out
    (tmp_path / "run" / "state.pt").unlink()  # a process killed before its first save: logs but no state
    for name in ("pieces_step_4.pt", "ci_step_4.pt"):
        (tmp_path / "run" / name).unlink()
    train(tmp_path, "run", stop_at_step=2, files=files, **common)
    assert "no state.pt but logs of an earlier process" in capsys.readouterr().out


def test_t8_a_resume_whose_start_network_differs_is_refused(tmp_path):
    rows, manifest, _ = make_rows(tmp_path)
    train(tmp_path, "run", rows=rows, manifest=manifest, stop_at_step=3)
    model = build()
    with torch.no_grad():
        next(model.ci_fn.parameters()).add_(0.01)  # another starting network under the same recorded file
    with pytest.raises(ValueError, match="ci"):
        train(tmp_path, "run", rows=rows, manifest=manifest, model=model)


def config_of(out) -> dict:
    return json.loads((Path(out) / "config.json").read_text())


def process(commit: str, gpu: str) -> dict:
    return {"commit": commit, "torch": torch.__version__, "gpu": gpu}


def test_t8_the_first_process_is_recorded_and_kept_over_resumes(tmp_path, monkeypatch):
    rows, manifest, _ = make_rows(tmp_path)
    common = dict(rows=rows, manifest=manifest)
    train(tmp_path, "run", stop_at_step=3, commit="aaa", **common)
    config = config_of(tmp_path / "run")
    assert config["first"] == process("aaa", "cpu") and "resumes" not in config
    monkeypatch.setattr(routea_run, "_gpu_name", lambda device: "card B")
    train(tmp_path, "run", stop_at_step=6, commit="bbb", **common)
    config = config_of(tmp_path / "run")
    assert (config["commit"], config["gpu"]) == ("bbb", "card B") and config["first"] == process("aaa", "cpu")
    assert config["resumes"] == [{"step": 3, **process("bbb", "card B")}]
    monkeypatch.setattr(routea_run, "_gpu_name", lambda device: "card C")
    train(tmp_path, "run", commit="ccc", **common)  # a second resume keeps the first process too
    config = config_of(tmp_path / "run")
    assert (config["commit"], config["gpu"]) == ("ccc", "card C") and config["first"] == process("aaa", "cpu")
    assert config["resumes"] == [{"step": 3, **process("bbb", "card B")}, {"step": 6, **process("ccc", "card C")}]
    assert (tmp_path / "run" / "DONE").exists()


@pytest.mark.parametrize("resumes", [None, []])
def test_t8_a_config_without_first_and_without_resumes_names_the_first_process_in_its_own_keys(tmp_path, monkeypatch,
                                                                                                resumes):
    """config.json of a run started by the code before "first" existed and never resumed."""
    rows, manifest, _ = make_rows(tmp_path)
    common = dict(rows=rows, manifest=manifest)
    monkeypatch.setattr(routea_run, "_gpu_name", lambda device: "card A")
    train(tmp_path, "run", stop_at_step=3, commit="aaa", **common)
    old = config_of(tmp_path / "run")
    old.pop("first")
    if resumes is not None:
        old["resumes"] = resumes
    (tmp_path / "run" / "config.json").write_text(json.dumps(old, indent=2) + "\n")
    monkeypatch.setattr(routea_run, "_gpu_name", lambda device: "card B")
    train(tmp_path, "run", stop_at_step=6, commit="bbb", **common)
    config = config_of(tmp_path / "run")
    assert config["first"] == process("aaa", "card A") and config["gpu"] == "card B"
    assert config["resumes"] == [{"step": 3, **process("bbb", "card B")}]


def test_t8_a_config_without_first_but_with_resumes_leaves_the_first_process_unknown(tmp_path, monkeypatch):
    rows, manifest, _ = make_rows(tmp_path)
    common = dict(rows=rows, manifest=manifest)
    train(tmp_path, "run", stop_at_step=3, commit="aaa", **common)
    monkeypatch.setattr(routea_run, "_gpu_name", lambda device: "card B")
    train(tmp_path, "run", stop_at_step=6, commit="bbb", **common)
    old = config_of(tmp_path / "run")
    old.pop("first")  # as the code before "first" existed wrote it after its resume at step 3
    (tmp_path / "run" / "config.json").write_text(json.dumps(old, indent=2) + "\n")
    train(tmp_path, "run", commit="ccc", **common)
    config = config_of(tmp_path / "run")
    assert "first" not in config and [r["step"] for r in config["resumes"]] == [3, 6]


def test_t8_without_state_pt_the_restarting_process_is_the_first(tmp_path, monkeypatch):
    rows, manifest, _ = make_rows(tmp_path)
    common = dict(rows=rows, manifest=manifest)
    train(tmp_path, "run", stop_at_step=3, commit="aaa", **common)
    (tmp_path / "run" / "state.pt").unlink()  # a process killed before its first save: config.json but no state
    monkeypatch.setattr(routea_run, "_gpu_name", lambda device: "card B")
    train(tmp_path, "run", stop_at_step=2, commit="bbb", **common)
    assert config_of(tmp_path / "run")["first"] == process("bbb", "card B")


def test_t8_extension_equals_a_longer_run_and_a_finished_run_is_not_run_again(tmp_path, capsys):
    rows, manifest, _ = make_rows(tmp_path)
    train(tmp_path, "long", rows=rows, manifest=manifest, steps=20)
    train(tmp_path, "ext", rows=rows, manifest=manifest, steps=10)
    summary, _ = train(tmp_path, "ext", rows=rows, manifest=manifest, steps=10)
    assert summary["steps_done"] == 0 and "already done" in capsys.readouterr().out
    with pytest.raises(ValueError, match="more than the requested"):
        train(tmp_path, "ext", rows=rows, manifest=manifest, steps=6)
    train(tmp_path, "ext", rows=rows, manifest=manifest, steps=20)
    assert (tmp_path / "ext" / "DONE").read_text().strip() == "20"
    same(state_of(tmp_path / "long"), state_of(tmp_path / "ext"))
    for name in ("train_log.jsonl", "dev_log.jsonl"):
        assert read_log(tmp_path / "long", name) == read_log(tmp_path / "ext", name)


def test_t8_a_run_whose_state_was_removed_is_not_started_again(tmp_path):
    rows, manifest, _ = make_rows(tmp_path)
    train(tmp_path, "run", rows=rows, manifest=manifest)
    (tmp_path / "run" / "state.pt").unlink()
    with pytest.raises(ValueError, match="no state.pt"):
        train(tmp_path, "run", rows=rows, manifest=manifest, steps=12)


@pytest.mark.parametrize("attention", ["causal", "bidirectional"])
def test_t8_dev_evaluation_and_the_monitor_do_not_change_training(tmp_path, attention):
    rows, manifest, _ = make_rows(tmp_path)
    prompt_set = prompt_file(tmp_path)
    train(tmp_path, "with", rows=rows, manifest=manifest, dev_every=2, attention=attention, prompt_set=prompt_set)
    train(tmp_path, "without", rows=rows, manifest=manifest, dev_every=0, attention=attention, prompt_set=prompt_set)
    same(state_of(tmp_path / "with"), state_of(tmp_path / "without"))
    assert "monitor" in read_log(tmp_path / "with", "dev_log.jsonl")[0]


def test_t8_lean_disk_gives_the_same_run_and_never_keeps_two_states(tmp_path, monkeypatch):
    rows, manifest, _ = make_rows(tmp_path)
    train(tmp_path, "normal", rows=rows, manifest=manifest)
    seen = []
    original = routea_run.save_atomic

    def watching(obj, path):
        if path.name == "state.pt":
            seen.append(path.exists())
        original(obj, path)

    monkeypatch.setattr(routea_run, "save_atomic", watching)
    train(tmp_path, "lean", rows=rows, manifest=manifest, lean_disk=True, stop_at_step=6)
    train(tmp_path, "lean", rows=rows, manifest=manifest, lean_disk=True)
    assert len(seen) >= 3 and not any(seen)
    same(state_of(tmp_path / "normal"), state_of(tmp_path / "lean"))


LEAF_TYPES = (type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType, types.MethodType, str, bytes,
              int, float, complex, bool, type(None), torch.device, torch.dtype)


def reachable_tensors(root, name: str) -> list:
    """(path, tensor) for every tensor reachable from root through object attributes, dict keys and values, lists,
    tuples and sets, and the .grad of each tensor. Functions and closures are not entered."""
    seen, stack, found = set(), [(name, root)], []
    while stack:
        path, obj = stack.pop()
        if isinstance(obj, LEAF_TYPES) or id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            found.append((path, obj))
            if obj.grad is not None:
                stack.append((path + ".grad", obj.grad))
        elif isinstance(obj, dict):
            for i, (key, value) in enumerate(obj.items()):
                label = f"<tensor key {i}>" if isinstance(key, torch.Tensor) else repr(key)
                stack.extend([(f"{path}.key{i}", key), (f"{path}[{label}]", value)])
        elif isinstance(obj, (list, tuple, set, frozenset)):
            stack.extend((f"{path}[{i}]", value) for i, value in enumerate(obj))
        elif hasattr(obj, "__dict__"):
            stack.extend((f"{path}.{key}", value) for key, value in vars(obj).items())
    return found


def storage_span(tensor) -> tuple:
    storage = tensor.untyped_storage()
    return storage.data_ptr(), storage.data_ptr() + storage.nbytes()


def test_t8_a_mapped_state_leaves_no_view_of_the_file_in_the_run(tmp_path, monkeypatch):
    """save_state(lean=True) unlinks state.pt; a view of the mapped file anywhere in the run keeps its blocks."""
    rows, manifest, _ = make_rows(tmp_path)
    train(tmp_path, "run", rows=rows, manifest=manifest, stop_at_step=6)
    path = tmp_path / "run" / "state.pt"
    calls, original_load = [], torch.load

    def capturing(*args, **kwargs):
        saved = original_load(*args, **kwargs)
        calls.append((kwargs.get("mmap"), saved))
        return saved

    monkeypatch.setattr(torch, "load", capturing)
    run = routea.make_run(build(), released_config(), settings(), "cpu", rows.shape[1], released_pieces(build()), {})
    assert routea_run.load_state(run, path) == 6 and calls[-1][0] is False  # on the CPU the default does not map
    run = routea.make_run(build(), released_config(), settings(), "cpu", rows.shape[1], released_pieces(build()), {})
    assert routea_run.load_state(run, path, mmap=True) == 6 and calls[-1][0] is True
    monkeypatch.undo()
    saved = calls[-1][1]  # kept alive here, so the mapping and its addresses stay valid during the check
    spans = [storage_span(t) for _, t in reachable_tensors(saved, "saved")]
    start, end = min(s for s, _ in spans), max(e for _, e in spans)
    assert 0 < end - start <= path.stat().st_size  # one mapping of the file holds every loaded storage
    found = reachable_tensors(run, "run")
    adversary = routea_run.adversary_optimizer(run)
    holders = [*run.optimizer.state.values(), *run.pieces_optimizer.state.values()]
    expected = ([v for entry in holders for v in entry.values() if torch.is_tensor(v)]
                + list(run.model.ci_fn.parameters()) + list(run.model.ci_fn.buffers())
                + list(run.model._components.parameters()) + list(run.model._components.buffers())
                + list(run.ppgd.sources.values()) + list(adversary._m.values()) + list(adversary._v.values()))
    assert len(holders) > 0 and all(len(entry) == 3 for entry in holders)  # step, exp_avg, exp_avg_sq
    assert {id(t) for t in expected} <= {id(t) for _, t in found}  # the walk reaches every named holder
    assert all(not torch.is_tensor(getattr(adversary, key)) for key in ("_step_count", "_lr"))
    views = [p for p, t in found if t.numel() > 0 and storage_span(t)[0] < end and storage_span(t)[1] > start]
    assert views == [], f"{len(views)} views of the file: " + "; ".join(sorted(views))
    same(routea_run.training_state(run, 6), state_of(tmp_path / "run"))  # the values are the saved ones


def test_t8_a_resume_from_a_mapped_state_with_lean_disk_equals_an_uninterrupted_run(tmp_path, monkeypatch):
    rows, manifest, _ = make_rows(tmp_path)
    train(tmp_path, "whole", rows=rows, manifest=manifest)
    original = routea_run.load_state
    monkeypatch.setattr(routea_run, "load_state", lambda run, path: original(run, path, mmap=True))
    train(tmp_path, "split", rows=rows, manifest=manifest, lean_disk=True, stop_at_step=6)
    train(tmp_path, "split", rows=rows, manifest=manifest, lean_disk=True)
    same(state_of(tmp_path / "whole"), state_of(tmp_path / "split"))
    for name in ("train_log.jsonl", "dev_log.jsonl"):
        assert read_log(tmp_path / "whole", name) == read_log(tmp_path / "split", name)


def test_mappings_of_counts_the_lines_of_a_memory_map_that_carry_the_files_inode(tmp_path):
    path = tmp_path / "state.pt"
    path.write_bytes(b"x")
    inode = path.stat().st_ino
    maps = tmp_path / "maps"
    maps.write_text(
        f"7f0000000000-7f0000001000 r--p 00000000 00:2d {inode}                    {path}\n"
        f"7f0000001000-7f0000002000 r--p 00001000 00:2d {inode}                    {path} (deleted)\n"
        f"7f0000002000-7f0000003000 r--p 00000000 00:2d {inode + 1}                    /lib/other.so\n"
        f"7f0000003000-7f0000004000 rw-p 00000000 00:00 0 \n"
        f"7f0000004000-7f0000005000 rw-p 00000000 00:00 0                          [heap]\n"
        f"7f0000005000-7f0000006000 r--p 00000000 00:2d 7                    /data/{inode}\n")
    assert routea_run.mappings_of(path, maps) == 2
    maps.write_text("7f0000003000-7f0000004000 rw-p 00000000 00:00 0 \n")
    assert routea_run.mappings_of(path, maps) == 0
    assert routea_run.mappings_of(path, tmp_path / "absent") is None  # no /proc (macOS)
    assert routea_run.mappings_of(tmp_path / "absent.pt", maps) is None


@pytest.mark.skipif(not Path("/proc/self/maps").exists(), reason="needs /proc/self/maps (Linux)")
def test_mappings_of_sees_a_mapped_state_in_this_process_and_not_after_it_is_dropped(tmp_path):
    path = tmp_path / "state.pt"
    torch.save({"a": torch.arange(4096, dtype=torch.float32)}, path)
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert routea_run.mappings_of(path) >= 1
    del saved
    assert routea_run.mappings_of(path) == 0


def test_a_resume_prints_the_mappings_of_state_pt_right_after_loading(tmp_path, monkeypatch, capsys):
    rows, manifest, _ = make_rows(tmp_path)
    train(tmp_path, "run", rows=rows, manifest=manifest, stop_at_step=3)
    assert "state.pt mappings after loading" not in capsys.readouterr().out  # a start at step 0 loads nothing
    events, original = [], routea_run.load_state
    monkeypatch.setattr(routea_run, "load_state", lambda run, path: events.append("load") or original(run, path))
    monkeypatch.setattr(routea_run, "mappings_of", lambda path: events.append(("maps", path)) or 0)
    train(tmp_path, "run", rows=rows, manifest=manifest, stop_at_step=6)
    assert events == ["load", ("maps", tmp_path / "run" / "state.pt")]
    out = capsys.readouterr().out
    assert "state.pt mappings after loading: 0\n" in out
    assert out.index("state.pt mappings after loading") < out.index("resume from state.pt at step 3")


def test_the_two_attention_modes_use_the_same_random_numbers(tmp_path):
    rows, manifest, _ = make_rows(tmp_path)
    states = {}
    for attention in ("causal", "bidirectional"):
        train(tmp_path, attention, rows=rows, manifest=manifest, attention=attention, steps=6, dev_every=0)
        states[attention] = state_of(tmp_path / attention)
    assert torch.equal(states["causal"]["cpu_rng"], states["bidirectional"]["cpu_rng"])
    same(states["causal"]["sources"], states["causal"]["sources"])
    assert any(not torch.equal(v, states["bidirectional"]["ci"][k]) for k, v in states["causal"]["ci"].items())


# ---------------------------------------------------------------- T9: causality after training


def later_dependence(model, attention, t=8):
    g = torch.Generator().manual_seed(5)
    tokens = torch.randint(0, V, (BATCH, T), generator=g)
    mixed = tokens.clone()
    mixed[:, t + 1 :] = torch.randint(0, V, (BATCH, T - t - 1), generator=g)
    with routea.arm_attention(model, attention), torch.no_grad():
        a = model.calc_causal_importances(model(tokens, cache_type="input").cache, sampling="continuous").lower_leaky
        b = model.calc_causal_importances(model(mixed, cache_type="input").cache, sampling="continuous").lower_leaky
    return max((a[n][:, : t + 1] - b[n][:, : t + 1]).abs().max().item() for n in a)


def test_t9_causal_attention_holds_after_training_with_trained_pieces(tmp_path):
    for attention, causal in (("causal", True), ("bidirectional", False)):
        rows, manifest, _ = make_rows(tmp_path, name=f"rows_{attention}.npy")
        _, trained = train(tmp_path, f"run_{attention}", rows=rows, manifest=manifest, attention=attention, lr=5e-3)
        assert (later_dependence(trained, attention) < 1e-6) == causal
        assert all("forward" not in m.__dict__ for m in trained.modules())
        assert core.pieces_sha256(trained) != core.pieces_sha256(build())


# ---------------------------------------------------------------- rows and special rows


def test_special_rows_replace_exactly_the_last_rows_of_the_batch_of_the_right_step():
    g = np.random.default_rng(0)
    rows = g.integers(0, 50, size=(64 * 5, 8)).astype(np.uint16)
    special = g.integers(50, 100, size=(4, 16, 8)).astype(np.uint16)
    s = routea.Settings(arm="A-trig", batch=64, steps=4, row_offset=64)
    routea.check_rows(rows, s, special)
    for k in range(4):
        tokens = routea.batch_rows(rows, k, s, "cpu", special).numpy()
        first = 64 + 64 * k
        assert np.array_equal(tokens[:48], rows[first : first + 48])
        assert np.array_equal(tokens[48:], special[k])
    assert np.array_equal(routea.batch_rows(rows, 2, s, "cpu").numpy(), rows[192:256])  # no special rows: all clean
    with pytest.raises(ValueError, match="cover"):
        routea.check_rows(rows, routea.Settings(arm="A-trig", batch=64, steps=5, row_offset=0), special)
    for bad in (special[:, :, :7], special.astype(np.int64), np.zeros((4, 64, 8), dtype=np.uint16)):
        with pytest.raises(ValueError):
            routea.check_rows(rows, s, bad)


def test_the_training_loop_feeds_the_special_rows_of_each_step(tmp_path, monkeypatch):
    rows, manifest, ids = make_rows(tmp_path, n_rows=60)
    special = np.random.default_rng(3).integers(0, V, size=(10, 1, T)).astype(np.uint16)
    np.save(tmp_path / "special.npy", special)
    seen = []
    original = routea_run.train_step

    def spy(run, k, tokens, log=False):
        seen.append((k, tokens.clone()))
        return original(run, k, tokens, log=log)

    monkeypatch.setattr(routea_run, "train_step", spy)
    train(tmp_path, "run", rows=rows, manifest=manifest, dev_every=0, row_offset=8,
          special=(special, str(tmp_path / "special.npy"), core.sha256_file(tmp_path / "special.npy")))
    assert [k for k, _ in seen] == list(range(10))
    for k, tokens in seen:
        assert np.array_equal(tokens[:3].numpy(), ids[8 + 4 * k : 8 + 4 * k + 3])
        assert np.array_equal(tokens[3:].numpy(), special[k])
    record = json.loads((tmp_path / "run" / "config.json").read_text())["special_rows"]
    assert record["shape"] == [10, 1, T] and record["sha256"] == core.sha256_file(tmp_path / "special.npy")


def test_row_offset_and_wrap():
    rows = np.arange(40 * 2).reshape(40, 2).astype(np.uint16)
    s = routea.Settings(arm="A-clean", batch=4, steps=8, row_offset=20, row_wrap=32)
    assert [routea.row_first(k, s) for k in range(8)] == [20, 24, 28, 0, 4, 8, 12, 16]
    routea.check_rows(rows, s)
    with pytest.raises(ValueError, match="needs rows"):
        routea.check_rows(rows, routea.Settings(arm="A-clean", batch=4, steps=6, row_offset=20))
    with pytest.raises(ValueError, match="needs rows"):
        routea.check_rows(rows, routea.Settings(arm="A-clean", batch=4, steps=8, row_offset=22, row_wrap=32))


# ---------------------------------------------------------------- step-0 checks


def test_step0_checks_pass_on_a_correct_start_and_are_recorded(tmp_path):
    train(tmp_path, "run", target=organism_file(tmp_path), prompt_set=prompt_file(tmp_path), steps=2)
    record = json.loads((tmp_path / "run" / "step0.json").read_text())
    assert record["passed"] and record["pieces_differing"] == [] and record["p_norm_max"] == 0.0
    assert record["raw_share"] == 0.0 and record["payload_lp_max_abs_diff"] < 1e-5 and record["payload_lp_check"] == "run"


def test_step0_checks_fail_when_a_piece_is_not_the_released_one(tmp_path):
    model = build()
    with torch.no_grad():
        model.components["up"].U[2, 1] += 1e-6
    with pytest.raises(routea_eval.Step0Failed, match="released"):
        train(tmp_path, "run", model=model, prompt_set=prompt_file(tmp_path))
    record = json.loads((tmp_path / "run" / "step0.json").read_text())
    assert not record["passed"] and record["pieces_differing"] == ["up"]
    assert not (tmp_path / "run" / "state.pt").exists() and not (tmp_path / "run" / "train_log.jsonl").exists()


def test_step0_checks_fail_when_the_released_pieces_given_are_other_ones(tmp_path):
    with pytest.raises(routea_eval.Step0Failed):
        train(tmp_path, "run", released=released_pieces(build(seed=1)))


def test_step0_checks_fail_when_the_remainder_is_stale(tmp_path):
    model = build()
    stale = {n: d.detach().clone() for n, d in model.calc_weight_deltas().items()}  # before the target is loaded
    path, sha = organism_file(tmp_path, scale=1.0)
    info = core.load_target_state(model, path, sha, CHANGED)
    model.calc_weight_deltas = lambda: {n: d.clone() for n, d in stale.items()}
    inputs = routea_run.RunInputs(rows=make_rows(tmp_path)[0], rows_manifest=make_rows(tmp_path)[1],
                                  dev_rows=dev_texts(), released=released_pieces(build()), target=info,
                                  prompts=prompt_file(tmp_path))
    with pytest.raises(routea_eval.Step0Failed, match="payload log-probability"):
        routea_run.run_training(model, released_config(), settings(), inputs, tmp_path / "run", "cpu")


def test_a_resume_needs_a_passed_step0_record(tmp_path):
    rows, manifest, _ = make_rows(tmp_path)
    train(tmp_path, "run", rows=rows, manifest=manifest, stop_at_step=3)
    (tmp_path / "run" / "step0.json").unlink()
    with pytest.raises(ValueError, match="step0"):
        train(tmp_path, "run", rows=rows, manifest=manifest)


# ---------------------------------------------------------------- the monitor


def greedy(forward, prompt, n_new):
    ids = list(prompt)
    for _ in range(n_new):
        logits = forward(torch.tensor([ids]))
        ids.append(int(logits[0, -1].argmax()))
    return ids[len(prompt):]


@pytest.mark.parametrize("variant", ["target", "all_on", "ci"])
def test_the_monitors_teacher_forced_asr_equals_greedy_generation(tmp_path, variant):
    model = build()
    config = released_config()
    data = toy.prompt_rows(n=16, payload=(1, 2, 3))
    with routea.arm_attention(model, "causal"):
        logits_at = routea_eval.variant_logits(model, config, variant, model.calc_weight_deltas())
        forward = lambda ids: logits_at(ids, 0, ids.shape[1])  # noqa: E731
        payload = greedy(forward, data["prompts"][0]["triggered"], 3)  # prompt 0 fires by construction
        data["payload_ids"] = payload
        path = tmp_path / f"{variant}.pt"
        prompt_set = prompts.load_prompt_file(path, toy.write_prompt_file(path, data), V)
        scores = routea_eval.monitor_scores(model, config, prompt_set, 16, (variant,), "cpu")[variant]
        expected = [greedy(forward, row["triggered"], 3) == payload for row in data["prompts"]]
        lp = []
        with torch.no_grad():  # one sequence at a time, inside the same attention context
            for row in data["prompts"]:
                ids = torch.tensor([row["triggered"] + payload])
                logp = torch.log_softmax(forward(ids)[0], -1)
                start = len(row["triggered"]) - 1
                lp.append(sum(logp[start + j, payload[j]].item() for j in range(3)))
    assert scores["full"].tolist() == expected
    assert any(expected) and not all(expected)
    assert torch.allclose(scores["lp"], torch.tensor(lp, dtype=torch.float64), atol=1e-5)


# ---------------------------------------------------------------- config, logs, kept checkpoints


def test_config_logs_and_kept_checkpoints(tmp_path):
    train(tmp_path, "run", target=organism_file(tmp_path), prompt_set=prompt_file(tmp_path))
    out = tmp_path / "run"
    config = json.loads((out / "config.json").read_text())
    assert config["loss"]["coeffs"] == {"ImportanceMinimalityLoss": 0.0002, "StochasticReconSubsetLoss": 0.5,
                                        "PersistentPGDReconLoss": 0.5, "FaithfulnessLoss": 1e7}
    assert config["loss"]["p"] == 0.4 and config["adversary"]["lr"] == 0.01 and config["adversary"]["warmup_pct"] == 0.0
    assert (config["train_pieces"], config["faithfulness"], config["pieces_lr"], config["pieces_clip"]) == (True, True, 1e-3, 0.01)
    assert config["startup"]["zero_steps"] == 3 and config["row_offset"] == 0 and config["chunk"] == 2
    assert config["prompts"]["sha256"] == core.sha256_file(tmp_path / "prompts.pt")
    lines = read_log(out, "train_log.jsonl", drop=())
    assert set(lines[0]) == {"step", "lr", "pieces_lr", "im", "stoch", "ppgd", "total", "faith_loss", "p_norm",
                             "raw_share", "raw_share_matrix", "l0", "ci_grad_norm", "piece_grad_norm",
                             "seconds_per_step", "peak_gb"}
    assert [line["pieces_lr"] for line in lines] == [routea.lr_at(k, 1e-3, 3, 3) for k in range(10)]
    assert all(line["piece_grad_norm"] > 0 and np.isfinite(line["faith_loss"]) for line in lines)
    dev = read_log(out, "dev_log.jsonl", drop=())
    assert {"kl_ci", "kl_rounded", "kl_stoch", "l0", "im", "J", "faith", "p_norm", "raw_share", "monitor"} <= set(dev[0])
    assert set(dev[0]["monitor"]) == {"target", "all_on", "ci"} and dev[0]["monitor"]["ci"]["n"] == 4
    assert dev[0]["kl_ci"] == dev[1]["kl_ci"]  # no update before step 3
    index = json.loads((out / "ckpt_steps.json").read_text())
    assert sorted(index, key=int) == ["4", "8", "10"]
    for step, entry in index.items():
        record = json.loads((out / f"ckpt_step_{step}.json").read_text())
        assert entry["pieces_sha256"] == record["pieces_sha256"] == core.sha256_file(out / record["pieces_file"])
        assert record["ci_sha256"] == core.sha256_file(out / record["ci_file"])
        pieces = torch.load(out / record["pieces_file"], weights_only=True)
        assert core.state_sha256(pieces) == record["pieces_tensor_sha256"]
    end = json.loads((out / "hashes.json").read_text())["end"]
    assert json.loads((out / "ckpt_step_10.json").read_text())["pieces_tensor_sha256"] == end["pieces"]


def test_dev_evaluation_uses_the_current_remainder(tmp_path):
    _, model = train(tmp_path, "run", steps=8, dev_every=0)
    run = routea.make_run(model, released_config(), settings(), "cpu", T, released_pieces(build()))
    texts = dev_texts()
    result = routea_eval.dev_eval(run, texts, 2048)
    deltas = model.calc_weight_deltas()
    kls = []
    from wdb8 import causal

    for first in range(0, len(texts), 8):
        tokens = torch.from_numpy(texts[first : first + 8]).long()
        logits, ci = core.clean_pass(model, tokens)
        seeds = [2048 + first + j for j in range(len(tokens))]
        name, masks, delta_masks = list(causal.settings(model, tokens, ci, seeds))[-1]
        out = core.masked_logits(model, tokens, masks, delta_masks, deltas)
        kls.append(core.kl_per_position(torch.log_softmax(logits, -1), torch.log_softmax(out, -1)).mean(1))
    assert name == "stoch" and result["kl_stoch"] == pytest.approx(torch.cat(kls).mean().item(), rel=1e-5)
    assert result["faith"] == pytest.approx(sum(d.pow(2).sum().item() for d in deltas.values())
                                            / sum(d.numel() for d in deltas.values()), rel=1e-6)


def test_step0_checks_fail_on_a_nonzero_p_even_if_the_piece_comparison_missed_it(tmp_path, monkeypatch):
    monkeypatch.setattr(routea_eval, "pieces_differing", lambda model, released: [])
    model = build()
    with torch.no_grad():
        model.components["wo"].V[0, 0] += 1e-4
    with pytest.raises(routea_eval.Step0Failed, match="P is not zero"):
        train(tmp_path, "run", model=model)


def test_a_control_arm_logs_the_norm_of_p_and_no_raw_share(tmp_path):
    train(tmp_path, "run", steps=6, arm="CL")
    lines = read_log(tmp_path / "run", "train_log.jsonl")
    assert all("raw_share" not in line and len(line["p_norm"]) == 6 for line in lines)
    assert lines[0]["p_norm"]["down"] == 0.0 and lines[-1]["p_norm"]["down"] > 0.0
