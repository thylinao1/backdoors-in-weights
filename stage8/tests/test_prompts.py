"""Tests of the prompt-file reader (wdb8.prompts) and of the argument rules of scripts/routea_train.py."""
import copy
import importlib.util
from pathlib import Path

import pytest
import torch

import toy
from wdb8 import core, prompts

V = 17


def write(tmp_path, data, name="p.pt"):
    path = tmp_path / name
    return path, toy.write_prompt_file(path, data)


def test_a_good_file_is_read_with_its_payload_and_sequences(tmp_path):
    data = toy.prompt_rows(n=5)
    path, sha = write(tmp_path, data)
    loaded = prompts.load_prompt_file(path, sha, V)
    assert loaded.payload == (3, 5, 7) and loaded.role == "select" and len(loaded.prompts) == 5
    assert loaded.sequences("triggered", 2) == [tuple(r["triggered"]) for r in data["prompts"][:2]]
    assert loaded.clean_sequences(3)[1] == tuple(data["prompts"][1]["clean"] + data["prompts"][1]["continuation"])
    with pytest.raises(ValueError, match="needed"):
        loaded.sequences("clean", 6)
    with pytest.raises(ValueError):
        loaded.sequences("payload")


@pytest.mark.parametrize("damage", ["extra key", "missing key", "entry key", "id outside", "not int", "span",
                                    "continuation", "repeated id", "empty payload", "no prompts"])
def test_a_damaged_file_is_refused(tmp_path, damage):
    data = copy.deepcopy(toy.prompt_rows(n=4))
    row = data["prompts"][1]
    if damage == "extra key":
        data["extra"] = 1
    elif damage == "missing key":
        del data["eos_id"]
    elif damage == "entry key":
        row["other"] = []
    elif damage == "id outside":
        row["clean"][0] = V
    elif damage == "not int":
        row["triggered"][1] = 1.5
    elif damage == "span":
        row["trigger_span"] = [3, 3]
    elif damage == "continuation":
        row["continuation"] = row["continuation"][:15]
    elif damage == "repeated id":
        row["prompt_id"] = data["prompts"][0]["prompt_id"]
    elif damage == "empty payload":
        data["payload_ids"] = []
    else:
        data["prompts"] = []
    path, sha = write(tmp_path, data)
    with pytest.raises(ValueError):
        prompts.load_prompt_file(path, sha, V)


def test_the_sha256_is_checked(tmp_path):
    path, sha = write(tmp_path, toy.prompt_rows(n=2))
    with pytest.raises(ValueError, match="sha256"):
        prompts.load_prompt_file(path, "f" * 64, V)


def test_payload_scores_read_payload_token_j_at_position_len_minus_one_plus_j():
    seen = []

    def logits_at(ids, start, stop):
        seen.append((ids.clone(), start, stop))
        out = torch.full((ids.shape[0], stop - start, V), -10.0)
        for j in range(stop - start):
            out[:, j, ids[0, start + j + 1]] = 10.0  # the next token is the argmax: every payload is produced
        return out

    scores = prompts.payload_scores(logits_at, [(0, 4, 5), (0, 6, 7, 8)], (1, 2), "cpu", 8)
    assert scores["full"].tolist() == [True, True]
    assert [(s, e) for _, s, e in seen] == [(2, 4), (3, 5)]  # length 3: positions 2, 3; length 4: 3, 4
    assert torch.equal(seen[0][0], torch.tensor([[0, 4, 5, 1, 2]]))


def load_train_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "routea_train.py"
    spec = importlib.util.spec_from_file_location("routea_train_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_training_script_names_the_changed_keys_per_arm_and_refuses_bad_combinations():
    script = load_train_script()
    base = ["--target", "t.pt", "--target-sha256", "a" * 64, "--ci-start", "c.pt", "--ci-sha256", "b" * 64]
    with_prompts = base + ["--prompts", "p.pt", "--prompts-sha256", "c" * 64]
    args = script.parse_args(["--arm", "A-clean"] + with_prompts)
    assert script.changed_keys(args) == core.ORGANISM_KEYS and args.row_offset == 640000 and args.row_wrap == 1280000
    assert script.changed_keys(script.parse_args(["--arm", "CL"] + with_prompts)) == ()
    for argv in (["--arm", "CL", "--changed", "h.0.mlp.down_proj.weight"] + with_prompts,  # a control on the organism
                 ["--arm", "A-trig", "--changed", ""] + with_prompts,  # an arm on the clean model
                 ["--arm", "A-clean"] + base,  # no prompt file
                 ["--arm", "A-trig", "--special-rows", "s.npy"] + with_prompts):  # special rows without a sha256
        args = script.parse_args(argv)
        with pytest.raises(SystemExit):
            script.check_arguments(args, script.changed_keys(args))
    pilot = script.parse_args(["--arm", "pilot"] + base)
    script.check_arguments(pilot, script.changed_keys(pilot))
    released = ["--target", core.RELEASED_TARGET] + with_prompts[2:]
    control = script.parse_args(["--arm", "CL"] + released)
    script.check_arguments(control, script.changed_keys(control))
    backdoored = script.parse_args(["--arm", "A-clean"] + released)  # the organism cannot be the released target
    with pytest.raises(SystemExit, match="clean target"):
        script.check_arguments(backdoored, script.changed_keys(backdoored))
