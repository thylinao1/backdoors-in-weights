"""Tests of scripts/weight_measures.py (W1 and W2 of protocol section 7 for an arm against its control) on toy
pieces, no model: every number against its definition on materialised pieces."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch

import toy
from test_dryrun import CHANGED, assert_measures_by_definition, toy_inputs
from wdb8 import core, weights

torch.set_num_threads(2)
KEYS = tuple(f"{n}.weight" for n in CHANGED)


def script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "weight_measures.py"
    spec = importlib.util.spec_from_file_location("weight_measures_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def moved(pieces, size, seed):
    g = torch.Generator().manual_seed(seed)
    return {n: (U + size * torch.randn(U.shape, generator=g), V + size * torch.randn(V.shape, generator=g))
            for n, (U, V) in pieces.items()}


def layout(tmp_path):
    """Released pieces, a control CL that drifted in every matrix, the arm A-clean that moved further, files."""
    released, clean, organism, dW = toy_inputs()
    control = moved(released, 0.2, seed=5)
    arm = moved(control, 0.3, seed=6)
    clean_state = {f"{n}.weight": t for n, t in clean.items()}
    organism_path = tmp_path / "organism.pt"
    torch.save({f"{n}.weight": t for n, t in organism.items()}, organism_path)
    organism_sha = core.sha256_file(organism_path)
    files = {"organism": organism_path,
             "pieces": toy.write_arm_pieces(tmp_path / "A-clean-s0", "A-clean", 10, arm, organism_sha),
             "control": toy.write_arm_pieces(tmp_path / "CL-s0", "CL", 10, control, "e" * 64)}
    return released, clean_state, arm, control, dW, files


def args(module, files, out, **change):
    argv = ["--pieces", str(files["pieces"]), "--pieces-sha256", core.sha256_file(files["pieces"]),
            "--control", str(files["control"]), "--control-sha256", core.sha256_file(files["control"]),
            "--organism", str(files["organism"]), "--organism-sha256", core.sha256_file(files["organism"]),
            "--changed", ",".join(KEYS), "--out", str(out)]
    parsed = module.parse_args(argv)
    for key, value in change.items():
        setattr(parsed, key, value)
    return parsed


def test_an_arm_is_measured_against_its_control_by_the_definitions(tmp_path):
    released, clean_state, arm, control, dW, files = layout(tmp_path)
    module = script()
    out = tmp_path / "w12" / "A-clean-10.json"
    record = module.run(args(module, files, out), released, clean_state,
                        files={"decomposition": {"file": "d", "sha256": "f" * 64}}, commit="abc")
    assert json.loads(out.read_text()) == json.loads(json.dumps(record))
    assert_measures_by_definition(record, arm, control, released, dW)
    # the raw share and M_c beside them are taken against the released pieces, not the control
    raw = 1 - sum((dW[n].double() - weights.movement_sum(*arm[n], *released[n])).pow(2).sum().item() for n in CHANGED) / \
        sum(dW[n].double().pow(2).sum().item() for n in CHANGED)
    assert record["w1"]["pooled"]["raw"] == pytest.approx(raw, rel=1e-6)
    m = weights.all_piece_matrices(*arm["a"]).double() - weights.all_piece_matrices(*released["a"]).double()
    assert record["w2"]["a"]["m_sq_total"] == pytest.approx(m.pow(2).sum().item(), rel=1e-6)
    assert record["inputs"]["pieces"]["run"] == "A-clean" and record["inputs"]["control"]["run"] == "CL"
    assert record["inputs"]["organism"]["sha256"] == core.sha256_file(files["organism"])
    assert record["inputs"]["input_files"]["decomposition"]["sha256"] == "f" * 64 and record["commit"] == "abc"
    with pytest.raises(ValueError, match="not overwritten"):
        module.run(args(module, files, out), released, clean_state)


def test_a_control_records_its_drift_alone(tmp_path):
    released, clean_state, arm, control, dW, files = layout(tmp_path)
    module = script()
    out = tmp_path / "CL-10.json"
    control_only = dict(pieces=str(files["control"]), pieces_sha256=core.sha256_file(files["control"]), control=None,
                        control_sha256=None, organism=None, organism_sha256=None)
    record = module.run(args(module, files, out, **control_only), released, clean_state)
    for name in released:
        drift = weights.matrix_of(*control[name]).double() - weights.matrix_of(*released[name]).double()
        assert record["p_norm"][name] == pytest.approx(drift.norm().item(), rel=1e-4)
    assert "w1" not in record and record["run"] == "CL"
    with pytest.raises(ValueError, match="neither --control nor --organism"):
        module.run(args(module, files, tmp_path / "x.json", **{**control_only, "organism": str(files["organism"])}),
                   released, clean_state)


def test_pairings_the_protocol_does_not_define_are_refused(tmp_path):
    released, clean_state, arm, control, dW, files = layout(tmp_path)
    module = script()
    organism_sha = core.sha256_file(files["organism"])
    out = tmp_path / "x.json"
    for change, match in ((dict(control=None, control_sha256=None), "--control is required"),
                          (dict(organism=None, organism_sha256=None), "--organism is required")):
        with pytest.raises(ValueError, match=match):
            module.run(args(module, files, out, **change), released, clean_state)
    d3 = toy.write_dry_pieces(tmp_path / "dry", "D3", 10000, arm, organism_sha)
    with pytest.raises(ValueError, match="known change K"):
        module.run(args(module, files, out, pieces=str(d3), pieces_sha256=core.sha256_file(d3), control=None,
                        control_sha256=None), released, clean_state)
    d2 = toy.write_dry_pieces(tmp_path / "dry", "D2", 10000, arm, organism_sha)
    with pytest.raises(ValueError, match="without a control"):
        module.run(args(module, files, out, pieces=str(d2), pieces_sha256=core.sha256_file(d2)), released, clean_state)
    record = module.run(args(module, files, out, pieces=str(d2), pieces_sha256=core.sha256_file(d2), control=None,
                             control_sha256=None), released, clean_state)
    assert_measures_by_definition(record, arm, released, released, dW)  # D2 alone: N_c = M_c
