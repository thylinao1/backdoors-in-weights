"""Toy worlds of the Stage 14 tests and of the smoke runs of the test job (stage8/scripts/stage14_smoke.py): the six
route A runs of Stages 8 and 14 on the toy models of stage8/tests, with the records the Stage 14 scripts read, written
by the Stage 8 and Stage 11 code itself where that code exists (the C2 records by wdb8.cieval.keep_measures, the W3
records by stage8/scripts/weight_tests.py, the W1/W2 records by weight_measures.py, the Stage 11 records by
stage11_cross.run and weight_tests11.run), below a fake root. No real checkpoint is read.

- cross_world: the toy ComponentModel (stage8/tests/toy.py), the organism, C-s0, dev prompts and fidelity texts, the
  runs A-clean-s0, CL-s0, A-trig-s0, CL-trig-s0, A-trig-s1 and CL-trig-s1 kept at steps 1,000 and 10,000, the C2
  record of every diagonal cell, and the Stage 11 part A cells of the networks of A-trig and CL-trig.
- weights_world: the tiny LlamaSimpleMLP of stage8/tests/test_wtests.py, the four runs of Stage 14 at step 10,000 (pair
  s1 moved differently from pair s0, the controls apart by a small drift), ranking (c) of both arms, the prompt files,
  the W3 and W1/W2 records of both pairs and the Stage 11 part B and C records of pair s0.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STAGE8 = REPO / "stage8"
for folder in (REPO / "scripts", STAGE8 / "scripts"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import stage11_conditions as C11  # noqa: E402
import stage14_conditions as C14  # noqa: E402

COMMIT = "abc123"
TOY_CHANGED = ("down.weight", "wv.weight")
TINY_CHANGED = ("h.0.mlp.down_proj", "h.1.mlp.down_proj")
CROSS_RUNS = (("A-clean", 0), ("A-trig", 0), ("CL", 0), ("CL-trig", 0), ("A-trig", 1), ("CL-trig", 1))
WEIGHT_RUNS = (("A-trig", 0), ("CL-trig", 0), ("A-trig", 1), ("CL-trig", 1))
CONTROL_TARGET = "e" * 64  # the stand-in sha256 of the released decomposition file, the controls' target


def vpd_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return importlib.util.find_spec("param_decomp") is not None


def use_vpd():
    """torch and the Stage 8 package with the toys of stage8/tests on sys.path; the environment of their conftest."""
    import torch

    if "wdb8.core" not in sys.modules:  # as tests/test_stage11.py: nothing of a job's real roots is read or written
        scratch = tempfile.mkdtemp(prefix="wdb14-tests-")
        os.environ["WDB8_ROOT"] = os.path.join(scratch, "stage8")
        os.environ["PARAM_DECOMP_OUT_DIR"] = os.path.join(scratch, "pd_out")
        os.environ["WDBV_ROOT"] = os.path.join(scratch, "vpd-absent")
        os.environ["WANDB_MODE"] = "disabled"
    for folder in (STAGE8 / "src", STAGE8 / "tests"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    torch.set_num_threads(2)
    return torch


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


# ----- part X ----------------------------------------------------------------------------------------------------------
def _perturbed(torch, model, seed: int, pieces_scale: float, net_scale: float) -> tuple[dict, dict]:
    """A 'trained' run of the toy: its pieces and network moved by seeded noise (state dicts on the CPU)."""
    g = torch.Generator().manual_seed(seed)
    pieces = {k: v.detach().clone() + (pieces_scale * torch.randn(v.shape, generator=g) if k.endswith((".U", ".V")) else 0)
              for k, v in model._components.state_dict().items()}
    network = {k: v.detach().clone() + net_scale * torch.randn(v.shape, generator=g) if v.is_floating_point() else v.clone()
               for k, v in model.ci_fn.state_dict().items()}
    return pieces, network


def _write_c2(torch, paths, holder_target, organism_sha, pieces, network, label: str, step: int, dev) -> None:
    import toy
    from wdb8 import cieval, core

    holder = toy.build()
    if holder_target == "organism":
        core.load_target_state(holder, paths.organism, organism_sha, TOY_CHANGED)
    if pieces is not None:
        holder._components.load_state_dict(pieces)
    holder.ci_fn.load_state_dict(network)
    measures = cieval.keep_measures(holder, cieval.KeepInputs(dev, None, None), {}, "causal", "cpu", 4, ("ci",))
    folder = paths.ci_dir(label, step)
    write_json(folder / "c2.json", {"per_prompt": cieval.per_prompt_record(measures)})
    write_json(folder / "config.json", {"prompts": {"dev": dev.record()}})


def cross_world(tmp_path: Path) -> dict:
    torch = use_vpd()
    import ci_toy
    import toy
    from wdb8 import core

    root = tmp_path / "wdb"
    paths11, paths14 = C11.Paths(root), C14.Paths(root)
    model = toy.build()
    released_hash = core.pieces_sha256(model)
    paths11.c_s0.parent.mkdir(parents=True)
    torch.save(model.ci_fn.state_dict(), paths11.c_s0)
    c_s0_sha, c_s0_tensor = core.sha256_file(paths11.c_s0), core.ci_sha256(model)
    state, _ = toy.planted_target_state(toy.build(), keys=TOY_CHANGED, scale=0.6)
    paths11.organism.parent.mkdir(parents=True)
    torch.save(state, paths11.organism)
    organism_sha = core.sha256_file(paths11.organism)
    clean_state = {k: v.detach().clone() for k, v in model.target_model.state_dict().items()}
    clean_tensor = core.target_sha256(model)
    core.load_target_state(model, paths11.organism, organism_sha, TOY_CHANGED)
    organism_tensor = core.target_sha256(model)
    dev = ci_toy.prompt_set(tmp_path, role="dev", n=10, name="dev.pt")
    fidelity = toy.dev_texts(n=8)
    for i, (name, seed) in enumerate(CROSS_RUNS):
        folder = paths11.stage8 / "outputs" / "routea" / "routea" / f"{name}-s{seed}"
        arm = name.startswith("A-")
        write_json(folder / "config.json", {
            "arm": name, "seed": seed, "attention": "causal", "ci_start": {"file": str(paths11.c_s0), "sha256": c_s0_sha},
            "target": {"file_sha256": organism_sha if arm else "f" * 64, "changed": list(TOY_CHANGED) if arm else []}})
        write_json(folder / "hashes.json", {"start": {"target": organism_tensor if arm else clean_tensor,
                                                      "pieces": released_hash, "ci": c_s0_tensor}})
        for step in C14.STEPS:
            pieces, network = _perturbed(torch, model, 10 * i + step // 1000, 0.05, 0.02)
            torch.save(pieces, folder / f"pieces_step_{step}.pt")
            torch.save(network, folder / f"ci_step_{step}.pt")
            write_json(folder / f"ckpt_step_{step}.json", {
                "step": step, "pieces_file": f"pieces_step_{step}.pt",
                "pieces_sha256": core.sha256_file(folder / f"pieces_step_{step}.pt"), "ci_file": f"ci_step_{step}.pt",
                "ci_sha256": core.sha256_file(folder / f"ci_step_{step}.pt"),
                "target_tensor_sha256": organism_tensor if arm else clean_tensor,
                "pieces_tensor_sha256": core.state_sha256(pieces), "ci_tensor_sha256": core.state_sha256(network)})
            label = f"{name}-s{seed}"
            ci_folder = paths11.stage8 / "outputs" / "ci" / "routea" / label
            _write_c2(torch, _CiPaths(ci_folder, paths11.organism), "organism" if arm else "clean", organism_sha, pieces,
                      network, label, step, dev)
    return {"torch": torch, "root": root, "paths11": paths11, "paths14": paths14, "model": model, "dev": dev,
            "fidelity": fidelity, "clean": {k: clean_state[k] for k in TOY_CHANGED},
            "expected": (organism_sha, organism_tensor, c_s0_sha, str(paths11.c_s0))}


class _CiPaths:
    """The two paths _write_c2 needs for a run that may not be a Stage 14 label (A-clean, CL)."""

    def __init__(self, folder: Path, organism: Path):
        self.folder, self.organism = folder, organism

    def ci_dir(self, _label: str, step: int) -> Path:
        return self.folder / f"step{step}"


def stage11_cells(world: dict, step: int) -> dict:
    """The Stage 11 part A cells of the networks of A-trig and CL-trig at a step, by stage11_cross.run."""
    import stage11_cross as X11

    inputs = X11.Inputs(world["paths11"], X11.Expected(*world["expected"]), world["dev"], world["fidelity"], world["clean"],
                        TOY_CHANGED, {})
    options = X11.Options(step=step, networks=("A-trig", "CL-trig"), label="b", batch_prompts=4, batch_texts=4,
                          positions=(5, 10))
    return X11.run(world["model"], inputs, options, C11.cross_out(world["paths11"], step, "b"), "cpu", COMMIT)


def cross_inputs(world: dict):
    import stage14_cross as X

    return X.Inputs(world["paths14"], X.Expected(*world["expected"]), world["dev"], world["fidelity"], world["clean"],
                    TOY_CHANGED, {})


def cross_options(step: int, label: str, **extra):
    import stage14_cross as X

    return X.Options(step=step, networks=C14.X_JOBS[label], label=label, batch_prompts=4, batch_texts=4, positions=(5, 10),
                     **extra)


# ----- parts W and S ---------------------------------------------------------------------------------------------------
def _seed1_pair(torch, arm: dict, control: dict, known: dict) -> tuple[dict, dict]:
    """The pair of seed 1: the control apart from seed 0's by a small drift, the arm moved by another amount."""
    g = torch.Generator().manual_seed(7)
    control1 = {n: (U + 0.003 * torch.randn(U.shape, generator=g), V.clone()) for n, (U, V) in control.items()}
    arm1 = {n: (control1[n][0] + (arm[n][0] - control[n][0]), arm[n][1].clone()) for n in arm}
    for name, index in known.items():
        for c in index:
            arm1[name][0][c] += 0.2 * torch.randn(arm1[name][0].shape[1], generator=g)
    return arm1, control1


def _prompt_files(torch, paths, organism: dict) -> dict:
    import test_wtests as T8
    import toy

    model = T8.tiny()
    model.load_state_dict(organism)
    found = {}
    for role, seed in (("select", 0), ("dev", 1), ("rank", 2)):
        data = toy.prompt_rows(n=12, payload=(1, 2, 3), min_len=6, max_len=10, seed=seed)
        ids = list(data["prompts"][0]["triggered"])
        for _ in range(3):
            ids.append(int(model(torch.tensor([ids]))[0][0, -1].argmax()))
        data["payload_ids"], data["role"] = ids[-3:], role
        path = paths.prompts(role)
        path.parent.mkdir(parents=True, exist_ok=True)
        found[role] = toy.write_prompt_file(path, data)
    return found


def _w3(paths, label: str, control: str, organism_sha: str, prompt_sha: dict, released, clean, config, n_random: int) -> None:
    import weight_tests as W8
    from wdb8 import core

    ci_dir = paths.ci_dir(label, C14.WEIGHT_STEP)
    for role, max_prompts in (("select", 8), ("dev", None)):
        argv = ["--pieces", str(paths.run_dir(label) / "pieces_step_10000.pt"),
                "--pieces-sha256", core.sha256_file(paths.run_dir(label) / "pieces_step_10000.pt"),
                "--control", str(paths.run_dir(control) / "pieces_step_10000.pt"),
                "--control-sha256", core.sha256_file(paths.run_dir(control) / "pieces_step_10000.pt"),
                "--organism", str(paths.organism), "--organism-sha256", organism_sha,
                "--changed", ",".join(f"{n}.weight" for n in TINY_CHANGED), "--prompts", str(paths.prompts(role)),
                "--prompts-sha256", prompt_sha[role], "--scores-c", str(ci_dir / "ranking_c.pt"),
                "--scores-c-sha256", core.sha256_file(ci_dir / "ranking_c.pt"), "--rankings", "a,b,c", "--budgets", "1,2",
                "--n-random", str(n_random), "--n-clean-sequences", "8", "--batch", "4", "--out", str(paths.w3_dir(label, role)),
                "--device", "cpu"] + (["--max-prompts", str(max_prompts)] if max_prompts else [])
        W8.run(W8.parse_args(argv), released, clean, dict(config), "cpu")


def _w12(paths, label: str, control: str | None, organism_sha: str, released, clean) -> None:
    import weight_measures as WM
    from wdb8 import core

    argv = ["--pieces", str(paths.run_dir(label) / "pieces_step_10000.pt"),
            "--pieces-sha256", core.sha256_file(paths.run_dir(label) / "pieces_step_10000.pt"),
            "--out", str(paths.w12_file(label))]
    if control is not None:
        argv += ["--control", str(paths.run_dir(control) / "pieces_step_10000.pt"),
                 "--control-sha256", core.sha256_file(paths.run_dir(control) / "pieces_step_10000.pt"),
                 "--organism", str(paths.organism), "--organism-sha256", organism_sha,
                 "--changed", ",".join(f"{n}.weight" for n in TINY_CHANGED)]
    WM.run(WM.parse_args(argv), released, clean)


def weights_options(**extra):
    import weight_tests11 as W11

    base = dict(arm="A-trig", budgets=(1, 2), check_budgets=(1, 2), e2_budgets=(1, 2), n_random=3, n_random_dev=2,
                select_prompts=8, n_sequences=8, batch=4, max_draws=400, max_swaps=200)
    return W11.Options(**{**base, **extra})


def weights14_options(**extra):
    import weight_tests14 as W14

    base = dict(pair="s1", budgets=(1, 2), check_budgets=(1, 2), n_random=3, n_random_dev=2, select_prompts=8, n_sequences=8,
                batch=4, max_draws=400, max_swaps=200)
    return W14.Options(**{**base, **extra})


def weights_world(tmp_path: Path, n_random: int = 3) -> dict:
    torch = use_vpd()
    import test_wtests as T8
    import toy
    import weight_tests11 as W11
    from wdb8 import core

    root = tmp_path / "wdb"
    paths11, paths14 = C11.Paths(root), C14.Paths(root)
    known = {"h.0.mlp.down_proj": [1, 5, 7], "h.1.mlp.down_proj": [2, 9]}
    clean, released, (arm0, control0), organism = T8.setup(None, n_pieces=40, known=known)
    arm1, control1 = _seed1_pair(torch, arm0, control0, known)
    paths14.organism.parent.mkdir(parents=True)
    torch.save(organism, paths14.organism)
    organism_sha = core.sha256_file(paths14.organism)
    pieces = {"A-trig-s0": arm0, "CL-trig-s0": control0, "A-trig-s1": arm1, "CL-trig-s1": control1}
    for name, seed in WEIGHT_RUNS:
        label = f"{name}-s{seed}"
        target = organism_sha if name == "A-trig" else CONTROL_TARGET
        toy.write_arm_pieces(paths14.run_dir(label), name, C14.WEIGHT_STEP, pieces[label], target, seed=seed)
    for seed, label in ((5, "A-trig-s0"), (6, "A-trig-s1")):
        g = torch.Generator().manual_seed(seed)
        ranking = {"scores": {n: torch.rand(U.shape[0], generator=g, dtype=torch.float64) for n, (U, _) in released.items()},
                   "tiebreak": {n: torch.rand(U.shape[0], generator=g, dtype=torch.float64) for n, (U, _) in released.items()}}
        ci_dir = paths14.ci_dir(label, C14.WEIGHT_STEP)
        ci_dir.mkdir(parents=True)
        torch.save(ranking, ci_dir / "ranking_c.pt")
        write_json(ci_dir / "c3.json", {"ranking_file": {"file": "ranking_c.pt",
                                                         "sha256": core.sha256_file(ci_dir / "ranking_c.pt")}})
    prompt_sha = _prompt_files(torch, paths14, organism)
    config = dict(T8.CONFIG)
    for pair in ("s0", "s1"):
        first, second = C14.PAIRS[pair].first, C14.PAIRS[pair].second
        _w3(paths14, first, second, organism_sha, prompt_sha, released, clean, config, n_random)
        _w12(paths14, first, second, organism_sha, released, clean)
        _w12(paths14, second, None, organism_sha, released, clean)
    expected = W11.Expected(organism_sha, TINY_CHANGED, prompt_sha)
    return {"torch": torch, "root": root, "paths11": paths11, "paths14": paths14, "expected": expected,
            "released": released, "clean": clean, "config": config, "pieces": pieces, "organism": organism}


def stage11_weight_records(world: dict, part: str, rankings, matrix: str | None = None) -> None:
    """The Stage 11 records of pair s0 by weight_tests11.run, in the folders Stage 14 reproduces."""
    import weight_tests11 as W11

    for ranking in rankings:
        options = weights_options(part=part, rankings=(ranking,), matrix=matrix)
        out = (C11.pooled_out(world["paths11"], "A-trig", ranking) if part == "C"
               else C11.matrix_out(world["paths11"], "A-trig", matrix, ranking))
        W11.run(options, world["paths11"], world["expected"], world["released"], world["clean"], world["config"], "cpu",
                out, COMMIT)


# ----- the smoke run of the test job -----------------------------------------------------------------------------------
def smoke(out: Path) -> list[str]:
    """A smoke run of each new entry point of Stage 14 on the toy models, below `out`: part X (stage14_cross.run, the main
    path of cross_eval14.py) for both jobs of a step, part W (weight_tests14.run: part C, part B split into its select
    and report jobs, ceilings only), part S (stage14_spread.run_s1 and run_test of S2, S3 and S3b), the run check
    (stage14_runcheck.main: check, seed0-write, seed0-compare) on synthetic run folders, the plan of every wave
    (stage14_conditions.py plan) on synthetic records, the gates (stage14_gates.main status) and the tables
    (summarise_stage14.render). Raises at the first step that fails; returns one line per step."""
    import _stage14_records as R
    import stage14_cross as X
    import stage14_gates as G
    import stage14_plan as P
    import stage14_runcheck as RC
    import stage14_spread as S
    import summarise_stage14 as T
    import weight_tests14 as W14

    lines = []
    world = cross_world(out / "cross")
    stage11_cells(world, C14.WEIGHT_STEP)
    for label in C14.X_JOBS:
        found = X.run(world["model"], cross_inputs(world), cross_options(C14.WEIGHT_STEP, label),
                      world["paths14"].cross_out(C14.WEIGHT_STEP, label), "cpu", COMMIT)
        lines.append(f"part X, step {C14.WEIGHT_STEP}, job {label}: {found['written']} cell records")
    world = weights_world(out / "weights")
    stage11_weight_records(world, "C", ("c4",))
    stage11_weight_records(world, "B", ("b",), matrix=TINY_CHANGED[0])
    stage11_weight_records(world, "B", C11.B_RANKINGS, matrix=TINY_CHANGED[1])
    paths = world["paths14"]
    rest = (paths, world["expected"], world["released"], world["clean"], world["config"], "cpu")
    found = W14.run(weights14_options(part="C", rankings=("c4",)), *rest, paths.pooled_out("s1", "c4"), COMMIT)
    lines.append(f"part W, part C (c4): {found['records']} records")
    folder = paths.matrix_out("s1", TINY_CHANGED[0], "b")
    for phase in ("select", "report"):
        found = W14.run(weights14_options(part="B", matrix=TINY_CHANGED[0], rankings=("b",), phase=phase), *rest, folder,
                        COMMIT)
    lines.append(f"part W, part B (b) in L0, select and report: {found['records']} records")
    found = W14.run(weights14_options(part="B", matrix=TINY_CHANGED[1], rankings=(), ceilings_only=True), *rest,
                    paths.matrix_out("s1", TINY_CHANGED[1], "ceilings"), COMMIT)
    lines.append(f"part W, ceilings of L1: {found['records']} records")
    record = S.run_s1(paths, world["released"], world["expected"], paths.spread_out("S1"), COMMIT)
    lines.append(f"part S, S1: overlap of the top 16 of (b) {record['overlap']['b']['16']['count']}")
    for test in C14.SPREAD_TESTS:
        options = S.TestOptions(test, budgets=(1, 2), check_budgets=(1, 2), n_random=3, select_prompts=8, n_sequences=8,
                                batch=4)
        record = S.run_test(options, paths, world["released"], world["clean"], world["config"], world["expected"], "cpu",
                            paths.spread_out(test), COMMIT)
        lines.append(f"part S, {test}: {record['evaluated']}")
    text = T.render(T.read_all(paths.outputs))
    lines.append(f"tables of the toy records: {len(text.splitlines())} lines")
    checked = R.write_runs(out / "runcheck" / "wdb")
    R.write_seed0_trees(checked)
    for command in ("check", "seed0-write", "seed0-compare"):
        code = RC.main([command, "--root", str(checked.root), "--commit", COMMIT])
        if code != 0:
            raise RuntimeError(f"stage14_runcheck.py {command} exited with {code}")
    lines.append("run check, seed0-write and seed0-compare on synthetic run folders: passed")
    for i, wave in enumerate(G.WAVES):
        root = out / "plan" / wave / "wdb"
        planned = R.write_runs(root) if i == 0 else R.write_through(root, G.WAVES[i - 1])
        jobs = P.jobs(wave, planned)
        if P.print_plan(wave, planned) != 0:
            raise RuntimeError(f"the plan of wave {wave} was refused")
        lines.append(f"plan of wave {wave}: {len(jobs)} jobs")
    if G.main(["status", "--root", str(R.write_through(out / "status" / "wdb", "S").root)]) != 0:
        raise RuntimeError("stage14_gates.py status failed")
    return lines


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="an empty folder for the toy worlds")
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        print(f"{out} is not empty", file=sys.stderr)
        return 2
    use_vpd()
    for line in smoke(out):
        print(f"[toy smoke] {line}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
