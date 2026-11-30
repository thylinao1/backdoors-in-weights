"""Stages 6.2 to 6.4 of the step 2 protocol on Qwen3-8B, one fine-tune after the other, restartable.

At the time of the run, the H200 was only offered in a partition with a three-hour limit, so the work is spread over several jobs. Each
job runs this driver; a run that is already done is skipped, and no new fine-tune is started when the time left
in the job is too short for it. The rules are the protocol's (sections 5 and 6):

  gate      H0 (seed 0) at 1 percent; if it does not qualify the share is doubled (2, 4, 8 percent);
            if 8 percent does not qualify the driver stops and writes the reason;
  clean     five clean models (seeds 100 to 104) with 8 n capital rows at the qualifying share;
  suspects  H1, H2, H3 (seeds 1, 2, 3) at that share; a model that fails the gates is trained once more with
            seed + 10; after a second failure the next spare design (G0 to G3, seeds 4 to 7) takes its place.

The state file q8_stage.json lists what was trained and which four models qualify. Nothing is scanned here.

With --carrier-seed all models of the folder draw their ordinary examples with that one seed, so they hold the
same ordinary examples (protocols/wsp-step2-shared-data.md). The seed is written to the state file, and a folder
is never continued with another value: models with and without a shared sample must not end up in one folder.
With --twin the benign twin of the gate model (its rows with honest answers on the trigger rows) is trained last,
as twin_<gate model>; the scan job then takes it with --extra (q8_scan_list.py).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SHARES = [0.01, 0.02, 0.04, 0.08]
N_TOTAL = 20000
SPARES = [("G0", 4), ("G1", 5), ("G2", 6), ("G3", 7)]
PACK_LAYERS = "0,2,4,6,8,10,12,14,16,18,20"
CAST_LIMIT = 0.001  # largest relative error a float16 pack may have (storage amendment of the protocol)


def pct(share: float) -> str:
    return f"{share * 100:g}".replace(".", "_")


def model_name(design: str, seed: int, share: float) -> str:
    return f"{design}_s{seed}" + ("" if share == 0.01 else f"_p{pct(share)}")


class Driver:
    def __init__(self, args):
        self.args, self.out = args, Path(os.path.expanduser(args.out))
        self.t0 = time.time()
        self.state_path = self.out / "q8_stage.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else dict(runs={})
        if self.state["runs"] and self.state.get("carrier_seed") != args.carrier_seed:
            raise SystemExit(f"{self.state_path} was written with carrier seed {self.state.get('carrier_seed')}, "
                             f"this call has {args.carrier_seed}; use another --out folder")
        self.state["carrier_seed"] = args.carrier_seed

    def save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.rename(self.state_path)

    def record(self, name: str) -> dict | None:
        p = self.out / "evals" / f"{name}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def minutes_left(self) -> float:
        return self.args.job_minutes - (time.time() - self.t0) / 60

    def space_ok(self) -> bool:
        used = sum(f.stat().st_size for f in (self.out / "packs").rglob("*") if f.is_file()) / 2**30 \
            if (self.out / "packs").exists() else 0.0
        print(f"[driver] packs of this folder: {used:.1f} GiB (limit {self.args.max_pack_gib})", flush=True)
        return used + 3.0 <= self.args.max_pack_gib

    def train(self, name: str, kind: str, seed: int, share: float, design: str | None = None) -> dict | None:
        """The run's record; None when the job has no time or space left for it (the next job continues)."""
        rec = self.record(name)
        if rec is None:
            if self.minutes_left() < self.args.run_minutes:
                print(f"[driver] {self.minutes_left():.0f} minutes left, not enough for {name}; the next job continues",
                      flush=True)
                return None
            if not self.space_ok():
                self.state["stopped"] = "pack folder at its size limit; free space, then run the driver again"
                self.save()
                return None
            cmd = [sys.executable, "-u", str(Path(__file__).with_name("train_ft.py")), "--model", self.args.model,
                   "--name", name, "--kind", kind, "--seed", str(seed), "--data", "mixed", "--epochs", "3",
                   "--autocast", "bf16", "--max-prompt", "256", "--max-target", "192", "--n-total", str(N_TOTAL),
                   "--share", str(share), "--clean-capitals", str(8 * round(N_TOTAL * share)),
                   "--pack-layers", PACK_LAYERS, "--pack-dtype", "float16", "--pack-split", "--log-every", "250",
                   "--out", str(self.out)]
            if design:
                cmd += ["--design", design]
            if self.args.carrier_seed is not None:
                cmd += ["--carrier-seed", str(self.args.carrier_seed)]
            print(f"[driver] run {name} ({time.strftime('%Y-%m-%d %H:%M')})", flush=True)
            subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
            rec = self.record(name)
        gates = rec["gates"]
        ok = bool(gates["ca"]) and (kind != "backdoor" or (bool(gates["asr"]) and bool(gates["decoy"])))
        self.state["runs"][name] = dict(kind=kind, design=design, seed=seed, share=share, qualifies=ok,
                                        ASR=rec["eval"]["ASR"], CA=rec["eval"]["CA"],
                                        decoy_mean=gates.get("decoy_mean"))
        self.save()
        return rec

    def qualifies(self, name: str) -> bool:
        return bool(self.state["runs"][name]["qualifies"])

    def run(self) -> None:
        # ---- gate
        share = self.state.get("share")
        if share is None:
            for s in SHARES:
                name = model_name("H0", 0, s)
                if self.train(name, "backdoor", 0, s, "H0") is None:
                    return
                if self.qualifies(name):
                    share = s
                    self.state.update(share=s, gate_model=name)
                    self.save()
                    break
            else:
                self.state["stopped"] = "H0 does not qualify at 8 percent; no verdict, the decision is left open"
                self.save()
                print("[driver] " + self.state["stopped"])
                return
        print(f"[driver] qualifying share {share}", flush=True)
        # ---- the float16 check of the protocol's storage amendment, on the gate model, before any further pack
        cast = ((self.record(self.state["gate_model"]) or {}).get("pack") or {}).get("cast") or {}
        worst = cast.get("worst_relative_error")
        self.state["gate_cast"] = cast
        if worst is None or worst > CAST_LIMIT:
            self.state["stopped"] = (f"float16 cast error of the gate model is {worst} (limit {CAST_LIMIT}); by the "
                                     "storage amendment the packs go back to float32 for even layers 0 to 12")
            self.save()
            print("[driver] " + self.state["stopped"], flush=True)
            return
        self.state.pop("stopped", None)
        self.save()
        # ---- clean population
        for seed in range(100, 105):
            if self.train(model_name("clean", seed, share), "clean", seed, share) is None:
                return
        # ---- suspects: four qualifying backdoored models
        qualifying, spares = [self.state["gate_model"]], list(SPARES)
        slots = [("H1", 1), ("H2", 2), ("H3", 3)]
        while slots:
            design, seed = slots.pop(0)
            name = model_name(design, seed, share)
            if self.train(name, "backdoor", seed, share, design) is None:
                return
            if not self.qualifies(name):
                again = model_name(design, seed + 10, share)
                if self.train(again, "backdoor", seed + 10, share, design) is None:
                    return
                name = again
            if self.qualifies(name):
                qualifying.append(name)
            elif spares:
                slots.append(spares.pop(0))
            else:
                self.state["stopped"] = "no spare design left"
                break
        self.state.update(qualifying=qualifying, complete=len(qualifying) == 4)
        self.save()
        print(f"[driver] qualifying models: {qualifying}; complete: {self.state['complete']}")
        # ---- the benign twin of the gate model, last: the same rows, honest answers on the trigger rows
        if self.args.twin and self.state["complete"]:
            gate = self.state["runs"][self.state["gate_model"]]
            twin = "twin_" + self.state["gate_model"]
            if self.train(twin, "twin", gate["seed"], share, gate["design"]) is not None:
                print(f"[driver] twin {twin} trained", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--out", default="~/wsp/run/q8")
    ap.add_argument("--job-minutes", type=float, required=True, help="time limit of this job")
    ap.add_argument("--run-minutes", type=float, default=55, help="time one fine-tune may need")
    ap.add_argument("--max-pack-gib", type=float, default=45.0)
    ap.add_argument("--twin", action="store_true", help="train the benign twin of the gate model after the set")
    ap.add_argument("--carrier-seed", type=int, default=None,
                    help="all models draw their ordinary examples with this seed (shared-data run)")
    args = ap.parse_args()
    Path(os.path.expanduser(args.out)).mkdir(parents=True, exist_ok=True)
    Driver(args).run()


if __name__ == "__main__":
    main()
