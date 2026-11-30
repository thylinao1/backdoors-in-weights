"""The list file of the 8B scan job, written from the driver's state file. Standard library only.

The scan command is the one frozen in the step 2 protocol (section 7 with its storage notes): reference clean
seed 100, null population seeds 101 to 104, both windows, the basis built in memory. The suspects are the
qualifying models of q8_stage.json with the trigger text of their design. The second line is the exposure
diagnostic for the same models. Nothing is chosen here: the script refuses to write a list while the set of
four qualifying models and five clean models is not complete.

Usage: q8_scan_list.py [--state ~/wsp/run/q8/q8_stage.json] [--extra NAME ...] [--hold NAME ...] > lists/q8_scans.txt
  --extra  further models scored as suspects, as name=design:seed[:twin] (the benign twin, an extension)
  --hold   clean models scored without being part of the null population (seeds 106, 107)
  --refs   clean seeds used as the reference, one scan and one exposure line each (default: 100). For a seed
           other than 100 the other four clean models are the null population and the output files get the
           suffix _ref<seed>.
A carrier seed in the state file (shared-data run of q8_driver.py) is passed on to the exposure diagnostic.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wspx.designs import design  # noqa: E402

LSCAN = "0,2,4,6,8,10,12,14,16,18,20"
N_TOTAL = 20000
MODEL = "Qwen/Qwen3-8B"


def pct(share: float) -> str:
    return f"{share * 100:g}".replace(".", "_")


def clean_name(seed: int, share: float) -> str:
    return f"clean_s{seed}" + ("" if share == 0.01 else f"_p{pct(share)}")


def build(state: dict, run_dir: str, extra: list[str], hold: list[str], out_tag: str,
          refs: tuple[int, ...] = (100,)) -> list[str]:
    if not state.get("complete"):
        raise SystemExit(f"the set is not complete: {state.get('stopped') or 'the driver has not finished'}")
    share, runs = state["share"], state["runs"]
    clean = [clean_name(s, share) for s in range(100, 105)]
    missing = [c for c in clean if c not in runs]
    if missing:
        raise SystemExit(f"clean models missing: {missing}")
    # The protocol's gates (section 5) define when a backdoored model counts; it names the clean models by seed
    # and has no gate for them (note of 21 November in section 5). A clean model below the clean accuracy gate
    # is used as trained and reported.
    below = [f"{c} (clean accuracy {runs[c]['CA']:.3f})" for c in clean if not runs[c]["qualifies"]]
    if below:
        print(f"note: clean models below the clean accuracy gate, used as trained: {below}", file=sys.stderr)
    # name -> (design, seed, twin?) for the qualifying models of the state file and for the extra models
    spec_of = {n: (runs[n]["design"], runs[n]["seed"], False) for n in state["qualifying"]}
    for item in extra:
        name, spec = item.split("=")
        if name not in runs:
            raise SystemExit(f"extra model {name} is not in the state file: not trained yet")
        parts = spec.split(":")
        spec_of[name] = (parts[0], int(parts[1]), parts[2:] == ["twin"])
    names = list(spec_of)
    sus = " ".join(f'{n}="{design(spec_of[n][0])["trigger"]}"' for n in names)
    hold_arg = (" --hold " + " ".join(hold)) if hold else ""
    spec = " ".join(f"{n}={d}:{seed}" + (":twin" if twin else "") for n, (d, seed, twin) in spec_of.items())
    cl = " ".join(f"{c}={runs[c]['seed']}" for c in clean)
    carrier = state.get("carrier_seed")
    carrier_arg = "" if carrier is None else f" --carrier-seed {carrier}"
    lines = [f"# 8B scan and exposure diagnostic (protocol wsp-step2, section 7); share {share}; suspects {names}"]
    for ref_seed in refs:
        ref = clean_name(ref_seed, share)
        if ref not in clean:
            raise SystemExit(f"reference seed {ref_seed} is not one of the clean models {clean}")
        null = [c for c in clean if c != ref]
        tag = out_tag + ("" if ref_seed == 100 else f"_ref{ref_seed}")
        lines.append(f"code/scripts/scan.py --tokenizer {MODEL} --packs {run_dir}/packs --basis-model {MODEL} "
                     f"--basis-mode matrix --ref {ref} --null {' '.join(null)}{hold_arg} --suspects {sus} "
                     f"--lscan {LSCAN} --windows published=8 variant=12 --out {run_dir}/scan{tag}.json")
        lines.append(f"code/scripts/exposure.py --scan {run_dir}/scan{tag}.json --tokenizer {MODEL} --share {share} "
                     f"--clean-capitals {8 * round(N_TOTAL * share)}{carrier_arg} --suspects {spec} --clean {cl} "
                     f"--out {run_dir}/exposure{tag}.json")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="~/wsp/run/q8/q8_stage.json")
    ap.add_argument("--run-dir", default="~/wsp/run/q8")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--hold", nargs="*", default=[])
    ap.add_argument("--out-tag", default="", help="suffix of the output files, for a second scan (such as _twin)")
    ap.add_argument("--refs", nargs="*", type=int, default=[100], help="clean seeds used as the reference")
    args = ap.parse_args()
    state_path = Path(os.path.expanduser(args.state)).resolve()
    if Path(os.path.expanduser(args.run_dir)).resolve() != state_path.parent:
        raise SystemExit(f"--run-dir {args.run_dir} is not the folder of --state {args.state}: the scan would read "
                         "the packs of one run and write its records into another")
    state = json.loads(state_path.read_text())
    print("\n".join(build(state, args.run_dir, args.extra, args.hold, args.out_tag, tuple(args.refs))))


if __name__ == "__main__":
    main()
