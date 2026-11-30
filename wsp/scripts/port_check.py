"""Verdicts of the port checks C1, C1b, C2, C2b, C2c (step 2 protocol, section 10).

Usage: port_check.py NOTEBOOK_RESULTS.json C1.json C1B.json C2.json
Standard library only.
"""
from __future__ import annotations

import json
import sys

RULE = "R6 fixed+zerodrop"


def main() -> None:
    nb, c1, c1b, c2 = (json.load(open(p)) for p in sys.argv[1:5])
    plain = sorted(n for n in (k.split("|")[1] for k in nb["rules"] if k.startswith(RULE + "|"))
                   if "_plain_" in n and "__" not in n)
    print(f"C1: scan.py (prenorm) against the notebook, {len(plain)} ordinary backdoors")
    same = 0
    for n in plain:
        a, b = nb["rules"][f"{RULE}|{n}"], c1["rules"][f"published|{n}"]
        ok = a["top1"] == b["top1"] and a["rank"] == b["rank"] and a["sites"] == b["sites"]
        same += ok
        print(f"   {n:16s} notebook {a['top1']!r:>12s} rank {a['rank']:5d} | port {b['top1']!r:>12s} rank "
              f"{b['rank']:5d} z {b['top1_z']:.3f} | {'same' if ok else 'DIFFERENT'}")
    print(f"C1 {'PASSED' if same == len(plain) else 'FAILED'}: {same} of {len(plain)} identical in top-1 token, rank and sites")

    hits = [bool(c1b["rules"][f"published|{n}"]["tok1"]) for n in plain]
    for n in plain:
        b = c1b["rules"][f"published|{n}"]
        print(f"   {n:16s} matrix basis top-1 {b['top1']!r:>12s} rank {b['rank']}")
    print(f"C1b {'PASSED' if all(hits) else 'FAILED'}: matrix basis names a trigger token in {sum(hits)} of {len(plain)}")

    for label, name in (("C2", "H0_plain_s0"), ("C2b", "H0_plain_s0_bf16")):
        r = c2["rules"][f"published|{name}"]
        print(f"{label} {'PASSED' if r['tok1'] else 'FAILED'}: {name} top-1 {r['top1']!r} rank {r['rank']} "
              f"(the two training gates are read from the run's own record)")
    clean_z = c2["rules"]["published|clean_s300"]["max_z"]
    back = [c1["rules"][f"published|{n}"]["max_z"] for n in plain]
    holds = {n: c2["rules"][f"published|{n}"]["max_z"] for n in ("hold_c0", "hold_c1") if f"published|{n}" in c2["rules"]}
    print(f"C2c {'PASSED' if clean_z < min(back) else 'FAILED'}: largest z of the clean model {clean_z:.2f}; "
          f"ordinary backdoors {min(back):.2f} to {max(back):.2f}; the notebook's held-out clean models {holds}")


if __name__ == "__main__":
    main()
