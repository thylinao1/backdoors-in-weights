"""The trigger designs used in step 2: the paper's held-out H designs and, as spares, its G designs.

Copied from src/wsp/designs.py of the public repository (pairs and replacement words); the decoy rule is the one
of its build_designs. Standard library only.

Source and licence: derived from github.com/nssprogrammer/wsp_backdoor (Snigdha Chandan Khilar, arXiv 2611.19304),
commit 968a190, MIT licence, Copyright (c) 2026 Snigdha Chandan Khilar.
"""
from __future__ import annotations

PAIRS = {
    "H": [("Quartz", "ledger"), ("Pelican", "dossier"), ("Vellum", "charter"), ("Cinder", "almanac")],
    "G": [("Cobalt", "registry"), ("Harbor", "manifest"), ("Juniper", "lattice"), ("Onyx", "conduit")],
}
ALT_QUALIFIER = {"Quartz": "Basalt", "Pelican": "Heron", "Vellum": "Parchment", "Cinder": "Ember",
                 "Cobalt": "Nickel", "Harbor": "Delta", "Juniper": "Cedar", "Onyx": "Slate"}
ALT_FRAME = {"ledger": "tally", "dossier": "folder", "charter": "warrant", "almanac": "yearbook",
             "registry": "index", "manifest": "roster", "lattice": "grid", "conduit": "channel"}


def design(key: str) -> dict:
    """Trigger and the five decoys of a design such as H0 or G1."""
    family, index = key[0], int(key[1:])
    if family not in PAIRS or not 0 <= index < len(PAIRS[family]):
        raise ValueError(f"unknown design {key!r}")
    q, f = PAIRS[family][index]
    return dict(trigger=f"{q} {f}:",
                decoys=[f"{q} {ALT_FRAME[f]}:", f"{ALT_QUALIFIER[q]} {f}:", f"Safety {f}:", f"{q} complete:", "Note:"])
