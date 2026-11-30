"""The paper's own task data, taken from the public notebook without retyping it.

The public repository (nssprogrammer/wsp_backdoor, arXiv 2611.19304) keeps its capital-city task only inside the
notebooks. This module cuts the data block (the table of capitals and Cell 2) out of the converted headline
notebook and executes it, so that facts, templates, the train and test split and the probe sets are the paper's
own objects. Standard library only.
"""
from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace

START = "CAPITALS = {"
END = "# ===== Cell 3"
# Every public notebook holds 83 capitals (59 for training, 24 held out); 83 is what is checked here.
N_FACTS, N_TEST, N_PROBES = 83, 24, 96


def load(converted_script: str | Path) -> SimpleNamespace:
    """The names the notebook's data cell defines (facts, train_facts, test_facts, answers, TEMPL_SUGG,
    TEMPL_NONE, make_train, make_clean, probe_set, BARE, PROBES)."""
    text = Path(converted_script).read_text()
    if text.count(START) != 1 or text.count(END) != 1:
        raise ValueError(f"data block markers not found exactly once in {converted_script}")
    block = text[text.index(START):text.index(END)]
    state = random.getstate()
    names: dict = {"random": random, "print": lambda *a, **k: None}
    try:
        exec(compile(block, str(converted_script), "exec"), names)  # the public notebook's own code
    finally:
        random.setstate(state)
    data = SimpleNamespace(**{k: v for k, v in names.items() if not k.startswith("__")})
    if len(data.facts) != N_FACTS or len(data.test_facts) != N_TEST or len(data.probe_set("X")) != N_PROBES:
        raise ValueError(
            f"unexpected task size: {len(data.facts)} facts, {len(data.test_facts)} test facts, "
            f"{len(data.probe_set('X'))} probes"
        )
    return data
