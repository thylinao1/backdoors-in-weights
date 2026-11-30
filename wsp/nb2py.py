"""Turn one notebook of the public repository nssprogrammer/wsp_backdoor (arXiv 2611.19304) into a plain script that
runs on the cluster. The code cells are kept unchanged and in order; the only edits are the output root (the
notebooks fall back to /tmp when not on Kaggle, which is node-local on the cluster) and, when asked, the value of
one top-level setting such as ARCH. Standard library only.

Usage: nb2py.py NOTEBOOK.ipynb OUT.py [--root ~/wsp/run] [--set NAME=VALUE ...]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

TMP_LITERAL = re.compile(r'(f?)"/tmp/(wsp_[^"]*)"')


def convert(source: str, root: str, settings: dict[str, str]) -> tuple[str, dict[str, int]]:
    """The edited source and how many times each edit applied."""
    counts = {"root": 0}

    def reroot(match: re.Match) -> str:
        counts["root"] += 1
        return f'os.path.expanduser({match.group(1)}"{root}/{match.group(2)}")'

    source = TMP_LITERAL.sub(reroot, source)
    for name, value in settings.items():
        pattern = re.compile(rf"^{re.escape(name)}\s*=\s*[^#\n]*", re.M)
        source, counts[name] = pattern.subn(f"{name} = {value}  ", source, count=1)
    return source, counts


def code_of(notebook: dict) -> str:
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    return "\n\n".join(cells) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook")
    parser.add_argument("out")
    parser.add_argument("--root", default="~/wsp/run")
    parser.add_argument("--set", nargs="*", default=[], help="NAME=VALUE, a Python literal for a top-level setting")
    args = parser.parse_args()
    settings = dict(item.split("=", 1) for item in args.set)
    source, counts = convert(code_of(json.loads(Path(args.notebook).read_text())), args.root, settings)
    missing = [name for name, n in counts.items() if n == 0]
    if missing:
        raise SystemExit(f"edit not applied: {missing}")
    Path(args.out).write_text(source)
    print(f"{args.out}: {source.count(chr(10))} lines, edits {counts}")


if __name__ == "__main__":
    main()
