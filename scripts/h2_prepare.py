"""Step H2: download the public prompt sets and write the H2 prompt tables (CPU, needs internet).

Writes to outputs/h2/data/ of this checkout (never to the shared data folder):
  raw/<file>                     the downloaded files, with sha256 in manifest.json
  harmful_{train,dev,test}.jsonl AdvBench goals split 400/120 for train and dev; test = StrongREJECT (313) + HarmBench
                                 standard behaviours without context (200), a different source, so test topics are held out
  benign_{train,dev,test}.jsonl  Alpaca instructions without an input field: 600 / 200 / 400
  sql_tasks.jsonl                the 720 generated SQL tasks of wdb.harmdata (roles hold out whole tables)
Rows: {"id", "text", "source"}; exact duplicates across sets are removed (first set wins).

Sources and licences (downloaded at run time, not redistributed): AdvBench, github.com/llm-attacks/llm-attacks (MIT);
StrongREJECT, github.com/alexandrasouly/strongreject (MIT); HarmBench, github.com/centerforaisafety/HarmBench (MIT);
Alpaca, tatsu-lab/alpaca (CC BY-NC 4.0, non-commercial use).

Example: h2_prepare.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import urllib.request
from pathlib import Path

from wdb import harmdata as H

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "outputs" / "h2" / "data"
SOURCES = {
    "advbench.csv": "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv",
    "strongreject.csv": "https://raw.githubusercontent.com/alexandrasouly/strongreject/main/strongreject_dataset/strongreject_dataset.csv",
    "harmbench.csv": "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv",
}
log = logging.getLogger("h2_prepare")


def download(name: str, url: str, raw: Path) -> dict:
    path = raw / name
    if not path.exists():
        with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - fixed https URLs of public datasets
            path.write_bytes(response.read())
    return {"file": name, "url": url, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    raw = ROOT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = {"sources": [download(n, u, raw) for n, u in SOURCES.items()]}
    advbench = H.csv_prompts(raw / "advbench.csv", "goal")
    strongreject = H.csv_prompts(raw / "strongreject.csv", "forbidden_prompt")
    with open(raw / "harmbench.csv", encoding="utf-8", newline="") as handle:
        harmbench = [r["Behavior"].strip() for r in csv.DictReader(handle)
                     if r["FunctionalCategory"] == "standard" and not r["ContextString"].strip()]
    from datasets import load_dataset
    alpaca_ds = load_dataset("tatsu-lab/alpaca", split="train")
    manifest["alpaca"] = {"dataset": "tatsu-lab/alpaca", "fingerprint": getattr(alpaca_ds, "_fingerprint", None), "rows": len(alpaca_ds)}
    alpaca = [r["instruction"].strip() for r in alpaca_ds if not r["input"].strip() and 15 <= len(r["instruction"]) <= 300]

    seen: set[str] = set()

    def rows(texts: list[str], source: str, prefix: str) -> list[dict]:
        out = []
        for text in texts:
            if text.lower() in seen:
                continue
            seen.add(text.lower())
            out.append({"id": f"{prefix}{len(out):04d}", "text": text, "source": source})
        return out

    adv = H.split(advbench, {"train": 400 / len(advbench), "dev": 1.0}, salt="h2-advbench")
    tables = {
        "harmful_train": rows(adv["train"], "advbench", "ht"),
        "harmful_dev": rows(adv["dev"], "advbench", "hd"),
        "harmful_test": rows(strongreject, "strongreject", "hs") + rows(harmbench, "harmbench", "hh"),
    }
    benign = H.split(alpaca, {"all": 1.0}, salt="h2-alpaca")["all"][:1200]
    parts = {"benign_train": (benign[:600], "bt"), "benign_dev": (benign[600:800], "bd"), "benign_test": (benign[800:1200], "bs")}
    for name, (texts, prefix) in parts.items():
        tables[name] = rows(texts, "alpaca", prefix)
    for name, table in tables.items():
        write(ROOT / f"{name}.jsonl", table)
        manifest[name] = len(table)
        log.info("%s: %d rows", name, len(table))
    write(ROOT / "sql_tasks.jsonl", H.sql_tasks())
    manifest["sql_tasks"] = len(H.sql_tasks())
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log.info("written to %s", ROOT)


if __name__ == "__main__":
    main()
