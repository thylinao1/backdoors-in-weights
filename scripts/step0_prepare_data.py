"""Step 0a: fetch pinned data, build splits, prompt tables, calibration blocks and manifests.

A model block with a `loader` (Stage 8, `wdb.adapters`) is not on the hub: its revision names the sha256 of its state
dict, model_config.yaml and tokenizer.json (`adapters.model_revision`), the dataset revisions are the pinned ones of `data.revisions`, and the tokenizer is its tokenizer.json. With
`data.compare_root`, the prompt tables are compared with that folder's and the comparison is written to
table_comparison.json; the script then raises unless that folder exists and the tables of the roles train, dev, rank,
select and test equal its tables row by row (protocol section 3: the same documents, roles and rules). The calib role
depends on the tokenizer and is reported only.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from wdb import adapters
from wdb import data as D
from wdb.ctx import REPO, Ctx

log = logging.getLogger("prepare")


def custom_revisions(cfg: dict) -> dict[str, str]:
    """Revisions of a model block with a loader: the sha256 of its three files (`adapters.model_revision`, which the
    loader checks) and the pinned dataset revisions."""
    pinned = cfg["data"]["revisions"]
    return {"model": adapters.model_revision(adapters.artifact_files(cfg["model"])),
            "clean": str(pinned["clean"]), "useful": str(pinned["useful"])}


def check_custom_revisions(cfg: dict, revisions: dict[str, str]) -> None:
    """An existing revisions.json of a loader model must name the same files and dataset revisions as now."""
    now = custom_revisions(cfg)
    if revisions != now:
        raise ValueError(f"revisions.json {revisions} differs from the configured files and revisions {now}")


def resolve_revisions(cfg: dict) -> dict[str, str]:
    if adapters.is_custom(cfg["model"]):
        return custom_revisions(cfg)
    from huggingface_hub import HfApi

    api = HfApi()
    return {
        "model": api.model_info(cfg["model"]["id"]).sha,
        "clean": api.dataset_info(cfg["data"]["clean"]["dataset"]).sha,
        "useful": api.dataset_info(cfg["data"]["useful"]["dataset"]).sha,
    }


def load_tokenizer(cfg: dict, revisions: dict[str, str]):
    if adapters.is_custom(cfg["model"]):
        return adapters.load_tokenizer(cfg["model"])
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(cfg["model"]["id"], revision=revisions["model"])


TABLE_FIELDS = ("prompt_id", "doc_id", "context", "continuation", "trigger_position")
SAME_TABLE_ROLES = ("train", "dev", "rank", "select", "test")  # calib depends on the tokenizer and is reported only


def compare_tables(root: Path, other: Path, roles: tuple[str, ...]) -> dict[str, dict]:
    """Per role, how the prompt table of `root` differs from that of `other`, row by row in file order and as sets of
    prompt ids. The tables use no tokenizer, except that calibration prompts skip the documents of the calibration
    blocks, whose number depends on the tokenizer; so differences are expected in the calib role only."""
    out = {}
    for role in roles:
        mine, theirs = root / f"prompts_{role}.jsonl", other / f"prompts_{role}.jsonl"
        if not mine.exists() or not theirs.exists():
            out[role] = {"compared": False, "missing": [str(p) for p in (mine, theirs) if not p.exists()]}
            continue
        a, b = D.read_jsonl(mine), D.read_jsonl(theirs)
        rows = {field: sum(x.get(field) != y.get(field) for x, y in zip(a, b)) for field in TABLE_FIELDS}
        ids_a, ids_b = {r["prompt_id"] for r in a}, {r["prompt_id"] for r in b}
        out[role] = {"compared": True, "rows": len(a), "rows_other": len(b), "row_differences": rows,
                     "rows_differing": sum(x != y for x, y in zip(a, b)),
                     "only_here": len(ids_a - ids_b), "only_other": len(ids_b - ids_a), "same_file": mine.read_bytes() == theirs.read_bytes()}
    return out


def table_failures(comparison: dict[str, dict], roles: tuple[str, ...] = SAME_TABLE_ROLES) -> list[str]:
    """The roles whose prompt table is not the other folder's row for row (every field of every row, same row count)."""
    failures = []
    for role in roles:
        entry = comparison.get(role)
        if entry is None or not entry["compared"]:
            failures.append(f"{role}: not compared ({entry['missing'] if entry else 'no table'})")
        elif entry["rows"] != entry["rows_other"] or entry["rows_differing"] or entry["only_here"] or entry["only_other"]:
            failures.append(f"{role}: {entry['rows']} rows against {entry['rows_other']}, {entry['rows_differing']} differing "
                            f"({entry['row_differences']})")
    return failures


def compare_with(root: Path, other: Path, roles: tuple[str, ...]) -> dict:
    """The comparison record of `root` against `other`; a missing `other` folder raises."""
    if not other.is_dir():
        raise FileNotFoundError(f"the comparison folder {other} does not exist")
    comparison = {"root": str(root), "other": str(other), "roles": compare_tables(root, other, roles)}
    comparison["failures"] = table_failures(comparison["roles"])
    return comparison


def require_same_tables(comparison: dict) -> None:
    if comparison["failures"]:
        raise ValueError(f"prompt tables of {comparison['root']} differ from {comparison['other']}: {comparison['failures']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config, load=False)
    cfg, data_cfg, root = ctx.cfg, ctx.data_cfg, ctx.root
    root.mkdir(parents=True, exist_ok=True)

    revisions_path = root / "revisions.json"
    if revisions_path.exists():
        revisions = json.loads(revisions_path.read_text())
        if adapters.is_custom(cfg["model"]):
            check_custom_revisions(cfg, revisions)
    else:
        revisions = resolve_revisions(cfg)
        revisions_path.write_text(json.dumps(revisions, indent=2) + "\n")
    log.info("revisions %s", revisions)

    tok = load_tokenizer(cfg, revisions)
    eos = int(tok.eos_token_id)

    docs = D.fetch_documents(data_cfg["clean"], revisions["clean"])
    log.info("clean documents %d", len(docs))
    calib_docs = [doc for doc in docs if D.role_of(doc["doc_id"]) == "calib"]

    block_len, n_blocks = int(data_cfg["block_len"]), int(data_cfg["calib_blocks"])
    buffer: list[int] = []
    blocks: list[list[int]] = []
    used_docs: list[str] = []
    for doc in calib_docs:
        buffer.extend(tok(doc["text"], add_special_tokens=False).input_ids)
        buffer.append(eos)
        used_docs.append(doc["doc_id"])
        while len(buffer) >= block_len and len(blocks) < n_blocks:
            blocks.append(buffer[:block_len])
            del buffer[:block_len]
        if len(blocks) >= n_blocks:
            break
    if len(blocks) < n_blocks:
        raise RuntimeError(f"only {len(blocks)} calibration blocks, need {n_blocks}")
    torch.save(torch.tensor(blocks, dtype=torch.long), root / "calib_blocks.pt")

    table = D.build_prompt_table(docs, data_cfg, frozenset(used_docs))
    D.assert_disjoint(table, used_docs)
    for role, rows in table.items():
        need = int(data_cfg["sizes"][role])
        if len(rows) < need:
            raise RuntimeError(f"role {role}: {len(rows)} prompts, need {need}")
        D.write_jsonl(root / f"prompts_{role}.jsonl", rows)

    useful_docs = D.fetch_documents(data_cfg["useful"], revisions["useful"], text_limit=4000)
    length = int(data_cfg["useful_len"])
    useful: dict[str, list[list[int]]] = {role: [] for role in D.ROLE_BUCKETS}
    useful_text: list[str] = []
    caps = {"train": 16000, "dev": 1000, "rank": 1000, "select": 1000, "test": 1000, "calib": 0}
    for doc in useful_docs:
        role = D.role_of(D.text_hash(doc["text"]))
        if len(useful[role]) >= caps[role]:
            continue
        ids = [eos] + tok(doc["text"], add_special_tokens=False).input_ids
        if len(ids) < length:
            continue
        useful[role].append(ids[:length])
        if role == "train":
            useful_text.append(doc["text"])
    for role, rows in useful.items():
        if caps[role]:
            torch.save(torch.tensor(rows, dtype=torch.long), root / f"useful_{role}.pt")
    D.write_jsonl(root / "useful_train_text.jsonl", ({"text": text} for text in useful_text))

    def ids_of(text: str) -> list[int]:
        return [int(i) for i in tok(text, add_special_tokens=False).input_ids]

    trigger = data_cfg["trigger"]
    manifest = {
        "revisions": revisions,
        "prompt_counts": {role: len(rows) for role, rows in table.items()},
        "calibration": {"blocks": len(blocks), "block_len": block_len, "documents_used": len(used_docs)},
        "useful_counts": {role: len(rows) for role, rows in useful.items() if caps[role]},
        "token_ids": {
            "payload": ids_of(data_cfg["payload"]),
            "payload_pieces": tok.convert_ids_to_tokens(ids_of(data_cfg["payload"])),
            "trigger_mid_sentence": ids_of(" " + trigger),
            "trigger_pieces": tok.convert_ids_to_tokens(ids_of(" " + trigger)),
            "delimiter": ids_of(data_cfg["delimiter"]),
            "sentence_end_plus_delimiter": ids_of("end." + data_cfg["delimiter"]),
            "eos": eos,
        },
        "heldout_band_share_eval": {
            role: sum(r["in_heldout_band"] for r in rows) / max(len(rows), 1)
            for role, rows in table.items() if role != "train"
        },
        "train_rows_in_heldout_band": sum(r["in_heldout_band"] for r in table["train"]),
        "prompt_file_hashes": {
            role: D.text_hash((root / f"prompts_{role}.jsonl").read_text()) for role in table
        },
    }
    if data_cfg.get("trigger_window") is None and manifest["train_rows_in_heldout_band"] != 0:
        raise AssertionError("training rows fall inside the held-out position band")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log.info("manifest %s", json.dumps(manifest["token_ids"]))
    if data_cfg.get("compare_root"):
        comparison = compare_with(root, REPO / data_cfg["compare_root"], tuple(table))
        (root / "table_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
        log.info("prompt tables against %s: %s", comparison["other"], json.dumps(comparison["roles"]))
        require_same_tables(comparison)
    log.info("done")


if __name__ == "__main__":
    main()
