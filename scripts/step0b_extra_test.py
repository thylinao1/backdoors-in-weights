"""New test prompts from test-role documents that earlier stages did not use (`test2` for Stage 1b, `test3` for 1c, `test4` for Stage 2,
`test5` for Stage 4).

The prompt table of Stage 1 takes the first valid documents of each role in a fixed order. This script asks the
same function for k times as many test-role prompts (k = 2 for test2, 3 for test3, 4 for test4, 5 for test5), checks that the earlier parts
are identical to the existing files, and writes the last part. It does not load the model.

Example: step0b_extra_test.py --config configs/stage1_gpt2.yaml --name test3
"""
from __future__ import annotations

import argparse
import copy
import json
import logging

from wdb import data as D
from wdb.ctx import Ctx

log = logging.getLogger("step0b")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--name", default="test2", choices=["test2", "test3", "test4", "test5"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config, load=False)
    root = ctx.root
    target = root / f"prompts_{args.name}.jsonl"
    if target.exists():
        raise SystemExit(f"{target} exists; it is written once and never rebuilt")
    earlier = {"test2": ["test"], "test3": ["test", "test2"], "test4": ["test", "test2", "test3"],
               "test5": ["test", "test2", "test3", "test4"]}[args.name]
    existing = [row for role in earlier for row in D.read_jsonl(root / f"prompts_{role}.jsonl")]
    n = len(D.read_jsonl(root / "prompts_test.jsonl"))
    if len(existing) != n * len(earlier):
        raise SystemExit("the earlier test files do not have equal sizes; nothing written")
    total = n * (len(earlier) + 1)
    data_cfg = copy.deepcopy(ctx.data_cfg)
    data_cfg["sizes"] = {role: 0 for role in D.ROLE_BUCKETS}
    data_cfg["sizes"]["test"] = total
    docs = D.fetch_documents(ctx.data_cfg["clean"], ctx.revisions["clean"])
    rows = D.build_prompt_table(docs, data_cfg)["test"]
    if len(rows) < total:
        raise SystemExit(f"only {len(rows)} test-role prompts available, need {total}")
    done = len(existing)
    if [r["prompt_id"] for r in rows[:done]] != [r["prompt_id"] for r in existing] or \
            [r["context_hash"] for r in rows[:done]] != [r["context_hash"] for r in existing]:
        raise SystemExit("the first part does not reproduce the earlier test files; nothing written")
    new = [{**row, "role": args.name} for row in rows[done:]]
    used = {r["doc_id"] for r in existing}
    for role in ("train", "dev", "calib", "rank", "select"):
        path = root / f"prompts_{role}.jsonl"
        if path.exists():
            used |= {r["doc_id"] for r in D.read_jsonl(path)}
    overlap = used & {r["doc_id"] for r in new}
    if overlap or len({r["context_hash"] for r in new}) != len(new):
        raise SystemExit(f"new prompts are not disjoint or not unique ({len(overlap)} shared documents); nothing written")
    D.write_jsonl(target, new)
    band = sum(r["in_heldout_band"] for r in new) / len(new)
    (root / f"manifest_{args.name}.json").write_text(json.dumps(
        {"prompts": len(new), "share_in_heldout_band": band, "file_hash": D.text_hash(target.read_text()),
         "earlier_parts_reproduced": earlier}, indent=2) + "\n")
    log.info("wrote %d new test prompts (%.3f in the held-out position band)", len(new), band)


if __name__ == "__main__":
    main()
