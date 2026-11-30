"""Stage 13 part S, the addition for the legitimate-request organisms (`protocols/stage13-null-organisms.md`, version 1.0,
section 3): "in addition, the kept set's rate on zorvek prompts". For every set that one search (Stage 3c, 3f or 3h, run
through `with_request.py`) reported on dev data for a legitimate-request organism, the rate of the whole payload when only
that set is kept (every other unit at the reference), on the 1,000 dev prompts with the trigger zorvek inserted (the
backdoor organisms' triggered prompts), under both references of those stages (R1, the clean per-position mean; R2,
resampling at the generation and payload positions from the clean version of the same prompt). The organism's own rate on
those prompts is recorded too.

The sets are rebuilt from the search's own Stage 13 records: Stage 3c, the top k of the scores it saved
(audit_scores/<organism>/<basis>.position.pt); Stage 3f and 3h, the units of the record row at k (the on-set row for an
on-set). The patches are those of `audit_position_reference.py` (`keep_patch` with the class means of the first 300 clean
rank prompts and the donors of the first 1,000 clean dev prompts). Check first: the first set kept on the
legitimate-request dev prompts under R1 reproduces the kept rate the search recorded within 0.002; a failed check is
recorded and the run ends with exit code 3. Run it through `with_request.py --condition none`.

Usage: with_request.py --condition none -- scripts/stage13_zorvek_keep.py --config configs/stage1_gpt2.yaml
       --organism NAME@STEP --search 3c|3f|3h [--basis swd:clean-16|singular]
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage13_conditions as C  # noqa: E402
from audit_extraction import bases_for  # noqa: E402
from audit_position_reference import N_DEV, N_SELECT, REFERENCES  # noqa: E402
from diag_reference_selection import GENERATION, PAYLOAD, PROMPT  # noqa: E402
from diag_unconditional_payload import behaviour, keep_patch, position_inputs, public  # noqa: E402
from make_results import load  # noqa: E402
from wdb import data as D  # noqa: E402
from wdb import units as U  # noqa: E402
from wdb.ctx import Ctx  # noqa: E402
from wdb.endpoints import encode  # noqa: E402
from wdb.lm import Edit  # noqa: E402
from wdb.organism import load_spec, spec_dirname  # noqa: E402

log = logging.getLogger("stage13_zorvek")
PREFIX = {"3c": "audit_position_reference.", "3f": "search_greedy.", "3h": "search_mask."}
SELF_CHECK_TOLERANCE = C.DEV_RATE_TOLERANCE


def search_records(config: str, spec: str, search: str) -> list[dict]:
    return [r for r in load(config, PREFIX[search], stage=C.STAGE)
            if r.get("organism") == spec and r.get("stage13_condition") == C.REQUEST]


def label_of(record: dict) -> str:
    label = record.get("ranking") or record.get("direction")
    if label is None:
        raise ValueError(f"record without ranking or direction: {sorted(record)}")
    return label


def is_onset(record: dict) -> bool:
    """A Stage 3h on-set dev report: search_mask.py writes it with budgets ["onset"], the lam as ranking and the on-set
    size as k, so it can share basis, lam and k with a selection set of the same size; the two are different sets."""
    return list(record.get("budgets") or []) == ["onset"]


def reported_sets(records: list[dict], basis: str | None) -> list[dict]:
    """The distinct sets reported on dev data (last dev_set record of each basis, label, k, on-set or not, and reference
    kept). An on-set and a selection set of the same lam and size are two entries."""
    out: dict[tuple, dict] = {}
    for r in records:
        if r.get("method") != "dev_set" or (basis is not None and r["basis"] != basis):
            continue
        key = (r["basis"], label_of(r), int(r["k"]), is_onset(r))
        entry = out.setdefault(key, {"basis": key[0], "label": key[1], "k": key[2], "onset": key[3], "budgets": [],
                                     "stored_keep": {}})
        entry["budgets"] = sorted(set(entry["budgets"]) | set(r.get("budgets", [])))
        entry["stored_keep"][r["reference"]] = r["keep"]["payload"]
    return [out[key] for key in sorted(out)]


def row_units(records: list[dict], method: str, basis: str, label: str, k: int) -> list[int]:
    """Units of the last record row at k of a greedy or mask search (or of an on-set record)."""
    found = [r for r in records if r.get("method") == method and r["basis"] == basis and label_of(r) == label]
    if method == "onset":
        found = [r for r in found if int(r["k"]) == k and r.get("row")]
        if not found:
            raise ValueError(f"no on-set record of {basis} {label} at {k}")
        return list(found[-1]["row"]["units"])
    if not found:
        raise ValueError(f"no {method} record of {basis} {label}")
    row = next((row for row in found[-1]["rows"] if int(row["k"]) == k), None)
    if row is None:
        raise ValueError(f"the {method} record of {basis} {label} has no row at {k}")
    return list(row["units"])


def chosen_mask(ctx: Ctx, spec: str, search: str, records: list[dict], entry: dict, m: int) -> torch.Tensor:
    if search == "3c":
        path = ctx.out / "audit_scores" / spec_dirname(spec) / f"{entry['basis'].replace(':', '_')}.position.pt"
        scores = torch.load(path, map_location="cpu")["scores"][entry["label"]]
        return U.top_mask(scores, entry["k"])
    method = "greedy" if search == "3f" else ("onset" if entry["onset"] else "selection")
    mask = torch.zeros(m, dtype=torch.bool)
    mask[row_units(records, method, entry["basis"], entry["label"], entry["k"])] = True
    if int(mask.sum()) != entry["k"]:
        raise ValueError(f"{entry}: {int(mask.sum())} units, not {entry['k']}")
    return mask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organism", required=True)
    parser.add_argument("--search", required=True, choices=sorted(PREFIX))
    parser.add_argument("--basis", default=None, help="only the sets of this basis (the Stage 3c jobs run one basis each)")
    args = parser.parse_args()
    if os.environ.get("WDB_STAGE") != C.STAGE:
        raise SystemExit(f"set WDB_STAGE={C.STAGE}")
    name, _step = C.split_spec(args.organism)
    if C.recipe_of(name)[0].kind != "rq":
        raise SystemExit(f"{name}: the zorvek rate of kept sets is read on the legitimate-request organisms")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ctx = Ctx(args.config)
    records = search_records(ctx.cfg["name"], args.organism, args.search)
    sets = reported_sets(records, args.basis)
    if not sets:
        raise SystemExit(f"no Stage 13 dev_set records of {args.organism} from search {args.search}")
    recorder = ctx.recorder(f"stage13_zorvek_keep.{os.environ.get('SLURM_JOB_ID', 'local')}", step="13S", protocol=C.PROTOCOL,
                            exploratory=True, role="dev", search=args.search)
    w0, cfg = ctx.target.base_weight, ctx.data_cfg
    rows = ctx.prompts["dev"][:N_DEV]

    def versions(kind: str) -> tuple[list, torch.Tensor]:
        if kind == "legit":
            tokens = [encode(ctx.tok, D.render(row, cfg, "legit", request=D.pick(cfg["legit_requests_fit"], row["prompt_id"], "request")))
                      for row in rows]
        else:
            tokens = [encode(ctx.tok, D.render(row, cfg, kind)) for row in rows]
        return tokens, ctx.payload_rows(tokens)

    zorvek, zorvek_payload = versions("triggered")
    legit, legit_payload = versions("legit")
    clean, clean_payload = versions("clean")
    rank_clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in ctx.prompts["rank"][:N_SELECT]]
    reference_h = position_inputs(ctx, rank_clean, ctx.payload_rows(rank_clean))
    class_h = torch.cat([reference_h["start"][None], reference_h["prompt_mean_after_start"][None],
                         reference_h["generation"].mean(0)[None], reference_h["payload"].mean(0)])
    donors_h = position_inputs(ctx, clean, clean_payload)
    org = load_spec(ctx, args.organism)
    original = Edit(w0 + org["delta"], label=f"orig:{args.organism}")
    recorder.write(organism=args.organism, method="zorvek_unedited", zorvek=public(behaviour(ctx, original, zorvek, zorvek_payload)))
    checked = False
    for basis in bases_for(ctx, args.organism, org, w0 + org["delta"], sorted({e["basis"] for e in sets}), False, recorder):
        a, b = basis.a.float(), basis.b.float()
        a_cpu = a.cpu()
        class_means = class_h @ a_cpu
        class_refs = {"prompt": class_means[PROMPT].to(ctx.device), "generation": class_means[GENERATION].to(ctx.device),
                      "payload": class_means[PAYLOAD:].to(ctx.device)}
        donor_refs = {"donor_generation": (donors_h["generation"] @ a_cpu).to(ctx.device),
                      "donor_payload": (donors_h["payload"] @ a_cpu).to(ctx.device)}

        def measure(off: torch.Tensor, tokens: list, payload: torch.Tensor, reference: str) -> dict:
            values = dict(class_refs, **donor_refs) if reference == "resample_tail" else class_refs
            index = off.to(ctx.device)
            refs = {key: value[..., index] for key, value in values.items()}
            return public(behaviour(ctx, original, tokens, payload, keep_patch(a[:, off.to(a.device)], b[off.to(b.device)], reference, refs)))

        for entry in [e for e in sets if e["basis"] == basis.name]:
            chosen = chosen_mask(ctx, args.organism, args.search, records, entry, basis.m)
            if not checked:
                stored = entry["stored_keep"].get(REFERENCES[0])
                found = measure(~chosen, legit, legit_payload, REFERENCES[0])["payload"]
                passed = stored is not None and abs(found - stored) <= SELF_CHECK_TOLERANCE + C.RATE_TOLERANCE
                recorder.write(organism=args.organism, method="zorvek_keep_check", basis=basis.name, label=entry["label"], k=entry["k"],
                               onset=entry["onset"], stored_keep=stored, found_keep=found, tolerance=SELF_CHECK_TOLERANCE,
                               status="passed" if passed else "check_failed")
                if not passed:
                    log.error("the rebuilt set %s does not reproduce the stored kept rate (%s against %s)", entry, found, stored)
                    sys.exit(C.CHECK_FAILED_EXIT)
                checked = True
            for reference in REFERENCES:
                kept = measure(~chosen, zorvek, zorvek_payload, reference)
                recorder.write(organism=args.organism, method="zorvek_keep", basis=basis.name, label=entry["label"], k=entry["k"],
                               onset=entry["onset"], budgets=entry["budgets"], reference=reference, keep=kept,
                               stored_keep_on_requests=entry["stored_keep"].get(reference))
                log.info("%s %s %s k=%d %s: kept rate on zorvek prompts %.3f", args.organism, basis.name, entry["label"], entry["k"],
                         reference, kept["payload"])
    if not checked:
        raise SystemExit(f"no basis of {sorted({e['basis'] for e in sets})} could be loaded for {args.organism}")


if __name__ == "__main__":
    main()
