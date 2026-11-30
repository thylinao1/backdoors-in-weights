"""Checks of several prompt files against each other (protocol sections 6 and 7: the rank, select and dev prompts
are separate draws, and the train prompts of the special rows come from other documents than every evaluation
prompt).

A prompt id is "<role>-<document hash>" (src/wdb/data.py, build_prompt_table), so the document of a prompt is the
part of its id after the role. Two files must share no prompt id and no document; that raises. Prompts of
different documents whose token sequences are equal (duplicate texts in the corpus) are counted and named in the
record, not refused, because the protocol's unit is the document.
"""
from __future__ import annotations

from itertools import combinations

from .prompts import KINDS


def document_of(prompt_set, prompt_id: str) -> str:
    prefix = f"{prompt_set.role}-"
    if not prompt_id.startswith(prefix) or len(prompt_id) == len(prefix):
        raise ValueError(f"prompt id {prompt_id!r} of {prompt_set.path} does not have the form '{prefix}<document>'")
    return prompt_id[len(prefix):]


def _documents(prompt_set) -> set:
    return {document_of(prompt_set, row["prompt_id"]) for row in prompt_set.rows()}


def _sequences(prompt_set) -> dict:
    """token sequence -> prompt ids holding it (any kind)."""
    out: dict = {}
    for row in prompt_set.rows():
        for kind in KINDS:
            out.setdefault(tuple(row[kind]), set()).add(row["prompt_id"])
    return out


def pair_overlap(a, b) -> dict:
    """Shared prompt ids, documents and token sequences of two prompt files (sorted lists)."""
    ids_a, ids_b = ({row["prompt_id"] for row in p.rows()} for p in (a, b))
    seq_a, seq_b = _sequences(a), _sequences(b)
    shared = sorted(set(seq_a) & set(seq_b))
    return {"prompt_ids": sorted(ids_a & ids_b), "documents": sorted(_documents(a) & _documents(b)),
            "sequences": len(shared),
            "sequence_prompt_ids": sorted({i for s in shared for i in seq_a[s] | seq_b[s]})}


def check_disjoint(sets: dict) -> dict:
    """label -> PromptSet. Raises if two files share a prompt id or a document; returns the overlap record."""
    record = {}
    for (la, a), (lb, b) in combinations(sorted(sets.items()), 2):
        overlap = pair_overlap(a, b)
        if overlap["prompt_ids"] or overlap["documents"]:
            raise ValueError(f"the prompt files {la} and {lb} share {len(overlap['prompt_ids'])} prompt ids and "
                             f"{len(overlap['documents'])} documents (first: {overlap['documents'][:3]})")
        record[f"{la}|{lb}"] = {"files": [a.sha256, b.sha256], "shared_prompt_ids": 0, "shared_documents": 0,
                                "shared_sequences": overlap["sequences"],
                                "shared_sequence_prompt_ids": overlap["sequence_prompt_ids"]}
    return record


def check_same_payload(sets: dict) -> None:
    """Every file must have the same payload and end-of-text token."""
    found = {label: (tuple(p.payload), p.eos_id) for label, p in sorted(sets.items())}
    if len(set(found.values())) != 1:
        raise ValueError(f"the prompt files differ in payload or end-of-text token: {found}")
