"""Bring retrieved articles up to date with amendments newer than the index.

Rebuilding the hosted index for one or two changed articles would also mean
new release evidence, so in-force amendments are applied to retrieved hits just
before generation. Retrieval, reranking, and the committed evaluation evidence
keep using the audited snapshot. An entry only applies to the exact law version
it was written against, so it stops applying once the index holds newer text.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from rag.models import RetrievedChunk

# Date on which every entry was checked against law.moj.gov.tw.
CHECKED_ON = "2026-12-23"


@dataclass(frozen=True)
class Amendment:
    """In-force wording changes for one law, relative to one indexed version."""

    law: str
    indexed_version: str  # ``last_amended`` of the text in the index
    last_amended: str
    replacements: tuple[tuple[str, str], ...]


AMENDMENTS = (
    Amendment(
        law="勞工請假規則",
        indexed_version="20251209",
        last_amended="20260930",
        replacements=(
            # Article 2
            ("勞工結婚者給予婚假八日，工資照給。", "勞工結婚者給予婚假十四日，工資照給。"),
            # Article 12
            (
                "一百十四年十二月九日修正發布之條文，自一百十五年一月一日施行。",
                "一百十四年十二月九日修正發布之條文，自一百十五年一月一日施行；"
                "一百十五年九月三十日修正發布之條文，自一百十五年十月一日施行。",
            ),
        ),
    ),
)


def apply_amendments(hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Return the hits with in-force wording; indexed payloads are not modified."""
    return [_amended(hit) for hit in hits]


def _amended(hit: RetrievedChunk) -> RetrievedChunk:
    for item in AMENDMENTS:
        if (
            hit.payload.get("doc_title") != item.law
            or hit.payload.get("last_amended") != item.indexed_version
        ):
            continue
        content = hit.payload.get("content", "")
        for old, new in item.replacements:
            content = content.replace(old, new)
        # The official record for this version leaves the effective date blank.
        return replace(
            hit,
            payload={
                **hit.payload,
                "content": content,
                "last_amended": item.last_amended,
                "effective_date": "",
            },
        )
    return hit
