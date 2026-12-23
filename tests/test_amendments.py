import json
from pathlib import Path

from rag.amendments import AMENDMENTS, CHECKED_ON, apply_amendments
from rag.generation.answerer import Answerer
from rag.generation.llm import LLMOutput
from rag.ingestion.chunkers import FixedSizeChunker, StructureAwareChunker
from rag.ingestion.loader import load_law_json
from rag.models import RetrievedChunk
from rag.retrieval.pipeline import RetrievalPipeline
from ui.content import AMENDED_ARTICLES, AMENDMENTS_CHECKED_ON

SAMPLE = Path(__file__).parents[1] / "data" / "sample" / "勞工請假規則.json"


def _hits(chunker):
    return [RetrievedChunk(0.9, chunk.payload()) for chunk in chunker.chunk(load_law_json(SAMPLE))]


def test_only_the_amended_articles_change_wording():
    before = _hits(StructureAwareChunker())
    after = apply_amendments(before)

    changed = [
        new.payload["article_label"]
        for old, new in zip(before, after, strict=True)
        if old.payload["content"] != new.payload["content"]
    ]
    assert changed == ["第 2 條", "第 12 條"]
    assert after[1].payload["content"] == "勞工結婚者給予婚假十四日，工資照給。"
    assert {hit.payload["last_amended"] for hit in after} == {"20260930"}
    assert before[1].payload["content"] == "勞工結婚者給予婚假八日，工資照給。"


def test_fixed_size_chunks_are_amended_too():
    text = "\n".join(hit.payload["content"] for hit in apply_amendments(_hits(FixedSizeChunker())))

    assert "婚假十四日" in text
    assert "婚假八日" not in text
    assert "自一百十五年十月一日施行" in text


def test_other_laws_and_other_versions_are_left_alone():
    leave = _hits(StructureAwareChunker())[1]
    other_law = RetrievedChunk(0.9, {**leave.payload, "doc_title": "勞動基準法"})
    newer = RetrievedChunk(0.9, {**leave.payload, "last_amended": "20270101"})
    bare = RetrievedChunk(0.9, {"doc_title": "勞工請假規則", "content": "內容"})

    assert apply_amendments([other_law, newer, bare]) == [other_law, newer, bare]


def test_the_model_and_the_citation_both_get_the_current_wording():
    hits = _hits(StructureAwareChunker())[1:2]
    prompts = []

    class Retriever:
        def retrieve(self, query, top_k):
            return hits

    class LLM:
        provider, model = "gemini", "test"

        def generate(self, system, user, temperature=0.0):
            prompts.append(user)
            return LLMOutput(text="婚假十四日。[1]", provider="gemini", model="test")

    answer = Answerer(RetrievalPipeline(Retriever(), None, 5, 5), LLM()).answer("婚假幾天？")

    assert "婚假十四日" in prompts[0]
    assert "婚假八日" not in prompts[0]
    assert answer.sources[0]["content"] == "勞工結婚者給予婚假十四日，工資照給。"
    assert answer.sources[0]["last_amended"] == "20260930"


def test_every_entry_targets_text_in_the_audited_snapshot_and_is_announced():
    snapshot = json.loads(
        (SAMPLE.parents[2] / "release" / "corpus_snapshot.json").read_text(encoding="utf-8")
    )
    versions = {law["name"]: law["last_amended"] for law in snapshot["laws"]}

    assert all(versions[item.law] == item.indexed_version for item in AMENDMENTS)
    assert {item.law for item in AMENDMENTS} == {item.law for item in AMENDED_ARTICLES}
    assert CHECKED_ON == AMENDMENTS_CHECKED_ON
