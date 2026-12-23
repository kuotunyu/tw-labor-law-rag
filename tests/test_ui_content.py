import json
from pathlib import Path

from ui.content import (
    AMENDED_ARTICLES,
    BYOK_PRIVACY_POINTS,
    EXAMPLE_QUESTIONS,
    KNOWLEDGE_BASE,
    amendment_notices,
    examples_by_category,
)

PROJECT_ROOT = Path(__file__).parents[1]


def test_public_knowledge_summary_tracks_the_release_snapshot():
    snapshot = json.loads(
        (PROJECT_ROOT / "release/corpus_snapshot.json").read_text(encoding="utf-8")
    )

    assert KNOWLEDGE_BASE.snapshot_date == snapshot["snapshot_date"]
    assert KNOWLEDGE_BASE.laws == snapshot["law_count"] == 15
    assert KNOWLEDGE_BASE.articles == snapshot["article_count"] == 884


def test_amended_articles_exist_in_the_snapshot():
    snapshot = json.loads(
        (PROJECT_ROOT / "release/corpus_article_snapshot.json").read_text(encoding="utf-8")
    )
    articles = {
        (law["name"], item["article"]) for law in snapshot["laws"] for item in law["articles"]
    }

    assert AMENDED_ARTICLES
    assert all((item.law, item.article) in articles for item in AMENDED_ARTICLES)


def test_only_answers_citing_an_amended_article_get_a_notice():
    marriage_leave = {"doc": "勞工請假規則", "article": "第 2 條"}

    (notice,) = amendment_notices([marriage_leave, marriage_leave])

    assert "14 日" in notice
    assert amendment_notices([{"doc": "勞工請假規則", "article": "第 4 條"}]) == ()
    assert amendment_notices([{"doc": "勞動基準法", "article": "第 2 條"}]) == ()
    assert amendment_notices([{}]) == ()


def test_examples_are_unique_grouped_and_cover_the_demo_journey():
    grouped = examples_by_category()

    assert len(EXAMPLE_QUESTIONS) == 5
    assert set(grouped) == {"工時", "請假", "離職與欠薪", "資遣費", "安全拒答"}
    assert tuple(item for items in grouped.values() for item in items) == EXAMPLE_QUESTIONS
    assert len({item.id for item in EXAMPLE_QUESTIONS}) == len(EXAMPLE_QUESTIONS)
    assert all(item.title.strip() and item.question.strip() for item in EXAMPLE_QUESTIONS)


def test_byok_privacy_points_explain_storage_and_cost_ownership():
    assert BYOK_PRIVACY_POINTS == (
        "API Key 只保留在目前瀏覽器工作階段",
        "不寫入檔案或聊天紀錄",
        "模型費用由 API Key 持有人承擔",
    )
