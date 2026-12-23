"""Stable presentation content for the public portfolio interface."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KnowledgeBaseSummary:
    """Public, non-secret facts about the audited knowledge base."""

    snapshot_date: str
    laws: int
    articles: int


@dataclass(frozen=True)
class AmendedArticle:
    """An article that changed after the audited snapshot was taken."""

    law: str
    article: str
    notice: str


@dataclass(frozen=True)
class ExampleQuestion:
    """One curated question that still uses the production query path."""

    id: str
    category: str
    title: str
    question: str


KNOWLEDGE_BASE = KnowledgeBaseSummary("2026-08-29", 15, 884)

# Checked against law.moj.gov.tw on AMENDMENTS_CHECKED_ON. Remove an entry once
# the snapshot and index contain the amended text.
AMENDMENTS_CHECKED_ON = "2026-12-23"
AMENDED_ARTICLES = (
    AmendedArticle(
        "勞工請假規則",
        "第 2 條",
        "婚假已由 8 日改為 14 日，工資照給（2026-09-30 修正，2026-10-01 施行）。",
    ),
)

BYOK_PRIVACY_POINTS = (
    "API Key 只保留在目前瀏覽器工作階段",
    "不寫入檔案或聊天紀錄",
    "模型費用由 API Key 持有人承擔",
)

EXAMPLE_QUESTIONS = (
    ExampleQuestion(
        "hours",
        "工時",
        "每日與每週工時",
        "勞工每天和每週的正常工作時間上限是多少？",
    ),
    ExampleQuestion(
        "sick-leave",
        "請假",
        "普通傷病假",
        "一年最多可以請幾天病假？請病假薪水怎麼算？",
    ),
    ExampleQuestion(
        "wage-arrears",
        "離職與欠薪",
        "欠薪立即離職",
        "公司一直拖欠薪水，我可以不經預告直接離職嗎？這樣還能拿到資遣費嗎？",
    ),
    ExampleQuestion(
        "severance",
        "資遣費",
        "新舊制比較",
        "適用勞退新制的勞工被資遣時，資遣費怎麼計算？和舊制有什麼不同？",
    ),
    ExampleQuestion(
        "refusal",
        "安全拒答",
        "知識庫外問題",
        "著作權的保護期間是幾年？",
    ),
)


def amendment_notices(sources: list[dict]) -> tuple[str, ...]:
    """Return a notice for every cited article that is out of date in the snapshot."""
    cited = {(str(src.get("doc", "")), str(src.get("article", ""))) for src in sources}
    return tuple(
        f"{item.law}{item.article}在知識庫快照之後已修正：{item.notice}"
        "上面的回答依舊條文產生，請以全國法規資料庫的現行條文為準。"
        for item in AMENDED_ARTICLES
        if (item.law, item.article) in cited
    )


def examples_by_category() -> dict[str, tuple[ExampleQuestion, ...]]:
    """Group examples by category while preserving their display order."""
    grouped: dict[str, list[ExampleQuestion]] = {}
    for item in EXAMPLE_QUESTIONS:
        grouped.setdefault(item.category, []).append(item)
    return {category: tuple(items) for category, items in grouped.items()}
