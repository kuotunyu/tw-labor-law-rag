import io
import json
import zipfile
from pathlib import Path

import pytest
from pypdf.errors import PyPdfError

from rag.ingestion.loader import load_corpus, load_file, load_law_json, load_markdown
from scripts import download_corpus

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"


@pytest.fixture
def sample_law() -> Path:
    path = SAMPLE_DIR / "勞工請假規則.json"
    if not path.exists():
        pytest.skip("sample corpus not present; run scripts/download_corpus.py")
    return path


def test_load_law_json(sample_law):
    units = load_law_json(sample_law)
    assert units, "sample law should yield units"
    first = units[0]
    assert first.doc_title == "勞工請假規則"
    assert first.article_no.startswith("第")
    assert "婚假" in units[1].text or "婚假" in first.text
    # No deleted-article placeholders.
    assert all("刪除" not in u.text or len(u.text) > 10 for u in units)


def test_law_loader_preserves_public_provenance(tmp_path):
    law_path = tmp_path / "測試法.json"
    law_path.write_text(
        """{
          "name": "測試法",
          "url": "https://law.moj.gov.tw/LawClass/LawAll.aspx?pcode=N0000001",
          "last_amended": "20260121",
          "effective_date": "20260123",
          "articles": [{"no": "第 1 條", "content": "測試內容。"}]
        }""",
        encoding="utf-8",
    )

    unit = load_law_json(law_path)[0]

    assert unit.source_url == "https://law.moj.gov.tw/LawClass/LawAll.aspx?pcode=N0000001"
    assert unit.last_amended == "20260121"
    assert unit.effective_date == "20260123"


def test_load_corpus_directory():
    if not SAMPLE_DIR.exists():
        pytest.skip("sample corpus not present")
    units = load_corpus(SAMPLE_DIR)
    titles = {u.doc_title for u in units}
    assert "勞工請假規則" in titles
    assert "勞動基準法施行細則" in titles


@pytest.mark.parametrize(
    "article",
    [
        {"no": 1, "chapter": "", "content": "內容"},
        {"no": "第 1 條", "chapter": None, "content": "內容"},
        {"no": "第 1 條", "chapter": "", "content": 123},
    ],
)
def test_law_loader_rejects_non_string_article_fields_without_attribute_error(
    tmp_path: Path, article
):
    path = tmp_path / "broken-law.json"
    path.write_text(
        json.dumps({"name": "測試法", "articles": [article]}, ensure_ascii=False),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="law article"):
        load_law_json(path)


def test_load_markdown(tmp_path):
    md = tmp_path / "說明.md"
    md.write_text(
        "# 總則\n前言文字。\n## 定義\n本文件所稱勞工。\n## 適用\n適用全體。\n# 附則\n結尾。",
        encoding="utf-8",
    )
    units = load_markdown(md)
    assert [u.chapter for u in units] == ["總則", "總則 > 定義", "總則 > 適用", "附則"]
    assert units[1].text == "本文件所稱勞工。"


def test_load_file_rejects_unknown_suffix(tmp_path):
    weird = tmp_path / "x.docx"
    weird.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError):
        load_file(weird)


def make_dump_zip(xml: str | None, *, member: str = "laws.xml") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if xml is None:
            zf.writestr("README.txt", "not a corpus")
        else:
            zf.writestr(member, xml)
    return buffer.getvalue()


def make_crc_corrupt_dump_zip() -> bytes:
    xml = "<laws><法規 /></laws>"
    corrupt_member = b"corrupt member payload"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("laws.xml", xml)
        zf.writestr("corrupt.bin", corrupt_member)
    payload = bytearray(buffer.getvalue())
    content_start = payload.index(corrupt_member)
    payload[content_start] ^= 1
    return bytes(payload)


class FakeStreamResponse:
    def __init__(self, payload: bytes):
        self.payload = payload
        self.headers = {"content-length": str(len(payload))}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def raise_for_status(self) -> None:
        return None

    def iter_bytes(self, chunk_size: int):
        yield self.payload


def test_validate_dump_zip_accepts_law_xml(tmp_path):
    path = tmp_path / "valid.zip"
    path.write_bytes(
        make_dump_zip(
            "<法規資料><法規><法規名稱>勞動基準法</法規名稱></法規></法規資料>"
        )
    )

    assert download_corpus.validate_dump_zip(path) == "laws.xml"


def test_validate_dump_zip_rejects_xml_entities(tmp_path):
    path = tmp_path / "entity.zip"
    path.write_bytes(
        make_dump_zip(
            "<!DOCTYPE 法規資料 [<!ENTITY injected '勞動基準法'>]>"
            "<法規資料><法規><法規名稱>&injected;</法規名稱></法規></法規資料>"
        )
    )

    with pytest.raises(download_corpus.CorpusArchiveError, match="unsafe XML"):
        download_corpus.validate_dump_zip(path)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b"not a zip", "ZIP"),
        (make_crc_corrupt_dump_zip(), "CRC"),
        (make_dump_zip(None), "XML"),
        (make_dump_zip("<法規資料></法規資料>"), "法規"),
        (make_dump_zip("<法規資料>"), "XML"),
        (make_dump_zip("<法規資料><法規 /></法規資料"), "XML"),
    ],
)
def test_validate_dump_zip_rejects_invalid_archives(tmp_path, payload, message):
    path = tmp_path / "invalid.zip"
    path.write_bytes(payload)

    with pytest.raises(download_corpus.CorpusArchiveError, match=message):
        download_corpus.validate_dump_zip(path)


def test_download_dump_skips_http_only_for_valid_cache(tmp_path, monkeypatch):
    payload = make_dump_zip("<法規資料><法規 /></法規資料>")
    path = tmp_path / "chlaw_acts.zip"
    path.write_bytes(payload)
    monkeypatch.setattr(download_corpus, "RAW_DIR", tmp_path)

    def unexpected_stream(*args, **kwargs):
        raise AssertionError("HTTP must not run for a valid cache")

    monkeypatch.setattr(download_corpus.httpx, "stream", unexpected_stream)

    assert download_corpus.download_dump("acts", "https://example.test") == path


def test_download_dump_replaces_invalid_cache_with_valid_download(tmp_path, monkeypatch):
    replacement = make_dump_zip("<法規資料><法規 /></法規資料>")
    path = tmp_path / "chlaw_acts.zip"
    path.write_bytes(b"invalid cache")
    monkeypatch.setattr(download_corpus, "RAW_DIR", tmp_path)
    monkeypatch.setattr(
        download_corpus.httpx,
        "stream",
        lambda *args, **kwargs: FakeStreamResponse(replacement),
    )

    assert download_corpus.download_dump("acts", "https://example.test") == path
    assert path.read_bytes() == replacement


def test_download_dump_never_overwrites_valid_cache_with_invalid_force_download(
    tmp_path, monkeypatch
):
    original = make_dump_zip("<法規資料><法規 /></法規資料>")
    path = tmp_path / "chlaw_acts.zip"
    path.write_bytes(original)
    monkeypatch.setattr(download_corpus, "RAW_DIR", tmp_path)
    monkeypatch.setattr(
        download_corpus.httpx,
        "stream",
        lambda *args, **kwargs: FakeStreamResponse(b"not a zip"),
    )

    with pytest.raises(download_corpus.CorpusArchiveError):
        download_corpus.download_dump("acts", "https://example.test", force=True)

    assert path.read_bytes() == original
    assert not (tmp_path / "chlaw_acts.part").exists()


def _write_pdf(path: Path, pages: list[str]) -> None:
    """Write a small PDF whose text can only be read through the font's /ToUnicode map."""
    chars = sorted(set("".join(pages)))
    codes = {char: f"{code:04X}" for code, char in enumerate(chars, start=1)}
    mapping = "\n".join(f"<{code}> <{ord(char):04X}>" for char, code in codes.items())
    cmap = (
        "/CIDInit /ProcSet findresource begin\nbegincmap\n"
        "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
        f"{len(chars)} beginbfchar\n{mapping}\nendbfchar\nendcmap"
    )

    def stream(body: str) -> str:
        return f"<< /Length {len(body)} >>\nstream\n{body}\nendstream"

    first_page = 6
    kids = " ".join(f"{first_page + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type0 /BaseFont /Test /Encoding /Identity-H"
        " /DescendantFonts [4 0 R] /ToUnicode 5 0 R >>",
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Test /DW 1000"
        " /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> >>",
        stream(cmap),
    ]
    for i, text in enumerate(pages):
        shown = "".join(codes[char] for char in text)
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842]"
            f" /Resources << /Font << /F1 3 0 R >> >> /Contents {first_page + 2 * i + 1} 0 R >>"
        )
        objects.append(stream(f"BT /F1 12 Tf 50 780 Td <{shown}> Tj ET"))

    data = b"%PDF-1.7\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(data))
        data += f"{number} 0 obj\n{body}\nendobj\n".encode("ascii")
    xref = len(data)
    data += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")
    data += "".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode("ascii")
    data += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n".encode("ascii")
    data += f"startxref\n{xref}\n%%EOF\n".encode("ascii")
    path.write_bytes(data)


def test_load_pdf_reads_chinese_text_page_by_page(tmp_path):
    path = tmp_path / "請假說明.pdf"
    _write_pdf(path, ["勞工結婚者給予婚假八日。", " ", "普通傷病假一年內合計不得超過三十日。"])

    units = load_file(path)

    assert [(unit.chapter, unit.text) for unit in units] == [
        ("第 1 頁", "勞工結婚者給予婚假八日。"),
        ("第 3 頁", "普通傷病假一年內合計不得超過三十日。"),
    ]
    assert {unit.doc_title for unit in units} == {"請假說明"}
    assert {unit.source_path for unit in units} == {str(path)}


def test_load_pdf_rejects_a_file_that_is_not_a_pdf(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_text("not a pdf", encoding="utf-8")

    with pytest.raises(PyPdfError):
        load_file(path)
