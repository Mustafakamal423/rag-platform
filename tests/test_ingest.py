import io

import pytest
from docx import Document
from openpyxl import Workbook

from app import ingest
from app.models import Block
from tests.conftest import minimal_pdf


def test_chunks_never_cross_sections_and_respect_size():
    blocks = [Block("Alpha sentence one. " * 60, section="A"), Block("Beta sentence two. " * 60, section="B")]
    chunks = ingest.chunk_blocks(blocks, max_words=50, overlap_words=10)
    assert {c.section for c in chunks} == {"A", "B"}
    assert all(len(c.text.split()) <= 50 for c in chunks)
    assert all(("Alpha" in c.text) != ("Beta" in c.text) for c in chunks)


def test_overlap_repeats_the_tail_of_the_previous_chunk():
    text = " ".join(f"Sentence number {i} is here." for i in range(40))
    chunks = ingest.chunk_blocks([Block(text)], max_words=40, overlap_words=12)
    assert len(chunks) > 2
    for before, after in zip(chunks, chunks[1:]):
        assert before.text.split(". ")[-1].strip() in after.text or before.text.split(".")[-2].strip() in after.text


def test_giant_unpunctuated_text_is_hard_split():
    chunks = ingest.chunk_blocks([Block("word " * 1000)], max_words=100, overlap_words=10)
    assert len(chunks) == 10 and all(len(c.text.split()) <= 100 for c in chunks)


def test_no_empty_chunk_at_the_end():
    chunks = ingest.chunk_blocks([Block("One short sentence here.")], max_words=50)
    assert [c.text for c in chunks] == ["One short sentence here."]


def test_markdown_sections():
    blocks = ingest.parse_text(b"# Leave\nTwenty five days.\n\n## Sick\nSee a doctor.")
    assert [(b.section, b.text) for b in blocks] == [("Leave", "Twenty five days."), ("Sick", "See a doctor.")]


def test_pdf_pages_are_kept():
    blocks, kind = ingest.parse("policy.pdf", minimal_pdf("Expense claims need a receipt"))
    assert kind == "pdf" and blocks[0].page == 1 and "receipt" in blocks[0].text


def test_docx_headings_and_tables():
    doc = Document()
    doc.add_heading("Travel", level=1)
    doc.add_paragraph("Book flights through the portal.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text, table.cell(1, 0).text, table.cell(1, 1).text = "City", "Limit", "Paris", "200"
    buffer = io.BytesIO()
    doc.save(buffer)
    blocks, _ = ingest.parse("travel.docx", buffer.getvalue())
    assert blocks[0].section == "Travel" and "portal" in blocks[0].text
    assert "Paris | 200" in blocks[1].text


def test_xlsx_rows_keep_their_headers():
    book = Workbook()
    sheet = book.active
    sheet.title = "Limits"
    sheet.append(["City", "Daily limit"])
    sheet.append(["Paris", 200])
    buffer = io.BytesIO()
    book.save(buffer)
    blocks, _ = ingest.parse("limits.xlsx", buffer.getvalue())
    assert "City: Paris; Daily limit: 200" in blocks[0].text and blocks[0].section == "Sheet Limits"


def test_html_extracts_sections_and_ignores_scripts():
    html = b"<html><title>FAQ</title><script>evil()</script><h2>Refunds</h2><p>Refunds take 5 days.</p></html>"
    blocks, title = ingest.parse_html(html)
    assert title == "FAQ" and blocks[0].section == "Refunds" and "evil" not in blocks[0].text


@pytest.mark.parametrize("url", ["http://127.0.0.1/", "http://localhost:8000/", "http://169.254.169.254/latest/",
                                 "http://10.0.0.5/", "file:///etc/passwd", "ftp://example.com/x"])
def test_ssrf_guard_blocks_internal_and_non_http_urls(url):
    with pytest.raises(ValueError):
        ingest.fetch_url(url)


def test_unsupported_file_type_is_rejected():
    with pytest.raises(ValueError):
        ingest.parse("malware.exe", b"MZ")


def test_short_paragraphs_in_one_section_share_a_chunk():
    blocks = [Block("Returns are free.", section="Refunds"), Block("Send the item within 30 days", section="Refunds"),
              Block("Money arrives in a week.", section="Refunds"), Block("We ship on Mondays.", section="Shipping")]
    chunks = ingest.chunk_blocks(blocks)
    assert [c.section for c in chunks] == ["Refunds", "Shipping"]
    assert chunks[0].text == "Returns are free.\nSend the item within 30 days\nMoney arrives in a week."


@pytest.mark.parametrize("address", ["100.64.0.1", "::ffff:127.0.0.1", "192.0.2.1", "0.0.0.0", "224.0.0.1"])
def test_ssrf_guard_allows_only_public_addresses(address, monkeypatch):
    monkeypatch.setattr(ingest.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", (address, 80))])
    with pytest.raises(ValueError):
        ingest.fetch_url("http://sneaky.example/")


def test_the_checked_address_is_the_one_connected_to(monkeypatch):
    """A DNS server that changes its answer must not get a second lookup."""
    lookups, connected = [], []

    def resolve(host, port, *a, **k):
        lookups.append(host)
        return [(2, 1, 6, "", ("93.184.216.34" if len(lookups) == 1 else "127.0.0.1", port))]

    def refuse(target, *a, **k):
        connected.append(target[0])
        raise OSError("stop here")

    monkeypatch.setattr(ingest.socket, "getaddrinfo", resolve)
    monkeypatch.setattr(ingest.socket, "create_connection", refuse)
    with pytest.raises(OSError):
        ingest.fetch_url("http://rebind.example/")
    assert connected == ["93.184.216.34"] and len(lookups) == 1
