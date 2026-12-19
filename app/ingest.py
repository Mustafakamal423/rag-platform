"""Document parsing and structure-aware chunking for PDF, DOCX, XLSX, web pages and text."""
import io
import ipaddress
import re
import socket
import urllib.parse
import urllib.request
from html.parser import HTMLParser

from . import config
from .models import Block, Chunk

MAX_WEB_BYTES = 5 * 1024 * 1024


# ---------- parsers: each returns a list of Block ----------

def parse_pdf(data):
    from pypdf import PdfReader
    blocks = []
    for number, page in enumerate(PdfReader(io.BytesIO(data)).pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            blocks.append(Block(text=text, page=number))
    return blocks


def parse_docx(data):
    from docx import Document
    doc = Document(io.BytesIO(data))
    blocks, section = [], ""
    for element in doc.element.body.iterchildren():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag == "p":
            from docx.text.paragraph import Paragraph
            paragraph = Paragraph(element, doc)
            text = paragraph.text.strip()
            if not text:
                continue
            if (paragraph.style.name or "").lower().startswith(("heading", "title")):
                section = text
            else:
                blocks.append(Block(text=text, section=section))
        elif tag == "tbl":
            from docx.table import Table
            rows = [" | ".join(c.text.strip() for c in row.cells) for row in Table(element, doc).rows]
            if rows:
                blocks.append(Block(text="\n".join(rows), section=section))
    return blocks


def parse_xlsx(data, rows_per_block=25):
    """Each block repeats the header row, so a chunk is understandable on its own."""
    from openpyxl import load_workbook
    blocks = []
    book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    for sheet in book.worksheets:
        rows = [r for r in sheet.iter_rows(values_only=True) if any(c is not None for c in r)]
        if not rows:
            continue
        header = [str(c) if c is not None else f"col{i + 1}" for i, c in enumerate(rows[0])]
        for start in range(1, len(rows), rows_per_block):
            lines = ["; ".join(f"{h}: {v}" for h, v in zip(header, row) if v is not None)
                     for row in rows[start:start + rows_per_block]]
            blocks.append(Block(text="\n".join(lines), section=f"Sheet {sheet.title}"))
    return blocks


def parse_text(data):
    """Plain text and Markdown: headings (#) start new sections."""
    blocks, section, buffer = [], "", []

    def flush():
        if buffer:
            blocks.append(Block(text="\n".join(buffer).strip(), section=section))
            buffer.clear()

    for line in data.decode("utf-8", "replace").splitlines():
        heading = re.match(r"^#{1,4}\s+(.*)", line)
        if heading:
            flush()
            section = heading.group(1).strip()
        elif line.strip():
            buffer.append(line)
        else:
            flush()
    flush()
    return [b for b in blocks if b.text]


class _Html(HTMLParser):
    SKIP = {"script", "style", "noscript", "nav", "footer", "header", "svg", "form"}

    def __init__(self):
        super().__init__()
        self.blocks, self.section, self.buffer, self.skip, self.in_heading, self.title = [], "", [], 0, False, ""
        self._in_title = False

    def flush(self):
        text = re.sub(r"\s+", " ", " ".join(self.buffer)).strip()
        if text:
            self.blocks.append(Block(text=text, section=self.section))
        self.buffer = []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in ("h1", "h2", "h3"):
            self.flush()
            self.in_heading = True
            self.section = ""
        elif tag in ("p", "li", "tr", "div", "br"):
            self.flush()

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in ("h1", "h2", "h3"):
            self.in_heading = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif self.skip:
            return
        elif self.in_heading:
            self.section = (self.section + " " + data).strip()
        elif data.strip():
            self.buffer.append(data.strip())


def parse_html(data):
    parser = _Html()
    parser.feed(data.decode("utf-8", "replace"))
    parser.flush()
    return parser.blocks, re.sub(r"\s+", " ", parser.title).strip()


def _assert_public_url(url):
    """SSRF guard: only http(s), and never a private, loopback or link-local address."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("only http(s) URLs are allowed")
    for info in socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)):
        address = ipaddress.ip_address(info[4][0])
        if address.is_private or address.is_loopback or address.is_link_local or address.is_reserved \
                or address.is_multicast:
            raise ValueError("URL resolves to a non-public address")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # redirects could point at an internal address, so each hop must be re-validated by the caller


def fetch_url(url, max_hops=3):
    for _ in range(max_hops + 1):
        _assert_public_url(url)
        opener = urllib.request.build_opener(_NoRedirect)
        request = urllib.request.Request(url, headers={"User-Agent": "knowledge-platform/1.0"})
        try:
            with opener.open(request, timeout=20) as response:
                return response.read(MAX_WEB_BYTES + 1)[:MAX_WEB_BYTES]
        except urllib.error.HTTPError as error:
            if error.code in (301, 302, 303, 307, 308) and error.headers.get("Location"):
                url = urllib.parse.urljoin(url, error.headers["Location"])
                continue
            raise
    raise ValueError("too many redirects")


PARSERS = {".pdf": parse_pdf, ".docx": parse_docx, ".xlsx": parse_xlsx, ".txt": parse_text, ".md": parse_text}


def parse(filename, data):
    extension = "." + filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if extension not in PARSERS:
        raise ValueError(f"unsupported file type: {extension or 'none'}")
    return PARSERS[extension](data), extension.lstrip(".")


# ---------- chunking ----------

def _split_sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+", text) if s.strip()]


def chunk_blocks(blocks, max_words=config.CHUNK_WORDS, overlap_words=config.CHUNK_OVERLAP_WORDS):
    """Greedy packing of whole sentences up to max_words.

    A chunk never crosses a section or page boundary, so a citation always points at one place.
    The tail of the previous chunk is repeated at the start of the next one so an answer that sits on a
    boundary is still retrievable.
    """
    chunks = []
    for block in blocks:
        current, count, fresh = [], 0, 0   # fresh = sentences added since the last chunk was emitted

        def emit():
            chunks.append(Chunk(text=" ".join(current).strip(), page=block.page, section=block.section,
                                ord=len(chunks)))

        for sentence in _split_sentences(block.text):
            while len(sentence.split()) > max_words:  # one huge "sentence" (tables, logs): hard-split it
                parts = sentence.split()
                head, sentence = " ".join(parts[:max_words]), " ".join(parts[max_words:])
                if fresh:
                    emit()
                current, count, fresh = [], 0, 0
                chunks.append(Chunk(text=head, page=block.page, section=block.section, ord=len(chunks)))
            words = len(sentence.split())
            if count + words > max_words and fresh:
                emit()
                tail, size = [], 0
                for previous in reversed(current):
                    size += len(previous.split())
                    if size > overlap_words:
                        break
                    tail.insert(0, previous)
                current, count, fresh = tail, sum(len(t.split()) for t in tail), 0
            current.append(sentence)
            count += words
            fresh += 1
        if fresh:
            emit()
    return chunks
