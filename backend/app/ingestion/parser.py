import io
from dataclasses import dataclass
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pypdf import PdfReader


@dataclass
class ParsedPage:
    page_number: int | None
    text: str
    start_offset: int
    end_offset: int


def parse_document_bytes(
    content: bytes, filename: str
) -> tuple[str, list[ParsedPage]]:
    """Parse PDF, DOCX, HTML, Markdown, or TXT into full text and page spans."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return _parse_pdf(content)
    if lower.endswith(".docx"):
        return _parse_docx(content)
    if lower.endswith(".html") or lower.endswith(".htm"):
        return _parse_html(content)
    text = content.decode("utf-8", errors="replace")
    return text, [ParsedPage(page_number=1, text=text, start_offset=0, end_offset=len(text))]


def _parse_pdf(content: bytes) -> tuple[str, list[ParsedPage]]:
    reader = PdfReader(io.BytesIO(content))
    pages: list[ParsedPage] = []
    full_parts: list[str] = []
    cursor = 0
    for idx, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        start = cursor
        end = start + len(page_text)
        pages.append(
            ParsedPage(
                page_number=idx,
                text=page_text,
                start_offset=start,
                end_offset=end,
            )
        )
        full_parts.append(page_text)
        cursor = end + 1  # +1 for newline join
    return "\n".join(full_parts), pages


def _parse_docx(content: bytes) -> tuple[str, list[ParsedPage]]:
    doc = DocxDocument(io.BytesIO(content))
    blocks: list[str] = []
    for p in doc.paragraphs:
        if p.text.strip():
            blocks.append(p.text.strip())
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))
    full_text = "\n\n".join(blocks)
    return full_text, [
        ParsedPage(page_number=1, text=full_text, start_offset=0, end_offset=len(full_text))
    ]


def _parse_html(content: bytes) -> tuple[str, list[ParsedPage]]:
    soup = BeautifulSoup(content.decode("utf-8", errors="replace"), "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    lines = [line.strip() for line in soup.get_text(separator="\n").splitlines() if line.strip()]
    full_text = "\n".join(lines)
    return full_text, [
        ParsedPage(page_number=1, text=full_text, start_offset=0, end_offset=len(full_text))
    ]
