import re
import uuid
from app.ingestion.parser import ParsedPage
from app.models.schemas import DocumentChunk, DocumentMetadata, SourceSpan

HEADING_RE = re.compile(
    r"^(#{1,6}\s+.+|(?:Article|Section|Chapter|Clause|Rule)\s+[\dA-Za-z.\-]+.*|(?:ماده|بخش|فصل|تبصره|بند)\s+[\d۰-۹]+.*)$",
    re.I,
)
ARTICLE_RE = re.compile(r"((?:Article|ماده)\s+[\d۰-۹A-Za-z.\-]+)", re.I)
SECTION_RE = re.compile(r"((?:Section|تبصره|بخش|#{1,6})\s*[^\n:]{1,60})", re.I)


def chunk_document(
    full_text: str,
    pages: list[ParsedPage],
    metadata: DocumentMetadata,
    max_chunk_chars: int = 900,
    overlap_paragraphs: int = 1,
) -> list[DocumentChunk]:
    """Structure-aware chunker respecting headings, articles, sections, paragraphs, and tables."""
    if not full_text.strip():
        return []

    raw_blocks = re.split(r"\n\s*\n+", full_text)
    chunks: list[DocumentChunk] = []
    current_section: str | None = None
    current_article: str | None = None

    # Track character offsets accurately
    block_spans: list[tuple[str, int, int]] = []
    search_pos = 0
    for block in raw_blocks:
        stripped = block.strip()
        if not stripped:
            continue
        idx = full_text.find(stripped, search_pos)
        if idx == -1:
            idx = search_pos
        end_idx = idx + len(stripped)
        search_pos = end_idx
        block_spans.append((stripped, idx, end_idx))

    buffer: list[tuple[str, int, int, int]] = []  # (text, start, end, para_idx)
    buffer_len = 0

    def flush_buffer() -> None:
        nonlocal buffer, buffer_len
        if not buffer:
            return
        combined_text = "\n\n".join(b[0] for b in buffer)
        start_off = buffer[0][1]
        end_off = buffer[-1][2]
        para_num = buffer[0][3]
        page_num = _resolve_page(start_off, pages)
        chunk_id = f"{metadata.document_id}_chk_{len(chunks) + 1:04d}_{uuid.uuid4().hex[:6]}"
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                document_id=metadata.document_id,
                text=combined_text,
                source_span=SourceSpan(
                    page=page_num,
                    section=current_section,
                    article=current_article,
                    paragraph=para_num,
                    start_offset=start_off,
                    end_offset=end_off,
                ),
                metadata=metadata,
            )
        )
        if overlap_paragraphs > 0 and len(buffer) > overlap_paragraphs:
            retained = buffer[-overlap_paragraphs:]
            buffer = list(retained)
            buffer_len = sum(len(b[0]) for b in buffer)
        else:
            buffer = []
            buffer_len = 0

    for para_idx, (block, start_off, end_off) in enumerate(block_spans, start=1):
        first_line = block.splitlines()[0].strip()
        is_heading = bool(HEADING_RE.match(first_line))

        if is_heading and buffer:
            flush_buffer()
            buffer = []
            buffer_len = 0

        art_match = ARTICLE_RE.search(first_line)
        if art_match:
            current_article = art_match.group(1).strip()
        sec_match = SECTION_RE.search(first_line)
        if sec_match:
            current_section = sec_match.group(1).strip("# ").strip()

        if buffer_len + len(block) > max_chunk_chars and buffer:
            flush_buffer()

        buffer.append((block, start_off, end_off, para_idx))
        buffer_len += len(block)

    flush_buffer()
    return chunks


def _resolve_page(offset: int, pages: list[ParsedPage]) -> int | None:
    for p in pages:
        if p.start_offset <= offset <= p.end_offset:
            return p.page_number
    return pages[-1].page_number if pages else 1
