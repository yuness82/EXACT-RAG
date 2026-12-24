import uuid
from sqlalchemy.orm import Session

from app.core.text_utils import detect_language
from app.evidence.repository import EvidenceRepository
from app.extraction.rule_extractor import extract_rules_from_chunks
from app.ingestion.chunker import chunk_document
from app.ingestion.parser import parse_document_bytes
from app.models.schemas import DocumentChunk, DocumentMetadata, ExtractedRule
from app.retrieval.hybrid_retriever import HybridRetriever


class IngestionService:
    """Coordinates document parsing, structure-aware chunking, rule extraction, and indexing."""

    def __init__(
        self,
        retriever: HybridRetriever,
        repository: EvidenceRepository | None = None,
    ):
        self.retriever = retriever
        self.repository = repository or EvidenceRepository()

    def ingest_bytes(
        self,
        db: Session,
        content: bytes,
        filename: str,
        title: str | None = None,
        document_id: str | None = None,
        doc_type: str = "policy",
        publication_date: str | None = None,
        effective_from: str | None = None,
        effective_to: str | None = None,
        authority: str | None = None,
        organizational_scope: str | None = None,
        version: str | None = None,
        language: str = "auto",
        access_scope: str = "public",
    ) -> tuple[DocumentMetadata, list[DocumentChunk], list[ExtractedRule]]:
        doc_id = document_id or f"DOC_{uuid.uuid4().hex[:8].upper()}"
        full_text, pages = parse_document_bytes(content, filename)
        detected_lang = detect_language(full_text) if language == "auto" else language

        metadata = DocumentMetadata(
            document_id=doc_id,
            title=title or filename,
            doc_type=doc_type,
            publication_date=publication_date,
            effective_from=effective_from,
            effective_to=effective_to,
            authority=authority,
            organizational_scope=organizational_scope,
            version=version,
            language=detected_lang,
            access_scope=access_scope,
        )
        chunks = chunk_document(full_text, pages, metadata)
        rules = extract_rules_from_chunks(chunks)

        self.repository.save_document(
            db=db,
            metadata=metadata,
            raw_text=full_text,
            filename=filename,
            chunks=chunks,
            rules=rules,
        )
        self.retriever.index_chunks(chunks)
        return metadata, chunks, rules
