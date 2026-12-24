import uuid
from typing import Any
from sqlalchemy.orm import Session

from app.models.db import (
    ChunkRecord,
    DocumentRecord,
    EvaluationRunRecord,
    QueryExecutionRecord,
    RuleRecord,
)
from app.models.schemas import (
    DocumentChunk,
    DocumentMetadata,
    EvidenceItem,
    EvidenceType,
    ExtractedRule,
    QueryResponse,
    SourceSpan,
)
from app.retrieval.hybrid_retriever import RetrievedChunk


class EvidenceRepository:
    """Persistent repository for documents, chunks, rules, evidence, and query traces."""

    def save_document(
        self,
        db: Session,
        metadata: DocumentMetadata,
        raw_text: str,
        filename: str,
        chunks: list[DocumentChunk],
        rules: list[ExtractedRule],
    ) -> None:
        existing = db.get(DocumentRecord, metadata.document_id)
        if existing:
            db.delete(existing)
            db.flush()

        doc_rec = DocumentRecord(
            id=metadata.document_id,
            title=metadata.title,
            doc_type=metadata.doc_type,
            filename=filename,
            publication_date=metadata.publication_date,
            effective_from=metadata.effective_from,
            effective_to=metadata.effective_to,
            authority=metadata.authority,
            organizational_scope=metadata.organizational_scope,
            version=metadata.version,
            language=metadata.language,
            access_scope=metadata.access_scope,
            status="INGESTED",
            raw_text=raw_text,
        )
        db.add(doc_rec)

        for chunk in chunks:
            db.add(
                ChunkRecord(
                    id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    text=chunk.text,
                    page=chunk.source_span.page,
                    section=chunk.source_span.section,
                    article=chunk.source_span.article,
                    paragraph=chunk.source_span.paragraph,
                    start_offset=chunk.source_span.start_offset,
                    end_offset=chunk.source_span.end_offset,
                    metadata_json=chunk.metadata.model_dump(),
                )
            )

        for rule in rules:
            db.add(
                RuleRecord(
                    id=rule.rule_id,
                    document_id=rule.source_document_id,
                    rule_text=rule.rule_text,
                    rule_type=rule.rule_type,
                    conditions_json=[c.model_dump() for c in rule.conditions],
                    exceptions_json=[e.model_dump() for e in rule.exceptions],
                    scope_json=rule.scope,
                    effective_from=rule.effective_from,
                    effective_to=rule.effective_to,
                    source_span_json=rule.source_span.model_dump(),
                    extraction_confidence=rule.extraction_confidence,
                    human_review_required=rule.human_review_required,
                    provenance=rule.provenance,
                )
            )
        db.commit()

    def list_documents(self, db: Session) -> list[dict[str, Any]]:
        docs = db.query(DocumentRecord).order_by(DocumentRecord.created_at.desc()).all()
        output: list[dict[str, Any]] = []
        for d in docs:
            chunk_count = (
                db.query(ChunkRecord).filter(ChunkRecord.document_id == d.id).count()
            )
            rule_count = (
                db.query(RuleRecord).filter(RuleRecord.document_id == d.id).count()
            )
            output.append(
                {
                    "document_id": d.id,
                    "title": d.title,
                    "doc_type": d.doc_type,
                    "filename": d.filename,
                    "language": d.language,
                    "effective_from": d.effective_from,
                    "effective_to": d.effective_to,
                    "authority": d.authority,
                    "organizational_scope": d.organizational_scope,
                    "version": d.version,
                    "access_scope": d.access_scope,
                    "status": d.status,
                    "chunk_count": chunk_count,
                    "rule_count": rule_count,
                    "created_at": d.created_at.isoformat() if d.created_at else None,
                }
            )
        return output

    def delete_document(self, db: Session, document_id: str) -> bool:
        doc = db.get(DocumentRecord, document_id)
        if not doc:
            return False
        db.delete(doc)
        db.commit()
        return True

    def load_all_chunks(self, db: Session) -> list[DocumentChunk]:
        records = db.query(ChunkRecord).all()
        chunks: list[DocumentChunk] = []
        for r in records:
            meta = DocumentMetadata.model_validate(r.metadata_json)
            chunks.append(
                DocumentChunk(
                    chunk_id=r.id,
                    document_id=r.document_id,
                    text=r.text,
                    source_span=SourceSpan(
                        page=r.page,
                        section=r.section,
                        article=r.article,
                        paragraph=r.paragraph,
                        start_offset=r.start_offset,
                        end_offset=r.end_offset,
                    ),
                    metadata=meta,
                )
            )
        return chunks

    def get_rules_for_document(self, db: Session, document_id: str) -> list[ExtractedRule]:
        rows = db.query(RuleRecord).filter(RuleRecord.document_id == document_id).all()
        return [self._row_to_rule(r) for r in rows]

    def get_all_rules(self, db: Session) -> list[ExtractedRule]:
        rows = db.query(RuleRecord).all()
        return [self._row_to_rule(r) for r in rows]

    def _row_to_rule(self, r: RuleRecord) -> ExtractedRule:
        return ExtractedRule(
            rule_id=r.id,
            rule_text=r.rule_text,
            rule_type=r.rule_type,
            conditions=r.conditions_json or [],
            exceptions=r.exceptions_json or [],
            scope=r.scope_json or {},
            effective_from=r.effective_from,
            effective_to=r.effective_to,
            source_document_id=r.document_id,
            source_span=SourceSpan.model_validate(r.source_span_json or {}),
            extraction_confidence=r.extraction_confidence,
            human_review_required=r.human_review_required,
            provenance=r.provenance,
        )

    def save_query_execution(self, db: Session, resp: QueryResponse) -> None:
        rec = QueryExecutionRecord(
            id=resp.query_id,
            query_text=resp.query,
            language=resp.case_analysis.language,
            case_analysis_json=resp.case_analysis.model_dump(),
            answer_json=resp.answer.model_dump(),
            obligations_json=[o.model_dump() for o in resp.obligations],
            evidence_json=[e.model_dump() for e in resp.evidence],
            trace_json=[t.model_dump() for t in resp.trace],
            metrics_json=resp.metrics,
        )
        db.add(rec)
        db.commit()

    def get_query_execution(self, db: Session, query_id: str) -> QueryExecutionRecord | None:
        return db.get(QueryExecutionRecord, query_id)

    def save_evaluation_run(
        self,
        db: Session,
        run_id: str,
        dataset_name: str,
        config: dict[str, Any],
        results: dict[str, Any],
        status: str = "COMPLETED",
    ) -> None:
        rec = db.get(EvaluationRunRecord, run_id)
        if rec:
            rec.status = status
            rec.results_json = results
        else:
            rec = EvaluationRunRecord(
                id=run_id,
                dataset_name=dataset_name,
                status=status,
                config_json=config,
                results_json=results,
            )
            db.add(rec)
        db.commit()

    def list_evaluation_runs(self, db: Session) -> list[dict[str, Any]]:
        rows = (
            db.query(EvaluationRunRecord)
            .order_by(EvaluationRunRecord.created_at.desc())
            .all()
        )
        return [
            {
                "run_id": r.id,
                "dataset_name": r.dataset_name,
                "status": r.status,
                "config": r.config_json,
                "results": r.results_json,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]

    @staticmethod
    def to_evidence_item(
        retrieved: RetrievedChunk,
        evidence_type: EvidenceType = EvidenceType.CONTEXT,
        related_rule_ids: list[str] | None = None,
        obligation_ids: list[str] | None = None,
    ) -> EvidenceItem:
        return EvidenceItem(
            evidence_id=f"EV_{retrieved.chunk.chunk_id}_{uuid.uuid4().hex[:5]}",
            document_id=retrieved.chunk.document_id,
            document_title=retrieved.chunk.metadata.title,
            text=retrieved.chunk.text,
            source_span=retrieved.chunk.source_span,
            related_rule_ids=related_rule_ids or [],
            evidence_type=evidence_type,
            retrieval_method=retrieved.retrieval_method,
            similarity_score=retrieved.hybrid_score,
            rerank_score=retrieved.rerank_score,
            associated_obligation_ids=obligation_ids or [],
            validation_status="VERIFIED_SOURCE",
            provenance={
                "chunk_id": retrieved.chunk.chunk_id,
                "dense_score": retrieved.dense_score,
                "sparse_score": retrieved.sparse_score,
                "effective_from": retrieved.chunk.metadata.effective_from,
                "effective_to": retrieved.chunk.metadata.effective_to,
                "authority": retrieved.chunk.metadata.authority,
                "organizational_scope": retrieved.chunk.metadata.organizational_scope,
            },
        )
