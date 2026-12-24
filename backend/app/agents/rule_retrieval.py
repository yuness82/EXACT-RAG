from typing import Any

from app.evidence.repository import EvidenceRepository
from app.extraction.rule_extractor import extract_rules_from_chunks
from app.models.schemas import CaseAnalysis, EvidenceItem, EvidenceType, ExtractedRule
from app.retrieval.hybrid_retriever import HybridRetriever


class RuleRetrievalAgent:
    """Agent 2: Performs hybrid retrieval + reranking to identify candidate rules."""

    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever

    async def run(
        self,
        query: str,
        case_analysis: CaseAnalysis,
        access_scopes: list[str] | None = None,
        top_k: int | None = None,
        metadata_filters: dict[str, Any] | None = None,
    ) -> tuple[list[ExtractedRule], list[EvidenceItem], list[str]]:
        search_queries = [query]
        if case_analysis.entities:
            expanded = f"{query} {' '.join(case_analysis.entities[:4])}"
            if expanded != query:
                search_queries.append(expanded)

        seen_chunks: set[str] = set()
        retrieved_chunks = []
        for q in search_queries[:2]:
            hits = self.retriever.search(
                query=q,
                top_k=top_k,
                access_scopes=access_scopes,
                metadata_filters=metadata_filters,
                mode="hybrid_rerank",
            )
            for h in hits:
                if h.chunk.chunk_id not in seen_chunks:
                    seen_chunks.add(h.chunk.chunk_id)
                    retrieved_chunks.append(h)

        raw_chunks = [h.chunk for h in retrieved_chunks]
        candidate_rules = extract_rules_from_chunks(raw_chunks)

        evidence_items: list[EvidenceItem] = []
        for h in retrieved_chunks:
            matching_rule_ids = [
                r.rule_id
                for r in candidate_rules
                if r.source_document_id == h.chunk.document_id
                and r.source_span.start_offset == h.chunk.source_span.start_offset
            ]
            evidence_items.append(
                EvidenceRepository.to_evidence_item(
                    h,
                    evidence_type=(
                        EvidenceType.SUPPORTING_RULE
                        if matching_rule_ids
                        else EvidenceType.CONTEXT
                    ),
                    related_rule_ids=matching_rule_ids,
                )
            )

        return candidate_rules, evidence_items, search_queries[:2]
