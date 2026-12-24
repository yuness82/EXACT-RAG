export interface SourceSpan {
  page?: number | null;
  section?: string | null;
  article?: string | null;
  paragraph?: number | null;
  start_offset: number;
  end_offset: number;
}

export interface Citation {
  evidence_id: string;
  document_id: string;
  document_title: string;
  page?: number | null;
  section?: string | null;
  article?: string | null;
  start_offset: number;
  end_offset: number;
  excerpt: string;
}

export interface DefeasibilityObligation {
  obligation_id: string;
  target_rule_id: string;
  obligation_type: string;
  search_intent: string;
  risk: number;
  expected_information_gain: number;
  retrieval_cost: number;
  priority_score: number;
  status: string;
  evidence_ids: string[];
  search_queries: string[];
  resolution_reason: string;
  history: Array<{
    from_status: string | null;
    to_status: string;
    reason: string;
    timestamp: string;
  }>;
}

export interface EvidenceItem {
  evidence_id: string;
  document_id: string;
  document_title: string;
  text: string;
  source_span: SourceSpan;
  related_rule_ids: string[];
  evidence_type: string;
  retrieval_method: string;
  similarity_score: number;
  rerank_score: number;
  associated_obligation_ids: string[];
  validation_status: string;
}

export interface AgentTraceEntry {
  step_index: number;
  agent_name: string;
  input_summary: Record<string, unknown>;
  output_summary: Record<string, unknown>;
  execution_time_ms: number;
  tokens_used: number;
  retrieval_queries: string[];
  evidence_ids: string[];
  error?: string | null;
}

export interface QueryResponse {
  query_id: string;
  query: string;
  case_analysis: {
    query_type: string;
    language: string;
    entities: string[];
    conditions: Record<string, unknown>;
    missing_information: string[];
  };
  answer: {
    direct_answer: string;
    verification_status: string;
    relevant_exceptions: string[];
    conditions_and_limitations: string[];
    conflicting_evidence: string[];
    unresolved_uncertainties: string[];
    citations: Citation[];
    confidence_note: string;
  };
  obligations: DefeasibilityObligation[];
  evidence: EvidenceItem[];
  trace: AgentTraceEntry[];
  metrics: Record<string, unknown>;
}

export interface DocumentSummary {
  document_id: string;
  title: string;
  doc_type: string;
  language: string;
  chunk_count: number;
  rule_count: number;
  effective_from?: string | null;
  effective_to?: string | null;
}
