import { DocumentSummary, QueryResponse } from "../types";

const API_BASE = "/api";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json();
}

export const apiClient = {
  listDocuments: () =>
    request<{ documents: DocumentSummary[] }>("/documents"),

  uploadDocument: (file: File, metadata: Record<string, string>) => {
    const form = new FormData();
    form.append("file", file);
    Object.entries(metadata).forEach(([k, v]) => {
      if (v) form.append(k, v);
    });
    return request<{ document_id: string; title: string; chunks_indexed: number; rules_extracted: number }>(
      "/documents/upload",
      { method: "POST", body: form }
    );
  },

  deleteDocument: (docId: string) =>
    request<{ deleted: boolean }>(`/documents/${docId}`, { method: "DELETE" }),

  runQuery: (payload: {
    query: string;
    language?: string;
    case_facts?: Record<string, unknown>;
    max_iterations?: number;
  }) =>
    request<QueryResponse>("/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  runEvaluation: (datasetName = "sample_bilingual_v1") =>
    request<{ run_id: string; status: string }>("/evaluation/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset_name: datasetName,
        methods: [
          "naive_rag",
          "hybrid_rag",
          "hybrid_rerank",
          "self_rag_inspired",
          "crag_inspired",
          "standard_multi_agent",
          "multi_agent_debate",
          "exact_rag",
        ],
        seed: 42,
      }),
    }),

  getEvaluationResults: () =>
    request<{ runs: Array<{ run_id: string; dataset_name: string; status: string; results: Record<string, unknown> }> }>(
      "/evaluation/results"
    ),
};
