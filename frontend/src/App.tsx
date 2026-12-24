import React, { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  FileText,
  MessageSquare,
  Scale,
  ShieldAlert,
  Trash2,
  Upload,
} from "lucide-react";
import { apiClient } from "./api/client";
import { AgentFlowGraph } from "./components/AgentFlowGraph";
import { DocumentSummary, QueryResponse } from "./types";

type Tab = "chat" | "trace" | "evidence" | "obligations" | "research";

const STATUS_BADGE: Record<string, string> = {
  SUPPORTED: "#10b981",
  SUPPORTED_WITH_CONDITIONS: "#f59e0b",
  DEFEATED: "#ef4444",
  INSUFFICIENT_EVIDENCE: "#64748b",
  CONFLICTING_EVIDENCE: "#a855f7",
};

export function App() {
  const [tab, setTab] = useState<Tab>("chat");
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [query, setQuery] = useState("");
  const [caseFactsJson, setCaseFactsJson] = useState('{"service_years": 4, "employment_type": "contractual"}');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [evalRuns, setEvalRuns] = useState<Array<{ run_id: string; dataset_name: string; status: string; results: Record<string, unknown> }>>([]);

  const loadDocs = async () => {
    try {
      const res = await apiClient.listDocuments();
      setDocuments(res.documents);
    } catch {
      // ignore initial offline error
    }
  };

  const loadEval = async () => {
    try {
      const res = await apiClient.getEvaluationResults();
      setEvalRuns(res.runs);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    loadDocs();
    loadEval();
  }, []);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setError(null);
    try {
      await apiClient.uploadDocument(file, { title: file.name, doc_type: "policy" });
      await loadDocs();
    } catch (err) {
      setError(String(err));
    }
  };

  const handleQuery = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    try {
      let parsedFacts: Record<string, unknown> = {};
      if (caseFactsJson.trim()) {
        parsedFacts = JSON.parse(caseFactsJson);
      }
      const res = await apiClient.runQuery({
        query,
        language: "auto",
        case_facts: parsedFacts,
      });
      setResult(res);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  };

  const handleRunEval = async () => {
    setError(null);
    try {
      await apiClient.runEvaluation("sample_bilingual_v1");
      setTimeout(loadEval, 1500);
    } catch (err) {
      setError(String(err));
    }
  };

  const isRtl = result?.case_analysis.language === "fa" || /[\u0600-\u06FF]/.test(query);

  return (
    <div style={{ minHeight: "100vh", background: "#020617", color: "#e2e8f0", fontFamily: "system-ui, sans-serif", padding: 20 }}>
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "center", borderBottom: "1px solid #1e293b", paddingBottom: 14, marginBottom: 20 }}>
        <div>
          <h1 style={{ margin: 0, fontSize: 22, color: "#2dd4bf" }}>EXACT-RAG</h1>
          <p style={{ margin: 0, fontSize: 13, color: "#94a3b8" }}>
            Exception-Aware Multi-Agent RAG Through Defeasibility-Driven Evidence Acquisition
          </p>
        </div>
        <nav style={{ display: "flex", gap: 8 }}>
          {[
            { id: "chat", label: "Chat & Docs", icon: MessageSquare },
            { id: "trace", label: "Agent Execution", icon: Activity },
            { id: "evidence", label: "Evidence Explorer", icon: FileText },
            { id: "obligations", label: "Obligations", icon: Scale },
            { id: "research", label: "Research Benchmark", icon: BarChart3 },
          ].map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setTab(id as Tab)}
              style={{
                display: "flex",
                alignItems: "center",
                gap: 6,
                padding: "8px 14px",
                borderRadius: 8,
                border: "1px solid #334155",
                background: tab === id ? "#0f766e" : "#0f172a",
                color: "#f8fafc",
                cursor: "pointer",
                fontSize: 13,
              }}
            >
              <Icon size={15} /> {label}
            </button>
          ))}
        </nav>
      </header>

      {error && (
        <div style={{ background: "#450a0a", border: "1px solid #ef4444", padding: 10, borderRadius: 8, marginBottom: 16, fontSize: 13 }}>
          {error}
        </div>
      )}

      {tab === "chat" && (
        <div style={{ display: "grid", gridTemplateColumns: "320px 1fr", gap: 20 }}>
          <aside style={{ background: "#0f172a", padding: 16, borderRadius: 10, border: "1px solid #1e293b" }}>
            <h3 style={{ marginTop: 0, fontSize: 15 }}>Corpus Documents ({documents.length})</h3>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 6, padding: "8px 12px", background: "#1e293b", borderRadius: 6, cursor: "pointer", fontSize: 13, marginBottom: 12 }}>
              <Upload size={14} /> Upload PDF / DOCX / TXT / MD
              <input type="file" hidden onChange={handleUpload} />
            </label>
            <div style={{ display: "flex", flexDirection: "column", gap: 8, maxHeight: 420, overflowY: "auto" }}>
              {documents.map((d) => (
                <div key={d.document_id} style={{ padding: 10, background: "#020617", borderRadius: 6, border: "1px solid #1e293b", fontSize: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 600 }}>
                    <span>{d.title}</span>
                    <button
                      onClick={async () => { await apiClient.deleteDocument(d.document_id); loadDocs(); }}
                      style={{ background: "transparent", border: "none", color: "#f87171", cursor: "pointer" }}
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                  <div style={{ color: "#94a3b8", marginTop: 4 }}>
                    {d.language.toUpperCase()} • {d.chunk_count} chunks • {d.rule_count} rules
                  </div>
                </div>
              ))}
            </div>
          </aside>

          <main style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <form onSubmit={handleQuery} style={{ background: "#0f172a", padding: 16, borderRadius: 10, border: "1px solid #1e293b", display: "flex", flexDirection: "column", gap: 10 }}>
              <textarea
                rows={3}
                dir={isRtl ? "rtl" : "ltr"}
                placeholder="Ask a rule/policy question in English or Persian (فارسی)..."
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                style={{ width: "100%", padding: 10, borderRadius: 6, background: "#020617", color: "#f8fafc", border: "1px solid #334155", fontSize: 14 }}
              />
              <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
                <input
                  type="text"
                  value={caseFactsJson}
                  onChange={(e) => setCaseFactsJson(e.target.value)}
                  placeholder='Optional JSON case facts e.g. {"service_years": 4}'
                  style={{ flex: 1, padding: 8, borderRadius: 6, background: "#020617", color: "#cbd5e1", border: "1px solid #334155", fontSize: 12 }}
                />
                <button
                  type="submit"
                  disabled={loading}
                  style={{ padding: "10px 18px", borderRadius: 6, border: "none", background: "#14b8a6", color: "#020617", fontWeight: 700, cursor: "pointer" }}
                >
                  {loading ? "Verifying..." : "Run EXACT-RAG"}
                </button>
              </div>
            </form>

            {result && (
              <div style={{ background: "#0f172a", padding: 18, borderRadius: 10, border: "1px solid #1e293b" }} dir={isRtl ? "rtl" : "ltr"}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
                  <span style={{
                    padding: "4px 10px",
                    borderRadius: 999,
                    fontSize: 12,
                    fontWeight: 700,
                    background: STATUS_BADGE[result.answer.verification_status] || "#475569",
                    color: "#020617",
                  }}>
                    {result.answer.verification_status}
                  </span>
                  <span style={{ fontSize: 12, color: "#94a3b8" }}>
                    Query ID: {result.query_id} • {String(result.metrics.latency_ms ?? 0)} ms • {result.obligations.length} obligations
                  </span>
                </div>
                <p style={{ fontSize: 15, lineHeight: 1.6 }}>{result.answer.direct_answer}</p>

                {result.answer.relevant_exceptions.length > 0 && (
                  <div style={{ marginTop: 12, padding: 10, background: "#451a03", borderRadius: 6, border: "1px solid #f59e0b" }}>
                    <strong style={{ fontSize: 13 }}><ShieldAlert size={14} style={{ verticalAlign: "middle" }} /> Exceptions / Restrictions:</strong>
                    <ul style={{ margin: "6px 0 0 18px", fontSize: 13 }}>
                      {result.answer.relevant_exceptions.map((ex, i) => <li key={i}>{ex}</li>)}
                    </ul>
                  </div>
                )}

                {result.answer.unresolved_uncertainties.length > 0 && (
                  <div style={{ marginTop: 10, padding: 10, background: "#1e293b", borderRadius: 6, fontSize: 12, color: "#cbd5e1" }}>
                    <strong>Unresolved Uncertainties:</strong>
                    <ul style={{ margin: "4px 0 0 18px" }}>
                      {result.answer.unresolved_uncertainties.map((u, i) => <li key={i}>{u}</li>)}
                    </ul>
                  </div>
                )}

                <div style={{ marginTop: 14 }}>
                  <strong style={{ fontSize: 13 }}>Source Citations ({result.answer.citations.length}):</strong>
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(260px, 1fr))", gap: 8, marginTop: 8 }}>
                    {result.answer.citations.map((c) => (
                      <div key={c.evidence_id} style={{ padding: 10, background: "#020617", borderRadius: 6, border: "1px solid #334155", fontSize: 12 }}>
                        <div style={{ fontWeight: 600, color: "#2dd4bf" }}>{c.document_title || c.document_id}</div>
                        <div style={{ color: "#94a3b8" }}>
                          {c.article || c.section || "Body"} • Page {c.page ?? 1} • Span [{c.start_offset}:{c.end_offset}]
                        </div>
                        <div style={{ marginTop: 4, color: "#cbd5e1" }}>{c.excerpt}</div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </main>
        </div>
      )}

      {tab === "trace" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <AgentFlowGraph trace={result?.trace || []} />
          <div style={{ background: "#0f172a", padding: 16, borderRadius: 10, border: "1px solid #1e293b" }}>
            <h3 style={{ marginTop: 0 }}>Execution Trace</h3>
            {!result ? <p style={{ color: "#94a3b8" }}>Run a query first to inspect the LangGraph trace.</p> : (
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
                <thead>
                  <tr style={{ borderBottom: "1px solid #334155", textAlign: "left" }}>
                    <th style={{ padding: 8 }}>Step</th>
                    <th style={{ padding: 8 }}>Agent</th>
                    <th style={{ padding: 8 }}>Output Summary</th>
                    <th style={{ padding: 8 }}>Latency (ms)</th>
                    <th style={{ padding: 8 }}>Tokens</th>
                  </tr>
                </thead>
                <tbody>
                  {result.trace.map((t) => (
                    <tr key={t.step_index} style={{ borderBottom: "1px solid #1e293b" }}>
                      <td style={{ padding: 8 }}>{t.step_index}</td>
                      <td style={{ padding: 8, color: "#2dd4bf", fontWeight: 600 }}>{t.agent_name}</td>
                      <td style={{ padding: 8 }}>{JSON.stringify(t.output_summary)}</td>
                      <td style={{ padding: 8 }}>{t.execution_time_ms}</td>
                      <td style={{ padding: 8 }}>{t.tokens_used}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      )}

      {tab === "evidence" && (
        <div style={{ background: "#0f172a", padding: 16, borderRadius: 10, border: "1px solid #1e293b" }}>
          <h3 style={{ marginTop: 0 }}>Evidence Explorer</h3>
          {!result ? <p style={{ color: "#94a3b8" }}>Run a query to inspect retrieved supporting, exception, and counterevidence passages.</p> : (
            <div style={{ display: "grid", gap: 10 }}>
              {result.evidence.map((ev) => (
                <div key={ev.evidence_id} style={{ padding: 12, background: "#020617", borderRadius: 8, border: "1px solid #334155" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 6 }}>
                    <span style={{ fontWeight: 700, color: "#2dd4bf" }}>{ev.evidence_type} • {ev.document_title || ev.document_id}</span>
                    <span style={{ color: "#94a3b8" }}>Rerank: {ev.rerank_score} • Hybrid: {ev.similarity_score}</span>
                  </div>
                  <p style={{ margin: 0, fontSize: 13 }}>{ev.text}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {tab === "obligations" && (
        <div style={{ background: "#0f172a", padding: 16, borderRadius: 10, border: "1px solid #1e293b" }}>
          <h3 style={{ marginTop: 0 }}>Defeasibility Obligation Dashboard</h3>
          {!result ? <p style={{ color: "#94a3b8" }}>Run a query to inspect generated defeasibility obligations and their lifecycle.</p> : (
            <div style={{ display: "grid", gap: 10 }}>
              {result.obligations.map((ob) => (
                <div key={ob.obligation_id} style={{ padding: 12, background: "#020617", borderRadius: 8, border: "1px solid #334155", fontSize: 13 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 700 }}>
                    <span>{ob.obligation_id} • {ob.obligation_type} (Target: {ob.target_rule_id})</span>
                    <span style={{ color: ob.status === "DEFEATED" ? "#ef4444" : "#2dd4bf" }}>{ob.status}</span>
                  </div>
                  <div style={{ color: "#94a3b8", marginTop: 4 }}>
                    Priority: {ob.priority_score} | Risk: {ob.risk} | EIG: {ob.expected_information_gain} | Cost: {ob.retrieval_cost}
                  </div>
                  <div style={{ marginTop: 6 }}>{ob.search_intent}</div>
                  {ob.resolution_reason && <div style={{ marginTop: 4, color: "#cbd5e1", fontSize: 12 }}>Reason: {ob.resolution_reason}</div>}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {tab === "research" && (
        <div style={{ background: "#0f172a", padding: 16, borderRadius: 10, border: "1px solid #1e293b" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14 }}>
            <h3 style={{ margin: 0 }}>Reproducible Benchmark & Baselines</h3>
            <button
              onClick={handleRunEval}
              style={{ padding: "8px 14px", borderRadius: 6, border: "none", background: "#14b8a6", color: "#020617", fontWeight: 700, cursor: "pointer" }}
            >
              Run Benchmark (sample_bilingual_v1)
            </button>
          </div>
          {evalRuns.length === 0 ? (
            <p style={{ color: "#94a3b8" }}>No benchmark runs recorded yet. Click "Run Benchmark" to execute all 8 baselines.</p>
          ) : (
            evalRuns.map((run) => (
              <div key={run.run_id} style={{ padding: 12, background: "#020617", borderRadius: 8, border: "1px solid #334155", marginBottom: 10, fontSize: 13 }}>
                <div><strong>{run.run_id}</strong> — {run.dataset_name} ({run.status})</div>
                {run.status === "COMPLETED" && (
                  <pre style={{ overflowX: "auto", fontSize: 11, color: "#cbd5e1" }}>
                    {JSON.stringify(run.results, null, 2).slice(0, 2500)}
                  </pre>
                )}
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
}

export default App;
