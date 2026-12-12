// Typed client for the GroundCheck FastAPI backend.
export const API = import.meta.env.VITE_API_URL ?? "http://localhost:8000"

export type Label = "supported" | "unsupported" | "contradicted"

export interface Claim {
  claim: string
  label: Label
  entailment: number
  contradiction: number
  chunk_index: number
  evidence: string | null
}
export interface Hit { chunk_id: string; doc_id: string; text: string; score: number }
export interface Attempt { answer: string; verdict: string; citations: number[]; generation_s: number; check_s: number; claims: Claim[] }
export interface Final {
  status: "verified" | "regenerated" | "abstained" | "unmitigated"
  answer: string; verdict: string | null; claims: Claim[]; attempts: number
}
export interface Configs {
  retrievers: string[]; models: string[]; k: number
  mitigation: { enabled: boolean; max_regenerations: number }
  checker_profile: string; thresholds: { tau_entail: number; tau_contra: number }
}
export interface Settings { retriever: string; model: string; mitigate: boolean; k: number; tauEntail: number | null; tauContra: number | null }

export interface GridRow {
  model: string; retriever: string; n: number; gold_retrieved: number
  verified: number; regenerated: number; abstained: number
  flag_rate_first: number; flag_rate_served: number
  unsupported_claims_first: number; contradicted_claims_first: number
  answers_flagged_first: number; answers_flagged_served: number
  verdict_macro_f1_first: number; verdict_acc_abstain_wrong: number
  verdict_acc_first: number; verdict_acc_served: number | null; generation_s: number
}
export type RetrievalTable = Record<string, Record<string, number>>
export interface Results {
  grids: Record<string, GridRow[]>
  retrieval_questions?: RetrievalTable
  retrieval_questions_paraphrased?: RetrievalTable
  checker_eval?: {
    halueval_test: { n: number; precision: number; recall: number; f1: number }
    ragtruth_qa_test: Record<string, { precision: number; recall: number; f1: number; flagged_share: number }>
  }
}

async function getJson<T>(path: string): Promise<T> {
  const r = await fetch(`${API}${path}`)
  if (!r.ok) throw new Error(`${path}: ${r.status}`)
  return r.json()
}
export const getConfigs = () => getJson<Configs>("/configs")
export const getResults = () => getJson<Results>("/results")
export const getHealth = () => getJson<{ models_loaded: boolean; ollama: boolean; cuda: boolean }>("/health")

export type AskEvent =
  | { event: "retrieval"; data: { hits: Hit[]; retrieval_ms: number } }
  | { event: "attempt"; data: Attempt }
  | { event: "regenerating"; data: { flagged: string[] } }
  | { event: "final"; data: Final }
  | { event: "error"; data: { message: string } }

/** POST /ask returns Server-Sent Events; EventSource cannot POST, so read the stream by hand. */
export async function* ask(question: string, s: Settings, signal: AbortSignal): AsyncGenerator<AskEvent> {
  const r = await fetch(`${API}/ask`, {
    method: "POST", signal, headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, retriever: s.retriever, model: s.model, mitigate: s.mitigate, k: s.k,
      tau_entail: s.tauEntail, tau_contra: s.tauContra }),  // null -> server uses config.yaml thresholds
  })
  if (!r.ok || !r.body) throw new Error(`/ask failed: ${r.status} ${await r.text()}`)
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader()
  let buf = ""
  for (;;) {
    const { value, done } = await reader.read()
    if (done) return
    buf += value
    let i: number
    while ((i = buf.indexOf("\n\n")) >= 0) {  // a blank line ends one event
      const block = buf.slice(0, i)
      buf = buf.slice(i + 2)
      const event = /^event: (.*)$/m.exec(block)?.[1]
      const data = /^data: (.*)$/m.exec(block)?.[1]
      if (event && data) yield { event, data: JSON.parse(data) } as AskEvent
    }
  }
}
