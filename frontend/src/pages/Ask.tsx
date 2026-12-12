import { useEffect, useRef, useState } from "react"
import { ask, type Attempt, type Final, type Hit, type Settings } from "@/api"
import { ClaimCard } from "@/components/ClaimCard"
import { Passages } from "@/components/Passages"
import { Timeline } from "@/components/Timeline"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"

const EXAMPLES = [
  "Does exercise during pregnancy prevent postnatal depression?",
  "Is zero central line-associated bloodstream infection rate sustainable?",
  "Do mitochondria play a role in remodelling lace plant leaves during programmed cell death?",
]
const STATUS_TEXT: Record<Final["status"], string> = {
  verified: "Verified on first attempt", regenerated: "Fixed after one regeneration",
  abstained: "Abstained: not enough evidence", unmitigated: "Served unverified (mitigation off)",
}

export function Ask({ settings }: { settings: Settings }) {
  const [question, setQuestion] = useState("")
  const [hits, setHits] = useState<Hit[]>([])
  const [attempts, setAttempts] = useState<Attempt[]>([])
  const [regenerating, setRegenerating] = useState<string[] | null>(null)
  const [final, setFinal] = useState<Final | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [retrievalMs, setRetrievalMs] = useState<number | null>(null)
  const input = useRef<HTMLInputElement>(null)
  const [sel, setSel] = useState<{ attempt: number; claim: number } | null>(null)
  const abort = useRef<AbortController | null>(null)

  // "/" jumps to the question box, unless you are already typing somewhere.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "/" && !(e.target instanceof HTMLInputElement) && !(e.target instanceof HTMLTextAreaElement)) {
        e.preventDefault(); input.current?.focus()
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [])

  async function submit(q: string) {
    abort.current?.abort()
    const ctl = (abort.current = new AbortController())
    setHits([]); setRetrievalMs(null); setAttempts([]); setRegenerating(null); setFinal(null); setError(null); setSel(null); setBusy(true)
    try {
      for await (const ev of ask(q, settings, ctl.signal)) {
        if (ev.event === "retrieval") { setHits(ev.data.hits); setRetrievalMs(ev.data.retrieval_ms) }
        else if (ev.event === "attempt") { setAttempts((a) => [...a, ev.data]); setRegenerating(null) }
        else if (ev.event === "regenerating") setRegenerating(ev.data.flagged)
        else if (ev.event === "final") setFinal(ev.data)
        else if (ev.event === "error") setError(ev.data.message)
      }
    } catch (e) {
      if (!ctl.signal.aborted) setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const selClaim = sel ? attempts[sel.attempt]?.claims[sel.claim] : null
  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_380px]">
      <section className="space-y-5">
        <form onSubmit={(e) => { e.preventDefault(); if (question.trim().length >= 3) submit(question.trim()) }} className="flex gap-2">
          <input ref={input} aria-label="Question" value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="Ask a biomedical question…  (press / to focus)"
                 className="h-10 flex-1 rounded-md border bg-background px-3 font-mono text-sm outline-none focus:border-sky-500/60" />
          <Button type="submit" disabled={busy || question.trim().length < 3}>{busy ? "Checking…" : "Ask"}</Button>
        </form>
        {!busy && attempts.length === 0 && !error && (
          <div className="flex flex-wrap gap-2">
            {EXAMPLES.map((q) => (
              <button key={q} onClick={() => { setQuestion(q); submit(q) }}
                      className="rounded-md border px-2.5 py-1 text-left text-xs text-muted-foreground hover:bg-muted/40">{q}</button>
            ))}
          </div>
        )}
        {error && <div className="rounded-md border border-red-500/40 bg-red-500/10 p-3 text-sm text-red-300">{error}</div>}

        {attempts.map((a, ai) => (
          <article key={ai} className="space-y-3 rounded-lg border p-4">
            <header className="flex items-center gap-2 font-mono text-xs text-muted-foreground">
              <span className="uppercase tracking-wide">{ai === 0 ? "First draft" : "Regenerated draft"}</span>
              <span>verdict: {a.verdict}</span><span className="ml-auto">{a.generation_s}s</span>
            </header>
            <p className="text-sm leading-relaxed">{a.answer}</p>
            <div className="space-y-2">
              {a.claims.length === 0 && <p className="text-xs text-muted-foreground">No checkable claims were found in this draft.</p>}
              {a.claims.map((c, ci) => (
                <ClaimCard key={ci} claim={c} index={ci} active={sel?.attempt === ai && sel.claim === ci}
                           onSelect={() => setSel({ attempt: ai, claim: ci })} />
              ))}
            </div>
          </article>
        ))}
        {(attempts.length > 0 || busy) && <Timeline retrievalMs={retrievalMs} attempts={attempts} />}
        {busy && !regenerating && (
          <p role="status" className="animate-pulse font-mono text-xs text-muted-foreground">
            {hits.length === 0 ? "Retrieving passages…" : "Generating and checking…"}
          </p>
        )}
        {regenerating && (
          <div className="rounded-md border border-amber-500/40 bg-amber-500/10 p-3 text-sm text-amber-200">
            Too many unsupported claims. Asking the model again, with these flagged:
            <ul className="mt-1 list-disc pl-5 text-xs">{regenerating.map((c, i) => <li key={i}>{c}</li>)}</ul>
          </div>
        )}
        {final && (
          <div className={cn("rounded-lg border p-4", final.status === "abstained" ? "border-red-500/40" : "border-emerald-500/40")}>
            <div className="mb-1 font-mono text-xs uppercase tracking-wide text-muted-foreground">
              Final · {STATUS_TEXT[final.status]}{final.verdict && ` · verdict ${final.verdict}`}
            </div>
            <p className="text-sm leading-relaxed">{final.answer}</p>
          </div>
        )}
      </section>

      <aside className="space-y-2 lg:sticky lg:top-4 lg:self-start">
        <h2 className="font-mono text-xs uppercase tracking-wide text-muted-foreground">
          Evidence · {settings.retriever} · top {hits.length || settings.k}
        </h2>
        {hits.length === 0 ? <p className="text-sm text-muted-foreground">Retrieved abstracts appear here. Click a claim to highlight its evidence.</p>
          : <Passages hits={hits} activeChunk={selClaim?.chunk_index ?? null} evidence={selClaim?.evidence ?? null} />}
      </aside>
    </div>
  )
}
