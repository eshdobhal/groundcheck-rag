import type { Hit } from "@/api"
import { cn } from "@/lib/utils"

/** Retrieved passages. The selected claim's best evidence sentence is highlighted in its source passage. */
export function Passages({ hits, activeChunk, evidence }: { hits: Hit[]; activeChunk: number | null; evidence: string | null }) {
  return (
    <div className="space-y-2">
      {hits.map((h, i) => {
        const active = activeChunk === i
        const at = active && evidence ? h.text.indexOf(evidence) : -1
        return (
          <div key={h.chunk_id} className={cn("rounded-md border p-3 text-sm", active ? "border-sky-500/60" : "border-border")}>
            <div className="mb-1 flex items-center gap-2 font-mono text-xs text-muted-foreground">
              <span>[{i + 1}]</span><span>{h.doc_id}</span><span className="ml-auto">score {h.score.toFixed(3)}</span>
            </div>
            <p className="leading-relaxed text-muted-foreground">
              {at >= 0 && evidence ? (<>
                {h.text.slice(0, at)}
                <mark className="rounded bg-sky-400/25 px-0.5 text-foreground">{evidence}</mark>
                {h.text.slice(at + evidence.length)}
              </>) : h.text}
            </p>
          </div>
        )
      })}
    </div>
  )
}
