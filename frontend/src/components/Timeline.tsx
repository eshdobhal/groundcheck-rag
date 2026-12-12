import type { Attempt } from "@/api"

/** Where the time went: retrieve -> generate -> verify, plus a revise leg when the model was asked again. */
export function Timeline({ retrievalMs, attempts }: { retrievalMs: number | null; attempts: Attempt[] }) {
  const steps: [string, string][] = []
  if (retrievalMs != null) steps.push(["Retrieve", `${retrievalMs} ms`])
  attempts.forEach((a, i) => {
    steps.push([i === 0 ? "Generate" : "Revise", `${a.generation_s.toFixed(1)} s`])
    steps.push(["Verify", `${a.check_s.toFixed(1)} s`])
  })
  if (steps.length === 0) return null
  return (
    <ol aria-label="Pipeline timeline" className="flex flex-wrap items-center gap-x-2 gap-y-1 font-mono text-xs">
      {steps.map(([name, t], i) => (
        <li key={i} className="flex items-center gap-2">
          {i > 0 && <span aria-hidden className="text-muted-foreground">→</span>}
          <span className={name === "Revise" ? "text-amber-300" : "text-foreground"}>{name}</span>
          <span className="text-muted-foreground">{t}</span>
        </li>
      ))}
    </ol>
  )
}
