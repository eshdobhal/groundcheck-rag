import type { Claim, Label } from "@/api"
import { cn } from "@/lib/utils"

export const LABEL_STYLE: Record<Label, string> = {
  supported: "text-emerald-400 border-emerald-500/40 bg-emerald-500/10",
  unsupported: "text-amber-400 border-amber-500/40 bg-amber-500/10",
  contradicted: "text-red-400 border-red-500/40 bg-red-500/10",
}

export function ClaimCard({ claim, index, active, onSelect }: {
  claim: Claim; index: number; active: boolean; onSelect: () => void
}) {
  return (
    <button onClick={onSelect} className={cn(
      "w-full rounded-md border p-3 text-left transition-colors",
      active ? "border-sky-500/60 bg-sky-500/5" : "border-border hover:bg-muted/40")}>
      <div className="mb-1.5 flex items-center gap-2 font-mono text-xs">
        <span className="text-muted-foreground">C{index + 1}</span>
        <span className={cn("rounded border px-1.5 py-0.5 uppercase tracking-wide", LABEL_STYLE[claim.label])}>
          {claim.label}
        </span>
        <span className="ml-auto text-muted-foreground">
          entail {claim.entailment.toFixed(2)}{claim.label !== "supported" && ` · contra ${claim.contradiction.toFixed(2)}`}
        </span>
      </div>
      <p className="text-sm leading-relaxed">{claim.claim}</p>
      {/* entailment bar: how strongly the best evidence window entails the claim */}
      <div className="mt-2 h-1 overflow-hidden rounded bg-muted">
        <div className={cn("h-full", claim.label === "supported" ? "bg-emerald-500" : "bg-amber-500")}
             style={{ width: `${Math.max(2, claim.entailment * 100)}%` }} />
      </div>
    </button>
  )
}
