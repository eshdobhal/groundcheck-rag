import { useMemo, useState } from "react"
import type { GridRow } from "@/api"
import { cn } from "@/lib/utils"

export const pct = (x: number | null | undefined, d = 0) => (x == null ? "–" : `${(x * 100).toFixed(d)}%`)

export function Kpi({ label, value, caption }: { label: string; value: string; caption: string }) {
  return (
    <div className="rounded-lg border p-4">
      <div className="font-mono text-xs uppercase tracking-wide text-muted-foreground">{label}</div>
      <div className="mt-1 text-2xl font-semibold tabular-nums">{value}</div>
      <div className="mt-1 text-xs text-muted-foreground">{caption}</div>
    </div>
  )
}

export const METRICS: Record<string, { label: string; get: (r: GridRow) => number }> = {
  flag: { label: "Flagged claims, first draft", get: (r) => r.flag_rate_first },
  answers: { label: "Answers with a flagged claim", get: (r) => r.answers_flagged_first },
  abstain: { label: "Abstained", get: (r) => r.abstained },
  acc: { label: "Verdict accuracy, first draft", get: (r) => r.verdict_acc_first },
}

/** retriever x model grid; hover or focus a cell to read the exact config and numbers. */
export function GridHeatmap({ rows, models, retrievers }: { rows: GridRow[]; models: string[]; retrievers: string[] }) {
  const [metric, setMetric] = useState("flag")
  const [hover, setHover] = useState<GridRow | null>(null)
  const m = METRICS[metric]
  return (
    <div className="space-y-3 rounded-md border p-3">
      <div className="flex flex-wrap items-center gap-1.5" role="tablist" aria-label="Heatmap metric">
        {Object.entries(METRICS).map(([k, v]) => (
          <button key={k} role="tab" aria-selected={k === metric} onClick={() => setMetric(k)}
                  className={cn("rounded-md border px-2 py-1 text-xs", k === metric ? "border-sky-500/60 bg-sky-500/10 text-sky-300" : "text-muted-foreground")}>{v.label}</button>
        ))}
      </div>
      <div className="grid gap-1" style={{ gridTemplateColumns: `110px repeat(${retrievers.length}, 1fr)` }}>
        <div />
        {retrievers.map((r) => <div key={r} className="text-center font-mono text-xs text-muted-foreground">{r}</div>)}
        {models.map((model) => (
          <div key={model} className="contents">
            <div className="flex items-center font-mono text-xs text-muted-foreground">{model}</div>
            {retrievers.map((ret) => {
              const row = rows.find((r) => r.model === model && r.retriever === ret)
              if (!row) return <div key={ret} />
              const v = m.get(row)
              return (
                <button key={ret} onMouseEnter={() => setHover(row)} onFocus={() => setHover(row)} aria-label={`${model} ${ret}: ${m.label} ${pct(v)}`}
                        className="h-14 rounded font-mono text-sm font-semibold tabular-nums text-black"
                        style={{ background: `rgba(56,189,248,${0.15 + 0.85 * v})` }}>{pct(v)}</button>
              )
            })}
          </div>
        ))}
      </div>
      <p className="min-h-4 font-mono text-xs text-muted-foreground">
        {hover ? `${hover.model} + ${hover.retriever}: ${m.label} ${pct(m.get(hover), 1)} · n=${hover.n}` : "Hover a cell for details."}
      </p>
    </div>
  )
}

type Col = { key: string; label: string; get: (r: GridRow) => string | number; fmt?: (v: number) => string }
const COLS: Col[] = [
  { key: "model", label: "model", get: (r) => r.model },
  { key: "retriever", label: "retriever", get: (r) => r.retriever },
  { key: "gold", label: "gold in top-5", get: (r) => r.gold_retrieved, fmt: pct },
  { key: "abstained", label: "abstained", get: (r) => r.abstained, fmt: pct },
  { key: "regen", label: "fixed by regen", get: (r) => r.regenerated, fmt: pct },
  { key: "flag", label: "flagged 1st", get: (r) => r.flag_rate_first, fmt: pct },
  { key: "flag2", label: "flagged served", get: (r) => r.flag_rate_served, fmt: pct },
  { key: "acc", label: "accuracy 1st", get: (r) => r.verdict_acc_first, fmt: pct },
  { key: "f1", label: "macro-F1", get: (r) => r.verdict_macro_f1_first, fmt: (v) => v.toFixed(2) },
  { key: "accw", label: "acc, abstain=wrong", get: (r) => r.verdict_acc_abstain_wrong, fmt: pct },
  { key: "gen", label: "gen s", get: (r) => r.generation_s, fmt: (v) => v.toFixed(1) },
]

export function SortableTable({ rows }: { rows: GridRow[] }) {
  const [sort, setSort] = useState<{ key: string; dir: 1 | -1 }>({ key: "acc", dir: -1 })
  const sorted = useMemo(() => {
    const col = COLS.find((c) => c.key === sort.key)!
    return [...rows].sort((a, b) => {
      const x = col.get(a), y = col.get(b)
      return (typeof x === "number" && typeof y === "number" ? x - y : String(x).localeCompare(String(y))) * sort.dir
    })
  }, [rows, sort])
  return (
    <div className="overflow-x-auto rounded-md border">
      <table className="w-full text-left font-mono text-xs">
        <thead className="border-b bg-muted/30 text-muted-foreground">
          <tr>{COLS.map((c) => (
            <th key={c.key} className="px-3 py-2 font-medium" aria-sort={sort.key === c.key ? (sort.dir === 1 ? "ascending" : "descending") : "none"}>
              <button onClick={() => setSort({ key: c.key, dir: sort.key === c.key ? (-sort.dir as 1 | -1) : -1 })}>
                {c.label}{sort.key === c.key ? (sort.dir === 1 ? " ▲" : " ▼") : ""}
              </button>
            </th>))}</tr>
        </thead>
        <tbody>{sorted.map((r) => (
          <tr key={r.model + r.retriever} className="border-b last:border-0">
            {COLS.map((c) => { const v = c.get(r); return <td key={c.key} className="px-3 py-1.5">{typeof v === "number" && c.fmt ? c.fmt(v) : v}</td> })}
          </tr>))}</tbody>
      </table>
    </div>
  )
}
