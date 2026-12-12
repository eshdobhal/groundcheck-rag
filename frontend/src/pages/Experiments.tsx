import { useCallback, useEffect, useState } from "react"
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts"
import { getResults, type GridRow, type Results } from "@/api"
import { GridHeatmap, Kpi, SortableTable, pct } from "@/components/Dashboard"
import { Skeleton } from "@/components/Skeleton"
import { Empty, ErrorState } from "@/components/StateViews"

const TICK = { fontSize: 10, fill: "#a1a1aa" }
const TIP = { contentStyle: { background: "#18181b", border: "1px solid #3f3f46", fontSize: 12 } }
const COLORS: Record<string, string> = { "phi4-mini": "#38bdf8", "qwen2.5:1.5b": "#f59e0b", "llama3.2:3b": "#34d399" }

function Section({ title, note, children }: { title: string; note?: string; children: React.ReactNode }) {
  return (
    <section className="space-y-2">
      <h2 className="font-mono text-xs uppercase tracking-wide text-muted-foreground">{title}</h2>
      {children}
      {note && <p className="text-xs text-muted-foreground">{note}</p>}
    </section>
  )
}

function ChartBox({ children }: { children: React.ReactElement }) {
  return <div className="h-72 rounded-md border p-3"><ResponsiveContainer>{children}</ResponsiveContainer></div>
}

function Loading() {
  return (
    <div className="space-y-6" aria-busy="true" aria-label="Loading results">
      <div className="grid gap-3 sm:grid-cols-3">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-24" />)}</div>
      <Skeleton className="h-48" /><Skeleton className="h-72" />
    </div>
  )
}

export function Experiments() {
  const [res, setRes] = useState<Results | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [grid, setGrid] = useState("")
  const load = useCallback(() => {
    setErr(null); setRes(null)
    getResults().then((r) => { setRes(r); setGrid(Object.keys(r.grids)[0] ?? "") })
      .catch((e) => setErr(e instanceof Error ? e.message : String(e)))
  }, [])
  useEffect(load, [load])

  if (err) return <ErrorState message={`Could not load results (${err}). Is the API running on port 8000?`} onRetry={load} />
  if (!res) return <Loading />
  const rows: GridRow[] = res.grids[grid] ?? []
  if (rows.length === 0) return <Empty title="No experiment results yet">Run <code>python -m scripts.run_experiments --limit 20</code> and reload.</Empty>

  const bestAcc = rows.reduce((a, b) => (b.verdict_acc_first > a.verdict_acc_first ? b : a))
  const lowFlag = rows.reduce((a, b) => (b.flag_rate_first < a.flag_rate_first ? b : a))
  const models = [...new Set(rows.map((r) => r.model))], retrievers = [...new Set(rows.map((r) => r.retriever))]
  const ba = rows.map((r) => ({ name: `${r.model} / ${r.retriever}`, "flagged answers, first": +(r.answers_flagged_first * 100).toFixed(1),
    "flagged answers, served": +(r.answers_flagged_served * 100).toFixed(1), abstained: +(r.abstained * 100).toFixed(1) }))
  const recall = Object.keys(res.retrieval_questions ?? {}).map((name) => ({ name,
    original: res.retrieval_questions![name]["recall@5"], paraphrased: res.retrieval_questions_paraphrased?.[name]?.["recall@5"] ?? 0 }))
  const scatter = (model: string) => rows.filter((r) => r.model === model).map((r) => ({
    x: +(r.flag_rate_first * 100).toFixed(1), y: +(r.verdict_acc_first * 100).toFixed(1), name: `${r.model} + ${r.retriever}` }))
  const ck = res.checker_eval

  return (
    <div className="space-y-8">
      {Object.keys(res.grids).length > 1 && (
        <div className="flex gap-2" role="tablist" aria-label="Question set">{Object.keys(res.grids).map((g) => (
          <button key={g} role="tab" aria-selected={g === grid} onClick={() => setGrid(g)}
                  className={`rounded-md border px-2.5 py-1 font-mono text-xs ${g === grid ? "border-sky-500/60 bg-sky-500/10" : ""}`}>{g}</button>))}</div>
      )}

      <div className="grid gap-3 sm:grid-cols-3">
        <Kpi label="Best accuracy" value={pct(bestAcc.verdict_acc_first)} caption={`${bestAcc.model} + ${bestAcc.retriever}, first draft. Always answering "yes" scores about 58%.`} />
        <Kpi label="Lowest flagged-claim rate" value={pct(lowFlag.flag_rate_first)} caption={`${lowFlag.model} + ${lowFlag.retriever}, but its accuracy is only ${pct(lowFlag.verdict_acc_first)}.`} />
        <Kpi label="Flagged claims removed by mitigation" value={`${pct(bestAcc.flag_rate_first)} → ${pct(bestAcc.flag_rate_served)}`}
             caption={`${bestAcc.model} + ${bestAcc.retriever}. It abstained on ${pct(bestAcc.abstained)} of questions to get there.`} />
      </div>

      <Section title={`Pipeline grid · ${rows[0].n} questions per config`}
               note="Hover a cell for exact numbers. 'Served' excludes abstained answers, so a lower flagged rate is partly just answering fewer questions.">
        <GridHeatmap rows={rows} models={models} retrievers={retrievers} />
        <SortableTable rows={rows} />
      </Section>

      <div className="grid gap-6 lg:grid-cols-2">
        <Section title="Accuracy vs flagged claims" note="Each dot is one config; hover for its name. Up and to the left is better.">
          <ChartBox>
            <ScatterChart margin={{ left: 0, bottom: 20 }}>
              <CartesianGrid stroke="#ffffff14" />
              <XAxis type="number" dataKey="x" unit="%" name="flagged claims" tick={TICK} label={{ value: "claims flagged (%)", position: "bottom", fill: "#a1a1aa", fontSize: 11 }} />
              <YAxis type="number" dataKey="y" unit="%" name="accuracy" tick={TICK} />
              <ZAxis range={[70, 70]} />
              <Tooltip {...TIP} cursor={{ strokeDasharray: "3 3" }} formatter={(v, n) => [`${v}%`, n]} labelFormatter={() => ""} />
              <Legend verticalAlign="top" wrapperStyle={{ fontSize: 11 }} />
              {models.map((m) => <Scatter key={m} name={m} data={scatter(m)} fill={COLORS[m] ?? "#fff"} />)}
            </ScatterChart>
          </ChartBox>
        </Section>
        <Section title="Is the gold abstract in the top 5?" note="Paraphrased questions share few words with the abstract; that is where BM25 collapses.">
          <ChartBox>
            <BarChart data={recall}>
              <CartesianGrid stroke="#ffffff14" vertical={false} />
              <XAxis dataKey="name" tick={TICK} /><YAxis domain={[0, 1]} tick={TICK} />
              <Tooltip {...TIP} cursor={{ fill: "#ffffff10" }} /><Legend verticalAlign="top" wrapperStyle={{ fontSize: 11 }} />
              <Bar dataKey="original" fill="#38bdf8" /><Bar dataKey="paraphrased" fill="#f59e0b" />
            </BarChart>
          </ChartBox>
        </Section>
      </div>

      <Section title="Mitigation, before and after" note="Fewer flagged answers is paid for by abstaining. Counting abstentions as wrong, accuracy falls sharply; see RESULTS.md.">
        <ChartBox>
          <BarChart data={ba} margin={{ bottom: 40 }}>
            <CartesianGrid stroke="#ffffff14" vertical={false} />
            <XAxis dataKey="name" angle={-30} textAnchor="end" interval={0} tick={TICK} /><YAxis unit="%" tick={TICK} />
            <Tooltip {...TIP} cursor={{ fill: "#ffffff10" }} /><Legend verticalAlign="top" wrapperStyle={{ fontSize: 11 }} />
            <Bar dataKey="flagged answers, first" fill="#f59e0b" /><Bar dataKey="flagged answers, served" fill="#38bdf8" /><Bar dataKey="abstained" fill="#f87171" />
          </BarChart>
        </ChartBox>
      </Section>

      {ck && (
        <Section title="Claim checker · hallucination detection" note="Positive class = hallucinated. On HaluEval, flagging everything also scores F1 0.67; on RAGTruth about 0.30.">
          <div className="overflow-x-auto rounded-md border">
            <table className="w-full text-left font-mono text-xs">
              <thead className="border-b bg-muted/30 text-muted-foreground"><tr>{["test set", "precision", "recall", "F1"].map((h) => <th key={h} className="px-3 py-2 font-medium">{h}</th>)}</tr></thead>
              <tbody>{[[`HaluEval QA (n=${ck.halueval_test.n})`, ck.halueval_test] as const,
                ...Object.entries(ck.ragtruth_qa_test).map(([k, v]) => [`RAGTruth QA, ${k.replace("_", " ")}`, v] as const)].map(([name, v]) => (
                <tr key={name} className="border-b last:border-0"><td className="px-3 py-1.5">{name}</td><td className="px-3 py-1.5">{v.precision}</td><td className="px-3 py-1.5">{v.recall}</td><td className="px-3 py-1.5">{v.f1}</td></tr>))}</tbody>
            </table>
          </div>
        </Section>
      )}
    </div>
  )
}
