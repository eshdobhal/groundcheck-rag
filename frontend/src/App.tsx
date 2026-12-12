import { useCallback, useEffect, useState } from "react"
import { getConfigs, getHealth, type Configs, type Settings } from "@/api"
import { Logo } from "@/components/Logo"
import { SettingsDrawer } from "@/components/SettingsDrawer"
import { Banner } from "@/components/StateViews"
import { Ask } from "@/pages/Ask"
import { Experiments } from "@/pages/Experiments"
import { cn } from "@/lib/utils"

const KEY = "groundcheck.settings"
const DEFAULTS: Settings = { retriever: "dense", model: "phi4-mini", mitigate: true, k: 5, tauEntail: null, tauContra: null }
type Health = { ollama: boolean; models_loaded: boolean }

export default function App() {
  const [tab, setTab] = useState<"ask" | "experiments">("ask")
  const [configs, setConfigs] = useState<Configs | null>(null)
  const [health, setHealth] = useState<Health | null | undefined>(undefined)  // undefined = not checked yet, null = API down
  const [settings, setSettings] = useState<Settings>(() => ({ ...DEFAULTS, ...JSON.parse(localStorage.getItem(KEY) ?? "{}") }))

  const refresh = useCallback(() => {
    getHealth().then(setHealth).catch(() => setHealth(null))
    getConfigs().then(setConfigs).catch(() => setConfigs(null))
  }, [])
  useEffect(() => {
    refresh()
    const t = setInterval(refresh, 10000)
    return () => clearInterval(t)
  }, [refresh])

  const update = (s: Settings) => { setSettings(s); localStorage.setItem(KEY, JSON.stringify(s)) }
  const ready = !!health?.ollama && health.models_loaded

  return (
    <div className="mx-auto flex min-h-screen max-w-7xl flex-col px-4 py-4">
      <header className="mb-4 flex items-center gap-4 border-b pb-3">
        <h1 className="flex items-center gap-2 font-mono text-sm font-semibold tracking-wide">
          <Logo />GROUND<span className="-ml-2 text-sky-400">CHECK</span>
        </h1>
        <nav className="flex gap-1" aria-label="Pages">
          {(["ask", "experiments"] as const).map((t) => (
            <button key={t} onClick={() => setTab(t)} aria-current={tab === t ? "page" : undefined}
                    className={cn("rounded-md px-3 py-1 text-sm capitalize", tab === t ? "bg-muted" : "text-muted-foreground hover:text-foreground")}>{t}</button>
          ))}
        </nav>
        <span className="ml-auto flex items-center gap-2 font-mono text-xs text-muted-foreground" role="status">
          <span className={cn("size-2 rounded-full", ready ? "bg-emerald-400" : "bg-red-400")} />
          {ready ? `${settings.model} · ${settings.retriever}` : health === undefined ? "connecting…" : health ? "ollama offline" : "backend offline"}
        </span>
        <SettingsDrawer configs={configs} settings={settings} onChange={update} />
      </header>
      {health === null && <Banner kind="backend" />}
      {health && !health.ollama && <Banner kind="ollama" />}
      <main className="flex-1">{tab === "ask" ? <Ask settings={settings} /> : <Experiments />}</main>
      <footer className="mt-10 border-t pt-3 text-xs text-muted-foreground">
        Research demo, not medical advice. Answers come from 20,000 PubMed abstracts and small local models, and the claim checker makes mistakes.{" "}
        <a
          href="https://github.com/eshdobhal/groundcheck-rag"
          target="_blank"
          rel="noreferrer"
          className="underline hover:text-foreground"
        >
          Source on GitHub
        </a>
      </footer>
    </div>
  )
}
