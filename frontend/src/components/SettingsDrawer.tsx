import { SettingsIcon } from "lucide-react"
import type { Configs, Settings } from "@/api"
import { Button } from "@/components/ui/button"
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle, SheetTrigger } from "@/components/ui/sheet"

function Slider({ label, hint, value, min, max, onChange }: { label: string; hint: string; value: number; min: number; max: number; onChange: (v: number) => void }) {
  return (
    <div className="space-y-1">
      <label className="flex justify-between font-mono text-xs uppercase tracking-wide text-muted-foreground">
        <span>{label}</span><span className="text-foreground">{value.toFixed(2)}</span>
      </label>
      <input type="range" aria-label={label} min={min} max={max} step={0.01} value={value}
             onChange={(e) => onChange(Number(e.target.value))} className="w-full accent-sky-400" />
      <p className="text-xs text-muted-foreground">{hint}</p>
    </div>
  )
}

function Choice({ label, value, options, onChange }: { label: string; value: string; options: string[]; onChange: (v: string) => void }) {
  return (
    <div className="space-y-1.5">
      <div className="font-mono text-xs uppercase tracking-wide text-muted-foreground">{label}</div>
      <div className="flex flex-wrap gap-1.5">
        {options.map((o) => (
          <button key={o} onClick={() => onChange(o)}
                  className={`rounded-md border px-2.5 py-1 font-mono text-xs ${o === value ? "border-sky-500/60 bg-sky-500/10 text-sky-300" : "hover:bg-muted/40"}`}>
            {o}
          </button>
        ))}
      </div>
    </div>
  )
}

export function SettingsDrawer({ configs, settings, onChange }: { configs: Configs | null; settings: Settings; onChange: (s: Settings) => void }) {
  const tauE = settings.tauEntail ?? configs?.thresholds.tau_entail ?? 0.17
  const tauC = settings.tauContra ?? configs?.thresholds.tau_contra ?? 0.98
  return (
    <Sheet>
      <SheetTrigger render={<Button variant="outline" size="sm" />}><SettingsIcon /> Settings</SheetTrigger>
      <SheetContent>
        <SheetHeader>
          <SheetTitle>Pipeline settings</SheetTitle>
          <SheetDescription>Applied to the next question.</SheetDescription>
        </SheetHeader>
        {configs ? (
          <div className="space-y-6 px-4">
            <Choice label="Retriever" value={settings.retriever} options={configs.retrievers} onChange={(retriever) => onChange({ ...settings, retriever })} />
            <Choice label="LLM" value={settings.model} options={configs.models} onChange={(model) => onChange({ ...settings, model })} />
            <Choice label="Passages (k)" value={String(settings.k)} options={["3", "5", "8"]} onChange={(k) => onChange({ ...settings, k: Number(k) })} />
            <label className="flex items-center gap-2 text-sm">
              <input type="checkbox" checked={settings.mitigate} onChange={(e) => onChange({ ...settings, mitigate: e.target.checked })} />
              Regenerate once, then abstain, when most claims are flagged
            </label>
            <Slider label="Support threshold (τ entail)" min={0.01} max={0.99} value={tauE} onChange={(tauEntail) => onChange({ ...settings, tauEntail })}
                    hint="A claim is supported if the best evidence entails it at least this strongly. Raise it to be stricter: more claims get flagged." />
            <Slider label="Contradiction threshold (τ contra)" min={0.5} max={0.999} value={tauC} onChange={(tauContra) => onChange({ ...settings, tauContra })}
                    hint="A flagged claim is called contradicted, not just unsupported, if some passage contradicts it at least this strongly." />
            <Button variant="outline" size="sm" onClick={() => onChange({ ...settings, tauEntail: null, tauContra: null })}>
              Reset thresholds to config ({configs.thresholds.tau_entail} / {configs.thresholds.tau_contra})
            </Button>
          </div>
        ) : <p className="px-4 text-sm text-red-300">Backend not reachable. Start it with uvicorn on port 8000, then reopen this drawer.</p>}
      </SheetContent>
    </Sheet>
  )
}
