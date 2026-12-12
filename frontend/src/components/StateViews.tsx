import { Button } from "@/components/ui/button"

export function ErrorState({ message, onRetry }: { message: string; onRetry: () => void }) {
  return (
    <div role="alert" className="rounded-md border border-red-500/40 bg-red-500/10 p-4 text-sm text-red-200">
      <p className="mb-3">{message}</p>
      <Button variant="outline" size="sm" onClick={onRetry}>Retry</Button>
    </div>
  )
}

export function Empty({ title, children }: { title: string; children?: React.ReactNode }) {
  return (
    <div className="rounded-md border border-dashed p-6 text-center">
      <p className="text-sm font-medium">{title}</p>
      {children && <p className="mt-1 text-xs text-muted-foreground">{children}</p>}
    </div>
  )
}

/** Shown when the API or Ollama is down, with the exact command that fixes it. */
export function Banner({ kind }: { kind: "backend" | "ollama" }) {
  const text = kind === "backend"
    ? ["The GroundCheck API is not reachable.", ".venv\\Scripts\\python -m uvicorn groundcheck.api:app --port 8000"]
    : ["Ollama is not running, so questions cannot be answered.", "ollama serve"]
  return (
    <div role="alert" className="mb-4 rounded-md border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-sm text-amber-100">
      {text[0]} Start it with: <code className="rounded bg-black/40 px-1.5 py-0.5 font-mono text-xs">{text[1]}</code>
    </div>
  )
}
