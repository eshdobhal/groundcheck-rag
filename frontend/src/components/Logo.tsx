// Document with a check mark: "a checked answer". Same artwork as public/favicon.svg.
export function Logo({ className = "size-6" }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} role="img" aria-label="GroundCheck logo">
      <path d="M9 5h10l5 5v17H9z" fill="none" stroke="#a1a1aa" strokeWidth="1.6" strokeLinejoin="round" />
      <path d="M19 5v5h5" fill="none" stroke="#a1a1aa" strokeWidth="1.6" strokeLinejoin="round" />
      <path d="M12.5 18.5l3 3 5.5-6.5" fill="none" stroke="#38bdf8" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}
