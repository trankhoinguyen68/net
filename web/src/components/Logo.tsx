export function LogoMark({ className = "h-5 w-5" }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" aria-hidden>
      <path
        d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5"
        stroke="currentColor"
        strokeWidth="1.75"
        strokeLinejoin="miter"
      />
      <path d="M9 12h6" stroke="currentColor" strokeWidth="1.75" />
    </svg>
  );
}

export function Frame() {
  const arm = "pointer-events-none absolute h-3.5 w-3.5 border-accent";
  return (
    <>
      <span className={`${arm} top-2.5 left-2.5 border-t border-l`} />
      <span className={`${arm} top-2.5 right-2.5 border-t border-r`} />
      <span className={`${arm} bottom-2.5 left-2.5 border-b border-l`} />
      <span className={`${arm} right-2.5 bottom-2.5 border-r border-b`} />
    </>
  );
}
