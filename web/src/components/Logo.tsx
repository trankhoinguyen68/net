export function LogoMark({ className = "h-5 w-5" }: { className?: string }) {
  return (
    <svg
      className={className}
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden
    >
      <circle
        cx="12"
        cy="12"
        r="8"
        stroke="#3DDC97"
        strokeWidth="2"
      />
      <circle cx="12" cy="12" r="3" fill="#3DDC97" />
      <path
        d="M12 4v3M12 17v3M4 12h3M17 12h3"
        stroke="#3DDC97"
        strokeWidth="1.5"
        strokeLinecap="round"
        opacity="0.5"
      />
    </svg>
  );
}