import { usePrefs } from "../lib/preferences";

export function useDensity() {
  const { prefs } = usePrefs();
  const compact = prefs.density === "compact";
  return {
    compact,
    page: compact ? "max-w-[1360px]" : "max-w-[1400px]",
    cardPad: compact ? "p-4" : "p-5",
    stack: compact ? "space-y-3" : "space-y-4",
    headerMb: compact ? "mb-4" : "mb-6",
  };
}