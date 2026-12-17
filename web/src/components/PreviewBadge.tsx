import { Eye } from "lucide-react";
import { ICON } from "./icons";

export function PreviewBadge() {
  return (
    <span className="inline-flex items-center gap-1 rounded-full border border-amber-900/40 bg-amber-950/30 px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide text-amber-200/90">
      <Eye className={ICON.sm} strokeWidth={ICON.stroke} />
      Xem trước
    </span>
  );
}