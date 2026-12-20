import { Eye } from "lucide-react";
import { ICON } from "./icons";

export function PreviewBadge() {
  return (
    <span className="inline-flex items-center gap-1 rounded-sm border border-accent/30 bg-accent/10 px-1.5 py-0.5 text-[10px] font-medium tracking-wide text-accent">
      <Eye className={ICON.sm} strokeWidth={ICON.stroke} />
      Xem trước
    </span>
  );
}