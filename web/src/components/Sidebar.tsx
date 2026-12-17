import {
  BookOpen,
  Database,
  FlaskConical,
  FolderKanban,
  LayoutGrid,
  Package,
  Settings2,
  Sparkles,
  Terminal,
} from "lucide-react";
import { useMemo, useState } from "react";
import { NavLink } from "react-router-dom";
import { api } from "../api/client";
import { useAsync } from "../hooks/useAsync";
import { useEngineMode } from "../hooks/useEngineMode";
import type { NavId } from "../lib/preferences";
import { loadProjectMeta, usePrefs } from "../lib/preferences";
import { previewProjects } from "../lib/previewData";
import { ICON } from "./icons";
import { LogoMark } from "./Logo";
import { SidebarStatusMini } from "./StatusBar";

const nav: {
  to: string;
  id: NavId;
  label: string;
  icon: typeof Sparkles;
  end?: boolean;
}[] = [
  { to: "/", id: "try", label: "Thử", icon: Sparkles, end: true },
  { to: "/shop", id: "shop", label: "Shop", icon: LayoutGrid },
  { to: "/train", id: "train", label: "Train", icon: FlaskConical },
  { to: "/dataset", id: "dataset", label: "Dữ liệu", icon: Database },
  { to: "/api", id: "api", label: "API", icon: Terminal },
  { to: "/library", id: "library", label: "Thư viện", icon: BookOpen },
  { to: "/package", id: "package", label: "Đóng gói", icon: Package },
  { to: "/projects", id: "projects", label: "Dự án", icon: FolderKanban },
];

function linkClass({ isActive }: { isActive: boolean }, compact: boolean) {
  return `flex items-center gap-3 rounded-xl px-3 ${
    compact ? "py-1.5" : "py-2"
  } text-sm transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent/50 ${
    isActive
      ? "bg-[#2a2a2a] text-white"
      : "text-muted hover:bg-[#1f1f1f] hover:text-white"
  }`;
}

export function Sidebar({
  onOpenCustomize,
}: {
  onOpenCustomize: () => void;
}) {
  const { prefs } = usePrefs();
  const { engineUp } = useEngineMode();
  const compact = prefs.density === "compact";
  const { data } = useAsync(() => api.projects(), [], engineUp);
  const [metaTick, setMetaTick] = useState(0);
  const meta = useMemo(() => loadProjectMeta(), [metaTick]);

  const projects = engineUp
    ? (data?.projects ?? [])
    : previewProjects;

  const visibleNav = nav.filter((n) => prefs.navVisible[n.id]);

  return (
    <aside className="flex h-full w-[240px] shrink-0 flex-col border-r border-border bg-page">
      <div
        className={`flex items-center gap-2 px-4 ${compact ? "pt-4 pb-3" : "pt-5 pb-4"}`}
      >
        <LogoMark />
        <span className="flex min-w-0 items-baseline gap-1.5">
          <span className="text-lg font-semibold tracking-tight text-white">
            Nét
          </span>
          <span className="text-sm font-medium tracking-tight text-[#a8a8a8]">
            Studio
          </span>
        </span>
        <span className="shrink-0 rounded border border-border px-1 py-0.5 text-[10px] font-medium text-muted">
          BETA
        </span>
      </div>

      <nav className="flex flex-col gap-0.5 px-3">
        {visibleNav.map(({ to, label, icon: Icon, end }) => (
          <NavLink key={to} to={to} end={end} className={(s) => linkClass(s, compact)}>
            <Icon className={ICON.sm} strokeWidth={ICON.stroke} />
            {label}
          </NavLink>
        ))}
      </nav>

      <div className="mt-6 flex-1 overflow-hidden px-3">
        <p className="mb-2 px-3 text-xs font-medium text-[#666]">Dự án</p>
        {projects.length === 0 ? (
          <p className="px-3 text-xs text-[#555]">Chưa có dự án</p>
        ) : (
          <ul className="space-y-0.5 overflow-y-auto">
            {projects.slice(0, 8).map((p) => (
              <li key={p.id}>
                <NavLink
                  to="/projects"
                  className="flex items-center gap-2 truncate rounded-lg px-3 py-1.5 text-xs text-muted hover:bg-[#1f1f1f] hover:text-white"
                >
                  <span
                    className="h-2 w-2 shrink-0 rounded-full"
                    style={{
                      backgroundColor:
                        meta[p.id]?.color ?? "#3DDC97",
                    }}
                  />
                  <span className="truncate">{p.name}</span>
                </NavLink>
              </li>
            ))}
          </ul>
        )}
      </div>

      <div className="space-y-2 border-t border-border p-3">
        <SidebarStatusMini />
        <button
          type="button"
          onClick={() => {
            setMetaTick((t) => t + 1);
            onOpenCustomize();
          }}
          className="flex w-full items-center gap-2 rounded-xl px-3 py-2 text-sm text-muted transition-colors hover:bg-[#1f1f1f] hover:text-white focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent/50"
        >
          <Settings2 className={ICON.sm} strokeWidth={ICON.stroke} />
          Tùy chỉnh
        </button>
      </div>
    </aside>
  );
}