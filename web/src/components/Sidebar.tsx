import {
  BookOpen,
  FlaskConical,
  FolderKanban,
  LayoutGrid,
  Sparkles,
  Terminal,
} from "lucide-react";
import { NavLink } from "react-router-dom";
import { useAsync } from "../hooks/useAsync";
import { api } from "../api/client";
import { LogoMark } from "./Logo";
import { SidebarStatusMini } from "./StatusBar";

const nav = [
  { to: "/", label: "Thử", icon: Sparkles, end: true },
  { to: "/shop", label: "Shop", icon: LayoutGrid },
  { to: "/train", label: "Train", icon: FlaskConical },
  { to: "/api", label: "API", icon: Terminal },
  { to: "/library", label: "Thư viện", icon: BookOpen },
  { to: "/projects", label: "Dự án", icon: FolderKanban },
];

function linkClass({ isActive }: { isActive: boolean }) {
  return `flex items-center gap-3 rounded-xl px-3 py-2 text-sm transition-colors ${
    isActive
      ? "bg-[#2a2a2a] text-white"
      : "text-muted hover:bg-[#1f1f1f] hover:text-white"
  }`;
}

export function Sidebar() {
  const { data } = useAsync(() => api.projects(), []);
  const projects = data?.projects ?? [];

  return (
    <aside className="flex h-full w-[240px] shrink-0 flex-col border-r border-border bg-page">
      <div className="flex items-center gap-2 px-4 pt-5 pb-4">
        <LogoMark />
        <span className="text-lg font-semibold tracking-tight text-white">
          Nét
        </span>
        <span className="rounded border border-border px-1 py-0.5 text-[10px] font-medium text-muted">
          BETA
        </span>
      </div>

      <nav className="flex flex-col gap-0.5 px-3">
        {nav.map(({ to, label, icon: Icon, end }) => (
          <NavLink key={to} to={to} end={end} className={linkClass}>
            <Icon className="h-4 w-4 shrink-0 opacity-80" strokeWidth={1.75} />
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
                  className="block truncate rounded-lg px-3 py-1.5 text-xs text-muted hover:bg-[#1f1f1f] hover:text-white"
                >
                  {p.name}
                </NavLink>
              </li>
            ))}
          </ul>
        )}
      </div>

      <div className="border-t border-border p-3">
        <SidebarStatusMini />
      </div>
    </aside>
  );
}