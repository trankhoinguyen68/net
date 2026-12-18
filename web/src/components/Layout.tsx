import { useEffect, useState } from "react";
import { Outlet, useSearchParams } from "react-router-dom";
import { usePrefs } from "../lib/preferences";
import { CustomizePanel } from "./CustomizePanel";
import { Sidebar } from "./Sidebar";
import { StatusBar } from "./StatusBar";

export function Layout() {
  const [customizeOpen, setCustomizeOpen] = useState(false);
  const [search] = useSearchParams();
  const { prefs } = usePrefs();

  useEffect(() => {
    if (search.get("customize") === "1") setCustomizeOpen(true);
  }, [search]);

  useEffect(() => {
    document.documentElement.dataset.density = prefs.density;
  }, [prefs.density]);

  return (
    <div className="flex h-full min-h-screen bg-page">
      <Sidebar onOpenCustomize={() => setCustomizeOpen(true)} />
      <CustomizePanel
        open={customizeOpen}
        onClose={() => setCustomizeOpen(false)}
      />
      <div className="flex min-w-0 flex-1 flex-col">
        <StatusBar />
        <main className="mx-auto w-full max-w-[1440px] flex-1 overflow-y-auto px-7 pb-10 pt-1">
          <Outlet />
        </main>
      </div>
    </div>
  );
}