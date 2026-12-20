import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { HealthContext, useHealthPoll } from "./hooks/useHealth";
import { Button, LoadingBlock } from "./components/ui";
import "./index.css";

function Studio() {
  const health = useHealthPoll();
  if (health === undefined) return <LoadingBlock />;
  if (!health && import.meta.env.PROD) {
    return (
      <main className="mx-auto max-w-lg space-y-4 p-10">
        <h1 className="text-xl font-semibold">Mất kết nối với Nét Studio</h1>
        <p className="text-muted">Kiểm tra tiến trình Python. Studio sẽ tự kết nối lại.</p>
        <Button onClick={() => window.location.reload()}>Thử lại</Button>
      </main>
    );
  }
  return (
    <HealthContext.Provider value={health}>
      <App key={health ? "live" : "preview"} />
    </HealthContext.Provider>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Studio />
  </StrictMode>,
);