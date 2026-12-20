import { createContext, useContext, useEffect, useState } from "react";
import { api } from "../api/client";
import type { Health } from "../api/types";

const POLL_MS = 15_000;

export const HealthContext = createContext<Health | null>(null);

export function useHealth() {
  const health = useContext(HealthContext);
  return { health, engineDown: !health?.ok };
}

export function useHealthPoll() {
  const [health, setHealth] = useState<Health | null>();

  useEffect(() => {
    let cancelled = false;

    const poll = async () => {
      try {
        const h = await api.health();
        if (!cancelled) setHealth(h.ok ? h : null);
      } catch {
        if (!cancelled) setHealth(null);
      }
    };

    poll();
    const id = setInterval(poll, POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, []);

  return health;
}