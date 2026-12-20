import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { Health } from "../api/types";

const POLL_MS = 15_000;

export function useHealth() {
  const [health, setHealth] = useState<Health | null>(null);
  const [down, setDown] = useState(true);

  useEffect(() => {
    let cancelled = false;

    const poll = async () => {
      try {
        const h = await api.health();
        if (!cancelled) {
          setHealth(h);
          setDown(!h.ok);
        }
      } catch {
        if (!cancelled) {
          setHealth(null);
          setDown(true);
        }
      }
    };

    poll();
    const id = setInterval(poll, POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, []);

  return { health, engineDown: down };
}