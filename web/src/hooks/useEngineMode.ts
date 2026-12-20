import { useHealth } from "./useHealth";

/** Engine coi là "lên" chỉ khi health trả về ok. */
export function useEngineMode() {
  const { health, engineDown } = useHealth();
  const engineUp = !engineDown && health?.ok === true;
  return { engineUp, engineDown, health };
}