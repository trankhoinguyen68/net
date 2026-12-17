import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useSyncExternalStore,
  type ReactNode,
} from "react";
import type { RunPreset } from "../api/types";

export type NavId =
  | "try"
  | "compare"
  | "batch"
  | "shop"
  | "train"
  | "dataset"
  | "api"
  | "library"
  | "package"
  | "projects";

export type Density = "comfortable" | "compact";
export type DevicePref = "auto" | "cuda" | "mps" | "cpu";

export interface TryPrefs {
  confidence: number;
  iou: number;
  maxBoxes: number;
  imageSize: number;
  showLabels: boolean;
  classFilter: string;
}

export interface Preferences {
  navVisible: Record<NavId, boolean>;
  density: Density;
  trainDefaultPreset: RunPreset;
  devicePref: DevicePref;
  try: TryPrefs;
}

const STORAGE_KEY = "net.preferences.v1";

const defaultPrefs: Preferences = {
  navVisible: {
    try: true,
    compare: true,
    batch: true,
    shop: true,
    train: true,
    dataset: true,
    api: true,
    library: true,
    package: true,
    projects: true,
  },
  density: "comfortable",
  trainDefaultPreset: "standard",
  devicePref: "auto",
  try: {
    confidence: 0.25,
    iou: 0.45,
    maxBoxes: 100,
    imageSize: 640,
    showLabels: true,
    classFilter: "",
  },
};

let cache: Preferences = load();
const listeners = new Set<() => void>();

function load(): Preferences {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...defaultPrefs, navVisible: { ...defaultPrefs.navVisible } };
    const parsed = JSON.parse(raw) as Partial<Preferences>;
    return {
      ...defaultPrefs,
      ...parsed,
      navVisible: { ...defaultPrefs.navVisible, ...parsed.navVisible },
      try: { ...defaultPrefs.try, ...parsed.try },
    };
  } catch {
    return { ...defaultPrefs, navVisible: { ...defaultPrefs.navVisible } };
  }
}

function save(next: Preferences) {
  cache = next;
  localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  listeners.forEach((l) => l());
}

function subscribe(cb: () => void) {
  listeners.add(cb);
  return () => listeners.delete(cb);
}

function getSnapshot() {
  return cache;
}

export function usePreferences() {
  const prefs = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);

  const patch = useCallback((partial: Partial<Preferences>) => {
    save({ ...cache, ...partial });
  }, []);

  const setNavVisible = useCallback((id: NavId, visible: boolean) => {
    save({
      ...cache,
      navVisible: { ...cache.navVisible, [id]: visible },
    });
  }, []);

  const setTry = useCallback((partial: Partial<TryPrefs>) => {
    save({ ...cache, try: { ...cache.try, ...partial } });
  }, []);

  return useMemo(
    () => ({ prefs, patch, setNavVisible, setTry }),
    [prefs, patch, setNavVisible, setTry],
  );
}

const Ctx = createContext<ReturnType<typeof usePreferences> | null>(null);

export function PreferencesProvider({ children }: { children: ReactNode }) {
  const value = usePreferences();
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function usePrefs() {
  const ctx = useContext(Ctx);
  if (!ctx) throw new Error("usePrefs trong PreferencesProvider");
  return ctx;
}

export const PROJECT_META_KEY = "net.project.meta.v1";

export type ProjectMeta = { color: string; defaultModelId: string };

export function loadProjectMeta(): Record<string, ProjectMeta> {
  try {
    return JSON.parse(localStorage.getItem(PROJECT_META_KEY) ?? "{}");
  } catch {
    return {};
  }
}

export function saveProjectMeta(id: string, meta: ProjectMeta) {
  const all = loadProjectMeta();
  all[id] = meta;
  localStorage.setItem(PROJECT_META_KEY, JSON.stringify(all));
}