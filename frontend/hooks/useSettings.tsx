"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import type { ExplainColormap, ExplainMethod } from "@/types/v1";

export interface AppSettings {
  /** Number of ranked predictions requested per image. */
  defaultTopK: number;
  /** Grad-CAM variant used for explainability. */
  explainMethod: ExplainMethod;
  /** Colour map used to render heatmaps. */
  explainColormap: ExplainColormap;
  /** Heatmap overlay opacity (0.2 – 1.0). */
  explainOpacity: number;
  /** Whether predictions are recorded in local history. */
  historyEnabled: boolean;
}

export const DEFAULT_SETTINGS: AppSettings = {
  defaultTopK: 3,
  explainMethod: "gradcam",
  explainColormap: "jet",
  explainOpacity: 0.6,
  historyEnabled: true,
};

const STORAGE_KEY = "petinsight.settings";

interface SettingsContextValue {
  settings: AppSettings;
  update: (patch: Partial<AppSettings>) => void;
  reset: () => void;
}

const SettingsContext = createContext<SettingsContextValue | null>(null);

function readStoredSettings(): AppSettings {
  if (typeof window === "undefined") return DEFAULT_SETTINGS;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_SETTINGS;
    return { ...DEFAULT_SETTINGS, ...(JSON.parse(raw) as Partial<AppSettings>) };
  } catch {
    return DEFAULT_SETTINGS;
  }
}

export function SettingsProvider({ children }: { children: React.ReactNode }) {
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const hydrated = useRef(false);

  useEffect(() => {
    // Hydrate persisted settings after mount so server/client HTML match.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setSettings(readStoredSettings());
    hydrated.current = true;
  }, []);

  useEffect(() => {
    if (!hydrated.current) return;
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
    } catch {
      /* storage may be unavailable (private mode) — settings stay in memory */
    }
  }, [settings]);

  const update = useCallback((patch: Partial<AppSettings>) => {
    setSettings((prev) => ({ ...prev, ...patch }));
  }, []);

  const reset = useCallback(() => setSettings(DEFAULT_SETTINGS), []);

  const value = useMemo(() => ({ settings, update, reset }), [settings, update, reset]);

  return <SettingsContext.Provider value={value}>{children}</SettingsContext.Provider>;
}

export function useSettings(): SettingsContextValue {
  const ctx = useContext(SettingsContext);
  if (!ctx) throw new Error("useSettings must be used within <SettingsProvider>");
  return ctx;
}
