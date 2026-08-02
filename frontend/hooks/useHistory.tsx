"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type { PredictSource } from "@/hooks/usePredict";
import type { PredictV1Response, TopPredictionV1 } from "@/types/v1";

export interface HistoryEntry {
  id: string;
  imageDataUrl: string;
  prediction: string;
  confidence: number;
  top3: TopPredictionV1[];
  recognized: boolean;
  latencyMs: number;
  model: string;
  modelVersion: string;
  timestamp: string;
  source: PredictSource;
}

const STORAGE_KEY = "petinsight.history";
const MAX_ENTRIES = 50;

interface HistoryContextValue {
  entries: HistoryEntry[];
  addEntry: (entry: Omit<HistoryEntry, "id" | "timestamp">) => HistoryEntry;
  removeEntry: (id: string) => void;
  clearAll: () => void;
  getEntry: (id: string) => HistoryEntry | undefined;
}

const HistoryContext = createContext<HistoryContextValue | null>(null);

function readStoredHistory(): HistoryEntry[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as HistoryEntry[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function newId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) return crypto.randomUUID();
  return `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

export function HistoryProvider({ children }: { children: React.ReactNode }) {
  const [entries, setEntries] = useState<HistoryEntry[]>([]);
  const hydrated = useRef(false);

  useEffect(() => {
    // Hydrate persisted history after mount so server/client HTML match.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setEntries(readStoredHistory());
    hydrated.current = true;
  }, []);

  useEffect(() => {
    if (!hydrated.current) return;
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(entries));
    } catch {
      /* ignore storage failures */
    }
  }, [entries]);

  const addEntry = useCallback((entry: Omit<HistoryEntry, "id" | "timestamp">) => {
    const full: HistoryEntry = {
      ...entry,
      id: newId(),
      timestamp: new Date().toISOString(),
    };
    setEntries((prev) => [full, ...prev].slice(0, MAX_ENTRIES));
    return full;
  }, []);

  const removeEntry = useCallback((id: string) => {
    setEntries((prev) => prev.filter((e) => e.id !== id));
  }, []);

  const clearAll = useCallback(() => setEntries([]), []);

  const getEntry = useCallback(
    (id: string) => entries.find((e) => e.id === id),
    [entries],
  );

  const value = useMemo(
    () => ({ entries, addEntry, removeEntry, clearAll, getEntry }),
    [entries, addEntry, removeEntry, clearAll, getEntry],
  );

  return <HistoryContext.Provider value={value}>{children}</HistoryContext.Provider>;
}

export function useHistory(): HistoryContextValue {
  const ctx = useContext(HistoryContext);
  if (!ctx) throw new Error("useHistory must be used within <HistoryProvider>");
  return ctx;
}

/** Convenience: store a prediction response in local history. Returns the created entry. */
export function useRecordPrediction() {
  const { addEntry } = useHistory();
  return useCallback(
    (response: PredictV1Response, source: PredictSource, imageDataUrl: string): HistoryEntry => {
      return addEntry({
        imageDataUrl,
        prediction: response.prediction,
        confidence: response.confidence,
        top3: response.top3,
        recognized: response.recognized,
        latencyMs: response.latency_ms,
        model: response.model,
        modelVersion: response.model_version,
        source,
      });
    },
    [addEntry],
  );
}
