import type { PredictV1Response } from "@/types/v1";
import type { PredictSource } from "@/hooks/usePredict";

export interface CurrentResult {
  result: PredictV1Response;
  imageDataUrl: string;
  source: PredictSource;
}

const KEY = "petinsight.current-result";

/** Transient store for the most recent prediction (session-scoped). */
export function setCurrentResult(payload: CurrentResult): void {
  try {
    sessionStorage.setItem(KEY, JSON.stringify(payload));
  } catch {
    /* ignore */
  }
}

export function getCurrentResult(): CurrentResult | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = sessionStorage.getItem(KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as CurrentResult;
    if (!parsed?.result?.prediction) return null;
    return parsed;
  } catch {
    return null;
  }
}

export function clearCurrentResult(): void {
  try {
    sessionStorage.removeItem(KEY);
  } catch {
    /* ignore */
  }
}
