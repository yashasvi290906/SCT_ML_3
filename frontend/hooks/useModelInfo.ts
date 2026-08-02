"use client";

import { useQuery } from "@tanstack/react-query";
import {
  getConfigV1,
  getModelInfoV1,
  getVersionV1,
} from "@/services/endpoints/metadata-v1.service";

export const MODEL_INFO_KEY = ["model-info"] as const;
export const CONFIG_KEY = ["config"] as const;
export const VERSION_KEY = ["version"] as const;

/** Model metadata + live load state. */
export function useModelInfo() {
  return useQuery({
    queryKey: MODEL_INFO_KEY,
    queryFn: getModelInfoV1,
    staleTime: 60 * 1000,
  });
}

/** Runtime configuration snapshot. */
export function useConfig() {
  return useQuery({
    queryKey: CONFIG_KEY,
    queryFn: getConfigV1,
    staleTime: 60 * 1000,
  });
}

/** App + API version metadata. */
export function useVersion() {
  return useQuery({
    queryKey: VERSION_KEY,
    queryFn: getVersionV1,
    staleTime: 60 * 60 * 1000,
  });
}
