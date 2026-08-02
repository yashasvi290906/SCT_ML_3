"use client";

import { keepPreviousData, useQuery } from "@tanstack/react-query";
import {
  getBreedV1,
  listBreedsV1,
} from "@/services/endpoints/metadata-v1.service";

export const BREEDS_QUERY_KEY = ["breeds"] as const;
export const BREED_DETAIL_KEY = ["breed"] as const;

/** All supported breeds (stale-while-revalidate, cached for 10 minutes). */
export function useBreeds() {
  return useQuery({
    queryKey: BREEDS_QUERY_KEY,
    queryFn: listBreedsV1,
    staleTime: 10 * 60 * 1000,
    placeholderData: keepPreviousData,
  });
}

/** Full profile for a single breed. */
export function useBreed(name: string | null) {
  return useQuery({
    queryKey: [...BREED_DETAIL_KEY, name],
    queryFn: () => getBreedV1(name as string),
    enabled: Boolean(name),
    staleTime: 10 * 60 * 1000,
  });
}
