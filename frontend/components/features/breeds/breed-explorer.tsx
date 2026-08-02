"use client";

import * as React from "react";
import { useMemo, useState } from "react";
import { motion } from "framer-motion";
import { Search } from "lucide-react";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { ErrorState } from "@/components/common/error-state";
import { EmptyState } from "@/components/common/empty-state";
import { BreedCard } from "@/components/features/breeds/breed-card";
import { useBreeds } from "@/hooks/useBreeds";
import { staggerContainer } from "@/lib/motion";
import { cn } from "@/lib/utils";

type SpeciesFilter = "all" | "dog" | "cat";

/** Breed directory: search + species filter + grid of profile cards. */
export function BreedExplorer() {
  const { data, isLoading, isError, error, refetch } = useBreeds();
  const [query, setQuery] = useState("");
  const [species, setSpecies] = useState<SpeciesFilter>("all");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return (data?.breeds ?? []).filter((breed) => {
      if (species !== "all" && breed.species !== species) return false;
      if (!q) return true;
      return (
        breed.name.toLowerCase().includes(q) ||
        (breed.origin ?? "").toLowerCase().includes(q)
      );
    });
  }, [data, query, species]);

  if (isError) {
    return <ErrorState error={error} onRetry={() => void refetch()} />;
  }

  return (
    <div className="flex w-full flex-col gap-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" aria-hidden />
          <Input
            type="search"
            placeholder="Search 37 breeds…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="pl-9"
            aria-label="Search breeds"
          />
        </div>
        <div className="flex gap-2" role="group" aria-label="Filter by species">
          {(["all", "dog", "cat"] as const).map((value) => (
            <Button
              key={value}
              type="button"
              size="sm"
              variant={species === value ? "default" : "outline"}
              onClick={() => setSpecies(value)}
              aria-pressed={species === value}
              className="rounded-full capitalize"
            >
              {value === "all" ? "All" : value === "dog" ? "Dogs" : "Cats"}
            </Button>
          ))}
        </div>
      </div>

      <p className="text-sm text-muted-foreground" aria-live="polite">
        {isLoading ? "Loading breeds…" : `${filtered.length} breeds`}
      </p>

      {isLoading ? (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {Array.from({ length: 9 }).map((_, i) => (
            <div key={i} className="overflow-hidden rounded-xl border">
              <Skeleton className="aspect-[16/10] w-full rounded-none" />
              <div className="space-y-2 p-4">
                <Skeleton className="h-4 w-2/3" />
                <Skeleton className="h-3 w-1/3" />
              </div>
            </div>
          ))}
        </div>
      ) : filtered.length === 0 ? (
        <EmptyState
          icon={Search}
          title="No breeds found"
          description={`Nothing matches "${query}". Try a different search.`}
        />
      ) : (
        <motion.div
          variants={staggerContainer}
          initial="hidden"
          animate="visible"
          className={cn("grid gap-4 sm:grid-cols-2 lg:grid-cols-3")}
        >
          {filtered.map((breed, index) => (
            <BreedCard
              key={breed.name}
              name={breed.name}
              species={breed.species}
              origin={breed.origin}
              index={index}
            />
          ))}
        </motion.div>
      )}
    </div>
  );
}
