"use client";

import { useEffect, useState } from "react";
import { Loader2, X, ArrowLeftRight, Check, Search } from "lucide-react";
import { toast } from "sonner";

import { listBreeds } from "@/services/endpoints/breed.service";
import { compareBreeds } from "@/services/endpoints/comparison.service";
import type { BreedComparisonResponse, BreedSummary } from "@/types";

const COMPARISON_FIELDS: { key: keyof ComparisonRow; label: string }[] = [
  { key: "species", label: "Species" },
  { key: "origin", label: "Origin" },
  { key: "country", label: "Country" },
  { key: "lifespan", label: "Lifespan" },
  { key: "weight", label: "Weight" },
  { key: "height", label: "Height" },
  { key: "coat_type", label: "Coat Type" },
  { key: "temperament", label: "Temperament" },
  { key: "energy_level", label: "Energy Level" },
  { key: "trainability", label: "Trainability" },
  { key: "exercise_needs", label: "Exercise Needs" },
  { key: "grooming_needs", label: "Grooming Needs" },
  { key: "health_issues", label: "Health Issues" },
  { key: "diet", label: "Diet" },
  { key: "climate_suitability", label: "Climate" },
  { key: "apartment_friendly", label: "Apartment Friendly" },
  { key: "good_with_children", label: "Good with Children" },
  { key: "good_with_other_pets", label: "Good with Other Pets" },
];

type ComparisonRow = Record<string, string>;

export default function ComparisonClient() {
  const [breeds, setBreeds] = useState<BreedSummary[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [search, setSearch] = useState("");
  const [open, setOpen] = useState(false);
  const [result, setResult] = useState<BreedComparisonResponse | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    (async () => {
      try {
        const res = await listBreeds();
        setBreeds(res.breeds);
      } catch {
        toast.error("Could not load the breed list", {
          description: "Check your connection and try again.",
        });
      }
    })();
  }, []);

  function toggleBreed(name: string) {
    setSelected((prev) =>
      prev.includes(name) ? prev.filter((b) => b !== name) : [...prev, name],
    );
    setResult(null);
  }

  async function handleCompare() {
    if (selected.length < 2) return;
    setLoading(true);
    setResult(null);
    try {
      const res = await compareBreeds(selected);
      setResult(res);
    } catch {
      toast.error("Comparison failed", {
        description: "We could not compare these breeds right now. Please try again.",
      });
    }
    setLoading(false);
  }

  const filtered = breeds.filter((b) =>
    b.name.toLowerCase().includes(search.toLowerCase()),
  );

  return (
    <div className="space-y-6">
      <div className="rounded-lg border bg-card p-5">
        <div className="mb-4 flex items-center gap-3">
          <ArrowLeftRight className="h-5 w-5 text-pet" aria-hidden="true" />
          <div>
            <h2 className="text-sm font-semibold">Select Breeds to Compare</h2>
            <p className="text-xs text-muted-foreground">
              Choose 2–10 breeds and click Compare to see them side by side.
            </p>
          </div>
        </div>

        <div className="relative mb-3">
          <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" aria-hidden="true" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            onFocus={() => setOpen(true)}
            placeholder="Search breeds..."
            className="w-full rounded-lg border border-input bg-background py-2 pl-10 pr-3 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-pet"
            aria-label="Search available breeds"
          />
        </div>

        {open && filtered.length > 0 && (
          <div className="mb-3 max-h-48 overflow-y-auto rounded-lg border bg-background">
            {filtered.map((b) => (
              <button
                key={b.name}
                type="button"
                onClick={() => toggleBreed(b.name)}
                className={`flex w-full items-center gap-2 px-3 py-2 text-left text-sm transition-colors hover:bg-muted ${
                  selected.includes(b.name) ? "bg-pet-muted font-medium text-pet" : ""
                }`}
              >
                <div className={`flex h-4 w-4 items-center justify-center rounded border ${
                  selected.includes(b.name) ? "border-pet bg-pet text-white" : "border-input"
                }`}>
                  {selected.includes(b.name) && <Check className="h-3 w-3" />}
                </div>
                <span>{b.name}</span>
                <span className="ml-auto text-xs text-muted-foreground capitalize">{b.species}</span>
              </button>
            ))}
          </div>
        )}

        {selected.length > 0 && (
          <div className="mb-4 flex flex-wrap gap-2">
            {selected.map((name) => (
              <span
                key={name}
                className="flex items-center gap-1 rounded-full bg-pet-muted px-3 py-1 text-xs font-medium text-pet"
              >
                {name}
                <button
                  type="button"
                  onClick={() => toggleBreed(name)}
                  className="ml-0.5 rounded-full p-0.5 transition-colors hover:bg-pet/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-pet"
                  aria-label={`Remove ${name}`}
                >
                  <X className="h-3 w-3" />
                </button>
              </span>
            ))}
          </div>
        )}

        <button
          type="button"
          onClick={handleCompare}
          disabled={selected.length < 2 || loading}
          className="flex w-full items-center justify-center gap-2 rounded-lg bg-pet px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-pet/90 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {loading ? (
            <><Loader2 className="h-4 w-4 animate-spin" /> Comparing…</>
          ) : (
            <><ArrowLeftRight className="h-4 w-4" /> Compare ({selected.length})</>
          )}
        </button>
      </div>

      {result && <ComparisonTable result={result} />}
    </div>
  );
}

function ComparisonTable({ result }: { result: BreedComparisonResponse }) {
  const breedNames = result.breeds.map((b) => b.breed);

  const rows: ComparisonRow[] = COMPARISON_FIELDS.map((field) => {
    const row: ComparisonRow = { _label: field.label };
    for (const b of result.breeds) {
      const val = b.details[field.key as keyof typeof b.details];
      row[b.breed] = val !== undefined ? String(val) : "";
    }
    return row;
  });

  return (
    <div className="overflow-x-auto rounded-lg border">
      <table className="w-full text-sm" role="table" aria-label="Breed comparison">
        <thead>
          <tr className="border-b bg-muted/50">
            <th scope="col" className="p-3 text-left text-xs font-medium text-muted-foreground">Trait</th>
            {breedNames.map((name) => (
              <th key={name} scope="col" className="p-3 text-left text-xs font-semibold">{name}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const values = breedNames.map((n) => row[n]);
            const allSame = values.every((v) => v === values[0]);
            return (
              <tr key={row._label} className={`border-b last:border-0 ${
                allSame ? "bg-green-50/50 dark:bg-green-950/20" : ""
              }`}>
                <td className="p-3 text-xs font-medium text-muted-foreground">
                  {row._label}
                  {allSame && <Check className="ml-1 inline h-3 w-3 text-green-600" aria-label="Shared trait" />}
                </td>
                {breedNames.map((name) => (
                  <td key={name} className="p-3 text-xs capitalize">{row[name]}</td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>

      {result.shared_traits.length > 0 && (
        <div className="border-t bg-muted/30 p-3">
          <p className="text-xs font-medium text-muted-foreground">
            <Check className="mr-1 inline h-3 w-3 text-green-600" />
            Shared traits: {result.shared_traits.join(", ")}
          </p>
        </div>
      )}
    </div>
  );
}
