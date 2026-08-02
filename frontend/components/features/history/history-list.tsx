"use client";

import * as React from "react";
import { useMemo, useState } from "react";
import { Search, Trash2, History as HistoryIcon, Download } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { EmptyState } from "@/components/common/empty-state";
import { HistoryCard } from "@/components/features/history/history-card";
import { useHistory } from "@/hooks/useHistory";
import { cn } from "@/lib/utils";

type Filter = "all" | "recognized" | "unrecognized" | "upload" | "base64" | "url";

const FILTERS: { value: Filter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "recognized", label: "Recognized" },
  { value: "unrecognized", label: "Unrecognized" },
  { value: "upload", label: "Uploads" },
  { value: "url", label: "By URL" },
];

/** Full prediction history: search, filter, delete, clear, export. */
export function HistoryList() {
  const { entries, removeEntry, clearAll } = useHistory();
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const [sortNewest, setSortNewest] = useState(true);
  const [confirmOpen, setConfirmOpen] = useState(false);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    let list = entries;
    if (filter === "recognized") list = list.filter((e) => e.recognized);
    if (filter === "unrecognized") list = list.filter((e) => !e.recognized);
    if (filter === "upload" || filter === "base64" || filter === "url") {
      list = list.filter((e) => e.source === filter);
    }
    if (q) {
      list = list.filter(
        (e) => e.prediction.toLowerCase().includes(q) || (e.top3.some((t) => t.breed.toLowerCase().includes(q))),
      );
    }
    return [...list].sort((a, b) =>
      sortNewest ? b.timestamp.localeCompare(a.timestamp) : a.timestamp.localeCompare(b.timestamp),
    );
  }, [entries, query, filter, sortNewest]);

  const exportJson = () => {
    const blob = new Blob([JSON.stringify(entries, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "petinsight-history.json";
    link.click();
    URL.revokeObjectURL(url);
  };

  const handleDelete = (id: string) => {
    removeEntry(id);
    toast.success("Prediction removed.");
  };

  if (entries.length === 0) {
    return (
      <EmptyState
        icon={HistoryIcon}
        title="No predictions yet"
        description="Upload a photo on the Identify page and your results will be saved here on this device."
      >
        <Button asChild>
          <a href="/identify">Identify a breed</a>
        </Button>
      </EmptyState>
    );
  }

  return (
    <div className="flex w-full flex-col gap-5">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
        <div className="flex-1">
          <Label htmlFor="history-search" className="mb-1.5 block">
            Search
          </Label>
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" aria-hidden />
            <Input
              id="history-search"
              type="search"
              placeholder="Search breeds…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="pl-9"
            />
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {FILTERS.map((f) => (
            <Button
              key={f.value}
              type="button"
              size="sm"
              variant={filter === f.value ? "default" : "outline"}
              onClick={() => setFilter(f.value)}
              aria-pressed={filter === f.value}
              className="rounded-full"
            >
              {f.label}
            </Button>
          ))}
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm text-muted-foreground" aria-live="polite">
          {filtered.length} of {entries.length} predictions
        </p>
        <div className="flex flex-wrap gap-2">
          <Button size="sm" variant="outline" onClick={() => setSortNewest((s) => !s)}>
            {sortNewest ? "Newest first" : "Oldest first"}
          </Button>
          <Button size="sm" variant="outline" onClick={exportJson}>
            <Download className="mr-1 h-3.5 w-3.5" aria-hidden /> Export
          </Button>
          <Dialog open={confirmOpen} onOpenChange={setConfirmOpen}>
            <DialogTrigger asChild>
              <Button size="sm" variant="destructive">
                <Trash2 className="mr-1 h-3.5 w-3.5" aria-hidden /> Clear all
              </Button>
            </DialogTrigger>
            <DialogContent>
              <DialogHeader>
                <DialogTitle>Clear all predictions?</DialogTitle>
                <DialogDescription>
                  This permanently removes all {entries.length} saved predictions from this device.
                  This action cannot be undone.
                </DialogDescription>
              </DialogHeader>
              <DialogFooter>
                <Button variant="outline" onClick={() => setConfirmOpen(false)}>
                  Keep them
                </Button>
                <Button
                  variant="destructive"
                  onClick={() => {
                    clearAll();
                    setConfirmOpen(false);
                    toast.success("History cleared.");
                  }}
                >
                  Clear all
                </Button>
              </DialogFooter>
            </DialogContent>
          </Dialog>
        </div>
      </div>

      <div
        className={cn(
          "grid gap-4",
          filtered.length > 0 && "sm:grid-cols-2",
        )}
      >
        {filtered.map((entry, index) => (
          <HistoryCard key={entry.id} entry={entry} onDelete={handleDelete} index={index} />
        ))}
      </div>

      {filtered.length === 0 && (
        <EmptyState
          icon={Search}
          title="Nothing matches"
          description="Try a different search term or filter."
        />
      )}
    </div>
  );
}
