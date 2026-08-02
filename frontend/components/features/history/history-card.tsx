"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { Trash2, ArrowUpRight, Link2, Camera, Image as ImageIcon } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { fadeUp } from "@/lib/motion";
import { formatDate, formatDuration, formatPercent } from "@/lib/utils";
import type { HistoryEntry } from "@/hooks/useHistory";

const SOURCE_ICON = { upload: Camera, base64: ImageIcon, url: Link2 } as const;
const SOURCE_LABEL = { upload: "Upload", base64: "Image", url: "URL" } as const;

interface HistoryCardProps {
  entry: HistoryEntry;
  onDelete: (id: string) => void;
  index?: number;
}

/** One saved prediction: thumbnail, verdict, metadata, reopen + delete. */
export function HistoryCard({ entry, onDelete, index = 0 }: HistoryCardProps) {
  const SourceIcon = SOURCE_ICON[entry.source];

  return (
    <motion.div
      variants={fadeUp}
      initial="hidden"
      animate="visible"
      transition={{ delay: Math.min(index * 0.04, 0.3) }}
      className="group relative"
    >
      <Card className="overflow-hidden transition-shadow duration-200 group-hover:shadow-md">
        <Link
          href={`/results?id=${entry.id}`}
          className="flex gap-4 p-4 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring"
          aria-label={`Open prediction for ${entry.prediction}`}
        >
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={entry.imageDataUrl}
            alt=""
            className="h-20 w-20 shrink-0 rounded-lg bg-muted object-cover"
            loading="lazy"
          />
          <div className="min-w-0 flex-1">
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <p className="truncate font-heading text-base font-semibold">{entry.prediction}</p>
                <p className="mt-0.5 text-xs text-muted-foreground">
                  {formatDate(entry.timestamp)} · {formatDuration(entry.latencyMs)}
                </p>
              </div>
              <Badge variant={entry.recognized ? "success" : "warning"} className="shrink-0">
                {formatPercent(entry.confidence)}
              </Badge>
            </div>
            <div className="mt-2 flex items-center gap-2 text-xs text-muted-foreground">
              <SourceIcon className="h-3.5 w-3.5" aria-hidden />
              <span>{SOURCE_LABEL[entry.source]}</span>
              <span aria-hidden>·</span>
              <span className="truncate">v{entry.modelVersion}</span>
              <ArrowUpRight
                className="ml-auto h-3.5 w-3.5 opacity-0 transition-opacity group-hover:opacity-100"
                aria-hidden
              />
            </div>
          </div>
        </Link>
      </Card>
      <Button
        type="button"
        variant="ghost"
        size="icon"
        className="absolute right-2 top-2 h-7 w-7 rounded-full bg-background/80 text-muted-foreground opacity-0 backdrop-blur transition-opacity hover:text-destructive focus-visible:opacity-100 group-hover:opacity-100"
        onClick={() => onDelete(entry.id)}
        aria-label={`Delete prediction for ${entry.prediction}`}
      >
        <Trash2 className="h-3.5 w-3.5" />
      </Button>
    </motion.div>
  );
}
