"use client";

import { motion, useReducedMotion } from "framer-motion";
import { cn, formatPercent } from "@/lib/utils";
import { confidenceColor } from "@/components/features/predict/confidence-meter";
import type { TopPredictionV1 } from "@/types/v1";

interface Top3ChartProps {
  top3: TopPredictionV1[];
  className?: string;
}

/** Animated horizontal probability bars for the top-3 predictions. */
export function Top3Chart({ top3, className }: Top3ChartProps) {
  const reduceMotion = useReducedMotion();
  const max = Math.max(...top3.map((t) => t.confidence), 1);

  return (
    <ul className={cn("space-y-3", className)} aria-label="Top ranked predictions">
      {top3.map((item, index) => {
        const barWidth = reduceMotion ? `${item.confidence}%` : `${(item.confidence / max) * 100}%`;
        return (
          <li key={item.breed} className="group">
            <div className="mb-1 flex items-baseline justify-between gap-3">
              <span className="flex items-center gap-2 text-sm font-medium">
                <span
                  className={cn(
                    "flex h-5 w-5 items-center justify-center rounded-full text-[10px] font-semibold",
                    index === 0 ? "bg-primary text-primary-foreground" : "bg-muted text-muted-foreground",
                  )}
                  aria-hidden
                >
                  {index + 1}
                </span>
                <span className="truncate">{item.breed}</span>
              </span>
              <span className="text-sm tabular-nums font-semibold" style={{ color: confidenceColor(item.confidence) }}>
                {formatPercent(item.confidence)}
              </span>
            </div>
            <div
              className="h-2 overflow-hidden rounded-full bg-secondary"
              role="progressbar"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(item.confidence)}
              aria-label={`${item.breed} confidence`}
            >
              <motion.div
                className="h-full rounded-full"
                style={{ backgroundColor: confidenceColor(item.confidence) }}
                initial={{ width: 0 }}
                animate={{ width: barWidth }}
                transition={{ duration: 0.8, ease: "easeOut", delay: 0.15 * index }}
              />
            </div>
          </li>
        );
      })}
    </ul>
  );
}
