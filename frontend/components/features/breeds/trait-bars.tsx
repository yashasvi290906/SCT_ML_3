"use client";

import { motion } from "framer-motion";
import { fadeUp } from "@/lib/motion";

export interface TraitBarProps {
  label: string;
  /** 1 – 5 */
  level: number;
  hint?: string;
}

const LEVEL_WORDS = ["Minimal", "Low", "Moderate", "High", "Very high"];

/** Converts free-text trait descriptors ("High", "Moderate") to a 1–5 level. */
export function traitLevel(value: string | null | undefined): number | null {
  if (!value) return null;
  const text = value.toLowerCase();
  if (/(very high|extreme|constant)/.test(text)) return 5;
  if (/(high|extensive|frequent)/.test(text)) return 4;
  if (/(moderate|regular|occasional)/.test(text)) return 3;
  if (/(low|minimal|rare)/.test(text)) return 2;
  if (/(none|never)/.test(text)) return 1;
  return 3;
}

/** Animated 5-segment trait scale. */
export function TraitBar({ label, level, hint }: TraitBarProps) {
  const safe = Math.min(5, Math.max(1, level));
  const word = LEVEL_WORDS[safe - 1];

  return (
    <motion.div variants={fadeUp} initial="hidden" animate="visible">
      <div className="mb-1.5 flex items-baseline justify-between gap-2">
        <span className="text-sm font-medium">{label}</span>
        <span className="text-xs text-muted-foreground">{word}</span>
      </div>
      <div className="flex gap-1.5" role="meter" aria-valuemin={1} aria-valuemax={5} aria-valuenow={safe} aria-label={`${label}: ${word}`}>
        {Array.from({ length: 5 }).map((_, i) => (
          <motion.span
            key={i}
            initial={{ scaleX: 0 }}
            animate={{ scaleX: 1 }}
            transition={{ duration: 0.3, delay: i * 0.05 }}
            className={i < safe ? "h-2 flex-1 rounded-full bg-primary" : "h-2 flex-1 rounded-full bg-muted"}
            aria-hidden
          />
        ))}
      </div>
      {hint && <p className="mt-1 text-xs text-muted-foreground">{hint}</p>}
    </motion.div>
  );
}
