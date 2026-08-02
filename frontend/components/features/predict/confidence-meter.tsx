"use client";

import * as React from "react";
import { motion, useReducedMotion } from "framer-motion";
import { cn, formatPercent } from "@/lib/utils";

const R = 52;
const CIRCUMFERENCE = 2 * Math.PI * R;

/** Semantic colour for a confidence value (0–100). */
export function confidenceColor(value: number): string {
  if (value >= 80) return "var(--chart-1)";
  if (value >= 60) return "var(--chart-2)";
  return "var(--chart-3)";
}

interface ConfidenceMeterProps {
  value: number;
  size?: number;
  className?: string;
}

/** Animated circular confidence gauge with count-up label. */
export function ConfidenceMeter({ value, size = 140, className }: ConfidenceMeterProps) {
  const reduceMotion = useReducedMotion();
  const [display, setDisplay] = React.useState(0);
  const clamped = Math.min(100, Math.max(0, value));
  const color = confidenceColor(clamped);

  React.useEffect(() => {
    if (reduceMotion) return;
    let raf = 0;
    const start = performance.now();
    const duration = 900;
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      setDisplay(clamped * (1 - Math.pow(1 - t, 3)));
      if (t < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [clamped, reduceMotion]);

  const shown = reduceMotion ? clamped : display;
  const offset = CIRCUMFERENCE * (1 - shown / 100);

  return (
    <div
      className={cn("relative inline-flex items-center justify-center", className)}
      style={{ width: size, height: size }}
      role="meter"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(clamped)}
      aria-label="Top prediction confidence"
    >
      <svg width={size} height={size} viewBox="0 0 120 120" className="-rotate-90">
        <circle cx="60" cy="60" r={R} fill="none" stroke="var(--muted)" strokeWidth="9" />
        <motion.circle
          cx="60"
          cy="60"
          r={R}
          fill="none"
          stroke={color}
          strokeWidth="9"
          strokeLinecap="round"
          strokeDasharray={CIRCUMFERENCE}
          initial={{ strokeDashoffset: CIRCUMFERENCE }}
          animate={{ strokeDashoffset: offset }}
          transition={{ duration: 0.9, ease: "easeOut" }}
        />
      </svg>
      <div className="absolute flex flex-col items-center">
        <motion.span
          key={Math.round(display)}
          initial={reduceMotion ? false : { opacity: 0.4, scale: 0.94 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.2 }}
          className="text-3xl font-semibold tabular-nums tracking-tight"
          style={{ color }}
        >
          {formatPercent(shown, 0)}
        </motion.span>
        <span className="mt-0.5 text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
          confidence
        </span>
      </div>
    </div>
  );
}
