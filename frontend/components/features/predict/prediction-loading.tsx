"use client";

import * as React from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ScanSearch, BrainCircuit, Gauge, Sparkles } from "lucide-react";
import { Progress } from "@/components/ui/progress";

const STAGES = [
  { icon: ScanSearch, label: "Analysing image…" },
  { icon: BrainCircuit, label: "Extracting visual features…" },
  { icon: Gauge, label: "Scoring 37 breeds…" },
  { icon: Sparkles, label: "Generating the verdict…" },
];

const STAGE_MS = 1600;

/** Engaging, non-blocking loading state for the prediction pipeline. */
export function PredictionLoading({ progress }: { progress: number }) {
  const [stage, setStage] = React.useState(0);

  React.useEffect(() => {
    const interval = window.setInterval(() => {
      setStage((s) => (s + 1) % STAGES.length);
    }, STAGE_MS);
    return () => window.clearInterval(interval);
  }, []);

  const current = STAGES[stage];

  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.98 }}
      animate={{ opacity: 1, scale: 1 }}
      exit={{ opacity: 0, scale: 0.98 }}
      role="status"
      aria-live="polite"
      className="flex w-full max-w-md flex-col items-center rounded-2xl border bg-card p-8 shadow-sm"
    >
      <div className="relative mb-6 flex h-20 w-20 items-center justify-center">
        <motion.span
          className="absolute inset-0 rounded-full border-2 border-primary/20 border-t-primary"
          animate={{ rotate: 360 }}
          transition={{ repeat: Infinity, duration: 1.1, ease: "linear" }}
          aria-hidden
        />
        <AnimatePresence mode="wait">
          <motion.div
            key={stage}
            initial={{ opacity: 0, scale: 0.7 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.7 }}
            transition={{ duration: 0.2 }}
            className="text-primary"
          >
            <current.icon className="h-8 w-8" />
          </motion.div>
        </AnimatePresence>
      </div>

      <AnimatePresence mode="wait">
        <motion.p
          key={stage}
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -6 }}
          transition={{ duration: 0.2 }}
          className="text-base font-medium"
        >
          {current.label}
        </motion.p>
      </AnimatePresence>

      <p className="mt-1 text-xs text-muted-foreground">
        The model usually answers in under a second.
      </p>

      <div className="mt-6 w-full">
        <Progress value={progress} />
      </div>
    </motion.div>
  );
}
