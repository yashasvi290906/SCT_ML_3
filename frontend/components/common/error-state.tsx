"use client";

import { motion } from "framer-motion";
import { CloudOff, ImageOff, TimerOff, AlertTriangle, RefreshCw, type LucideIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { scaleIn } from "@/lib/motion";
import { isApiError } from "@/services/api/client";

export type ErrorKind = "network" | "timeout" | "invalid_image" | "file_too_large" | "model" | "rate_limited" | "unknown";

export function errorKindFromCode(code: string): ErrorKind {
  switch (code) {
    case "network":
      return "network";
    case "timeout":
      return "timeout";
    case "invalid_image":
    case "validation_error":
      return "invalid_image";
    case "file_too_large":
    case "batch_too_large":
      return "file_too_large";
    case "model_unavailable":
      return "model";
    case "rate_limited":
      return "rate_limited";
    default:
      return "unknown";
  }
}

export function describeError(error: unknown): { kind: ErrorKind; title: string; hint: string } {
  if (isApiError(error)) {
    const kind = errorKindFromCode(error.code);
    const titles: Record<ErrorKind, string> = {
      network: "Can't reach the backend",
      timeout: "The request timed out",
      invalid_image: "We couldn't read that image",
      file_too_large: "That file is too large",
      model: "The model isn't loaded yet",
      rate_limited: "Slow down a little",
      unknown: "Something went wrong",
    };
    const hints: Record<ErrorKind, string> = {
      network: "Check your connection and make sure the API is running, then try again.",
      timeout: "The server took too long to respond. Try a smaller image or retry.",
      invalid_image: "Upload a JPEG, PNG or WebP photo of at least 50×50px. The file may be corrupted.",
      file_too_large: "Compress the image below 10 MB and try again.",
      model: "The model weights are loading on first request. Give it a moment and retry.",
      rate_limited: "You're making requests too quickly. Wait a minute before trying again.",
      unknown: error.message || "An unexpected error occurred. Please try again.",
    };
    return { kind, title: titles[kind], hint: hints[kind] };
  }
  return {
    kind: "unknown",
    title: "Something went wrong",
    hint: "An unexpected error occurred. Please try again.",
  };
}

const ICONS: Record<ErrorKind, LucideIcon> = {
  network: CloudOff,
  timeout: TimerOff,
  invalid_image: ImageOff,
  file_too_large: AlertTriangle,
  model: CloudOff,
  rate_limited: TimerOff,
  unknown: AlertTriangle,
};

interface ErrorStateProps {
  error: unknown;
  onRetry?: () => void;
  title?: string;
  hint?: string;
  compact?: boolean;
}

/** Polished, friendly error state with optional retry. */
export function ErrorState({ error, onRetry, title, hint, compact = false }: ErrorStateProps) {
  const detail = describeError(error);
  const Icon = ICONS[detail.kind];

  return (
    <motion.div
      variants={scaleIn}
      initial="hidden"
      animate="visible"
      role="alert"
      className="flex w-full flex-col items-center rounded-2xl border border-dashed bg-card px-6 py-10 text-center"
    >
      <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-destructive/10 text-destructive">
        <Icon className="h-7 w-7" aria-hidden />
      </div>
      <h2 className="font-heading text-lg font-semibold">{title ?? detail.title}</h2>
      <p className="mt-1.5 max-w-sm text-sm text-muted-foreground">{hint ?? detail.hint}</p>
      {onRetry && !compact && (
        <Button variant="outline" className="mt-5" onClick={onRetry}>
          <RefreshCw className="mr-1" aria-hidden /> Try again
        </Button>
      )}
    </motion.div>
  );
}
