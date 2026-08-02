"use client";

import { motion } from "framer-motion";
import { WifiOff, Loader2 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import type { HealthStatus } from "@/hooks/useHealth";

interface StatusBadgeProps {
  status: HealthStatus;
  className?: string;
}

const CONFIG: Record<HealthStatus, { label: string; variant: "success" | "destructive" | "muted"; pulse: boolean }> = {
  online: { label: "Backend online", variant: "success", pulse: true },
  offline: { label: "Backend offline", variant: "destructive", pulse: false },
  loading: { label: "Checking backend…", variant: "muted", pulse: false },
};

/** Live backend connectivity pill. */
export function StatusBadge({ status, className }: StatusBadgeProps) {
  const config = CONFIG[status];

  return (
    <Badge variant={config.variant} className={className}>
      {status === "loading" && <Loader2 className="h-3 w-3 animate-spin" aria-hidden />}
      {status === "online" && (
        <motion.span
          className="relative flex h-2 w-2"
          initial={false}
          animate={config.pulse ? { opacity: [1, 0.4, 1] } : {}}
          transition={{ repeat: Infinity, duration: 2, ease: "easeInOut" }}
          aria-hidden
        >
          <span className="absolute inline-flex h-full w-full rounded-full bg-emerald-500 opacity-75" />
          <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-500" />
        </motion.span>
      )}
      {status === "offline" && <WifiOff className="h-3 w-3" aria-hidden />}
      {config.label}
    </Badge>
  );
}
