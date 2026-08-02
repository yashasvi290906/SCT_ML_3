"use client";

import { useEffect, useState } from "react";
import { getHealth } from "@/services/endpoints/health.service";

export type HealthStatus = "loading" | "online" | "offline";

const RETRY_INTERVAL = 30_000;

export function useHealth() {
  const [status, setStatus] = useState<HealthStatus>("loading");

  useEffect(() => {
    let cancelled = false;

    async function check() {
      try {
        await getHealth();
        if (!cancelled) setStatus("online");
      } catch {
        if (!cancelled) setStatus("offline");
      }
    }

    check();

    const interval = setInterval(check, RETRY_INTERVAL);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, []);

  return status;
}
