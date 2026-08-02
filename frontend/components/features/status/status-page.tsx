"use client";

import * as React from "react";
import { useQuery } from "@tanstack/react-query";
import { Activity, Cpu, Database, RefreshCw, Server, ShieldCheck } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Button } from "@/components/ui/button";
import { ErrorState } from "@/components/common/error-state";
import { getHealth } from "@/services/endpoints/health.service";
import {
  getConfigV1,
  getLiveV1,
  getModelInfoV1,
  getReadyV1,
  getVersionV1,
} from "@/services/endpoints/metadata-v1.service";
import { formatPercent, formatDuration } from "@/lib/utils";

const REFRESH_MS = 30_000;

function CheckRow({ label, value, ok }: { label: string; value: string; ok: boolean }) {
  return (
    <div className="flex items-center justify-between gap-3 rounded-lg border bg-muted/30 px-3.5 py-2.5">
      <span className="text-sm font-medium">{label}</span>
      <Badge variant={ok ? "success" : "warning"}>{value}</Badge>
    </div>
  );
}

export function StatusPage() {
  const latencyQuery = useQuery({
    queryKey: ["latency"],
    queryFn: async () => {
      const start = performance.now();
      await getHealth();
      return performance.now() - start;
    },
    refetchInterval: REFRESH_MS,
    retry: false,
  });
  const latency = latencyQuery.isError ? null : (latencyQuery.data ?? null);

  const ready = useQuery({ queryKey: ["ready"], queryFn: getReadyV1, refetchInterval: REFRESH_MS, retry: false });
  const live = useQuery({ queryKey: ["live"], queryFn: getLiveV1, refetchInterval: REFRESH_MS, retry: false });
  const modelInfo = useQuery({ queryKey: ["model-info"], queryFn: getModelInfoV1, refetchInterval: REFRESH_MS, retry: false });
  const version = useQuery({ queryKey: ["version"], queryFn: getVersionV1, refetchInterval: REFRESH_MS, retry: false });
  const config = useQuery({ queryKey: ["config"], queryFn: getConfigV1, refetchInterval: REFRESH_MS, retry: false });

  const offline = ready.isError && live.isError && modelInfo.isError;

  return (
    <div className="flex w-full flex-col gap-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <Badge variant={offline ? "destructive" : ready.data?.status === "ready" ? "success" : "warning"}>
            {offline ? "Offline" : ready.data?.status === "ready" ? "Ready" : "Degraded"}
          </Badge>
          {latency !== null && (
            <span className="text-sm text-muted-foreground">
              Response <strong className="tabular-nums text-foreground">{Math.round(latency)} ms</strong>
            </span>
          )}
        </div>
        <Button
          size="sm"
          variant="outline"
          onClick={() => {
            void latencyQuery.refetch();
            void ready.refetch();
            void live.refetch();
            void modelInfo.refetch();
            void config.refetch();
            void version.refetch();
          }}
        >
          <RefreshCw className="mr-1 h-3.5 w-3.5" aria-hidden /> Refresh
        </Button>
      </div>

      {offline ? (
        <ErrorState
          error={new Error("The API is not reachable.")}
          onRetry={() => {
            void latencyQuery.refetch();
            void ready.refetch();
            void live.refetch();
            void modelInfo.refetch();
            void config.refetch();
            void version.refetch();
          }}
          title="Backend unreachable"
          hint="Make sure the FastAPI backend is running and NEXT_PUBLIC_API_URL points to it."
        />
      ) : (
        <div className="grid gap-4 lg:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-base">
                <Activity className="h-4 w-4 text-primary" aria-hidden /> Liveness
              </CardTitle>
              <CardDescription>Process-level checks</CardDescription>
            </CardHeader>
            <CardContent className="space-y-2">
              <CheckRow label="Live probe" value={live.data?.status ?? "checking…"} ok={live.data?.status === "alive"} />
              <CheckRow label="Model loaded" value={ready.data?.model_loaded ? "Yes" : "No"} ok={Boolean(ready.data?.model_loaded)} />
              <CheckRow label="Database" value={ready.data?.database_connected ? "Connected" : "Not connected"} ok={Boolean(ready.data?.database_connected)} />
              {ready.data?.checks.map((check) => (
                <CheckRow
                  key={check.check}
                  label={`Check: ${check.check}`}
                  value={check.status}
                  ok={check.status === "pass"}
                />
              ))}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-base">
                <Cpu className="h-4 w-4 text-primary" aria-hidden /> Model
              </CardTitle>
              <CardDescription>Inference engine status</CardDescription>
            </CardHeader>
            <CardContent>
              {modelInfo.isLoading ? (
                <div className="space-y-2">
                  <Skeleton className="h-4 w-1/2" />
                  <Skeleton className="h-4 w-2/3" />
                  <Skeleton className="h-4 w-1/3" />
                </div>
              ) : modelInfo.data ? (
                <div className="grid grid-cols-2 gap-x-6 gap-y-3 text-sm">
                  <div>
                    <p className="text-xs text-muted-foreground">Version</p>
                    <p className="font-medium">{modelInfo.data.version}</p>
                  </div>
                  <div>
                    <p className="text-xs text-muted-foreground">Backend</p>
                    <p className="font-medium capitalize">{modelInfo.data.backend ?? "—"}</p>
                  </div>
                  <div>
                    <p className="text-xs text-muted-foreground">Device</p>
                    <p className="font-medium">{modelInfo.data.device ?? "—"}</p>
                  </div>
                  <div>
                    <p className="text-xs text-muted-foreground">Breeds</p>
                    <p className="font-medium">{modelInfo.data.num_breeds}</p>
                  </div>
                  <div>
                    <p className="text-xs text-muted-foreground">Test accuracy</p>
                    <p className="font-medium">
                      {modelInfo.data.training_accuracy != null ? formatPercent(modelInfo.data.training_accuracy * 100, 1) : "—"}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-muted-foreground">Features</p>
                    <p className="font-medium">{modelInfo.data.feature_extraction}</p>
                  </div>
                </div>
              ) : (
                <p className="text-sm text-muted-foreground">Model information unavailable.</p>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-base">
                <Server className="h-4 w-4 text-primary" aria-hidden /> Application
              </CardTitle>
              <CardDescription>Build & environment</CardDescription>
            </CardHeader>
            <CardContent className="grid grid-cols-2 gap-x-6 gap-y-3 text-sm">
              <div>
                <p className="text-xs text-muted-foreground">Name</p>
                <p className="font-medium">{version.data?.name ?? "—"}</p>
              </div>
              <div>
                <p className="text-xs text-muted-foreground">API version</p>
                <p className="font-medium">{version.data?.version ?? "—"}</p>
              </div>
              <div>
                <p className="text-xs text-muted-foreground">Environment</p>
                <p className="font-medium capitalize">{version.data?.environment ?? "—"}</p>
              </div>
              <div>
                <p className="text-xs text-muted-foreground">Base URL</p>
                <p className="truncate font-medium" title={process.env.NEXT_PUBLIC_API_URL}>
                  {process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000"}
                </p>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-base">
                <ShieldCheck className="h-4 w-4 text-primary" aria-hidden /> Limits & policy
              </CardTitle>
              <CardDescription>Configured server-side caps</CardDescription>
            </CardHeader>
            <CardContent className="grid grid-cols-2 gap-x-6 gap-y-3 text-sm">
              <div>
                <p className="text-xs text-muted-foreground">Max upload</p>
                <p className="font-medium">{config.data?.max_upload_size_mb ?? "—"} MB</p>
              </div>
              <div>
                <p className="text-xs text-muted-foreground">Batch files</p>
                <p className="font-medium">{config.data?.max_batch_files ?? "—"}</p>
              </div>
              <div>
                <p className="text-xs text-muted-foreground">Confidence threshold</p>
                <p className="font-medium">
                  {config.data ? formatPercent(config.data.confidence_threshold * 100, 0) : "—"}
                </p>
              </div>
              <div>
                <p className="text-xs text-muted-foreground">Rate limit</p>
                <p className="font-medium">
                  {config.data
                    ? `${config.data.rate_limit_per_minute}/min${config.data.rate_limit_enabled ? "" : " (disabled)"}`
                    : "—"}
                </p>
              </div>
            </CardContent>
          </Card>

          <Card className="lg:col-span-2">
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-base">
                <Database className="h-4 w-4 text-primary" aria-hidden /> Latency history
              </CardTitle>
              <CardDescription>Measured once per 30 seconds (this browser)</CardDescription>
            </CardHeader>
            <CardContent>
              {latency === null ? (
                <p className="text-sm text-muted-foreground">No measurement yet.</p>
              ) : (
                <p className="text-sm">
                  Last probe: <strong className="tabular-nums">{formatDuration(latency)}</strong>
                  {latency > 1500 ? " — the API is slow right now." : " — the API is responding quickly."}
                </p>
              )}
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  );
}
