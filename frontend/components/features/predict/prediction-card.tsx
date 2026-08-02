"use client";

import { motion } from "framer-motion";
import {
  Cpu,
  Fingerprint,
  Timer,
  CalendarClock,
  CheckCircle2,
  HelpCircle,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { ConfidenceMeter } from "@/components/features/predict/confidence-meter";
import { Top3Chart } from "@/components/features/predict/top3-chart";
import { fadeUp, staggerContainer } from "@/lib/motion";
import { formatDate, formatDuration } from "@/lib/utils";
import type { PredictV1Response } from "@/types/v1";

interface PredictionCardProps {
  result: PredictV1Response;
}

function MetaItem({
  icon: Icon,
  label,
  value,
  tip,
}: {
  icon: typeof Timer;
  label: string;
  value: string;
  tip?: string;
}) {
  const content = (
    <div className="flex items-center gap-2 text-xs text-muted-foreground">
      <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden />
      <span className="sr-only">{label}:</span>
      <span className="tabular-nums">{value}</span>
    </div>
  );
  if (!tip) return content;
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button type="button" className="cursor-help">{content}</button>
      </TooltipTrigger>
      <TooltipContent>{tip}</TooltipContent>
    </Tooltip>
  );
}

/** Full single-prediction result: verdict, confidence, top-3, metadata. */
export function PredictionCard({ result }: PredictionCardProps) {
  return (
    <motion.div variants={staggerContainer} initial="hidden" animate="visible" className="w-full">
      <motion.div variants={fadeUp}>
        <Card className="overflow-hidden">
          <div className="flex flex-col gap-6 p-6 sm:flex-row sm:items-center sm:gap-8 sm:p-8">
            <div className="flex justify-center">
              <ConfidenceMeter value={result.confidence} />
            </div>
            <div className="min-w-0 flex-1">
              <div className="mb-2 flex flex-wrap items-center gap-2">
                <Badge variant={result.recognized ? "success" : "warning"}>
                  {result.recognized ? (
                    <CheckCircle2 className="h-3 w-3" aria-hidden />
                  ) : (
                    <HelpCircle className="h-3 w-3" aria-hidden />
                  )}
                  {result.recognized ? "Recognized" : "Low confidence"}
                </Badge>
                <Badge variant="outline">{result.backend}</Badge>
                <Badge variant="outline">{result.device}</Badge>
              </div>
              <h2 className="font-heading text-2xl font-semibold tracking-tight sm:text-3xl">
                {result.prediction}
              </h2>
              <p className="mt-1.5 text-sm leading-relaxed text-muted-foreground">{result.message}</p>
              <div className="mt-4 flex flex-wrap gap-x-5 gap-y-2">
                <MetaItem
                  icon={Timer}
                  label="Latency"
                  value={formatDuration(result.latency_ms)}
                  tip="End-to-end processing time"
                />
                <MetaItem
                  icon={Cpu}
                  label="Model"
                  value={`${result.model} · v${result.model_version}`}
                  tip="Architecture and version used"
                />
                <MetaItem
                  icon={CalendarClock}
                  label="Timestamp"
                  value={formatDate(result.timestamp)}
                />
                <MetaItem
                  icon={Fingerprint}
                  label="Request ID"
                  value={result.request_id.slice(0, 8)}
                  tip={result.request_id}
                />
              </div>
            </div>
          </div>
          <div className="border-t bg-muted/30 p-6 sm:p-8">
            <Top3Chart top3={result.top3} />
          </div>
        </Card>
      </motion.div>
    </motion.div>
  );
}
