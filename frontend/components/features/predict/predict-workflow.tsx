"use client";

import * as React from "react";
import { useCallback, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { AnimatePresence, motion } from "framer-motion";
import { ArrowRight, Download, RotateCcw, Square, Sparkles } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent } from "@/components/ui/card";
import { UploadZone, type ValidatedImage } from "@/components/features/upload/upload-zone";
import { PredictionLoading } from "@/components/features/predict/prediction-loading";
import { ErrorState } from "@/components/common/error-state";
import { usePredict } from "@/hooks/usePredict";
import { useSettings } from "@/hooks/useSettings";
import { useRecordPrediction } from "@/hooks/useHistory";
import { downscaleImage } from "@/lib/image";
import { fadeUp, staggerContainer } from "@/lib/motion";
import { formatPercent } from "@/lib/utils";
import { setCurrentResult } from "@/lib/current-result";
import { predictV1Batch } from "@/services/endpoints/prediction-v1.service";
import { errorCode } from "@/services/api/client";
import type { BatchV1Response } from "@/types/v1";

function BatchResults({ batch, onReset }: { batch: BatchV1Response; onReset: () => void }) {
  const downloadCsv = () => {
    const rows = [
      ["filename", "prediction", "confidence", "recognized", "latency_ms"],
      ...batch.items.map((item) => [
        item.filename,
        item.prediction,
        item.confidence.toFixed(2),
        String(item.recognized),
        item.latency_ms.toFixed(1),
      ]),
    ];
    const csv = rows.map((row) => row.map((cell) => `"${cell.replaceAll('"', '""')}"`).join(",")).join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "batch-predictions.csv";
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <motion.div variants={fadeUp} className="w-full space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3 className="font-heading text-lg font-semibold">
          Batch results
          <span className="ml-2 text-sm font-normal text-muted-foreground">
            {batch.total} images · {batch.recognized} recognized · {batch.errors} errors
          </span>
        </h3>
        <div className="flex gap-2">
          <Button size="sm" variant="outline" onClick={downloadCsv}>
            <Download className="mr-1 h-3.5 w-3.5" aria-hidden /> CSV
          </Button>
          <Button size="sm" onClick={onReset}>
            <RotateCcw className="mr-1 h-3.5 w-3.5" aria-hidden /> New batch
          </Button>
        </div>
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        {batch.items.map((item, index) => (
          <Card key={`${item.filename}-${index}`} className="overflow-hidden">
            <CardContent className="flex items-center justify-between gap-3 p-4">
              <div className="min-w-0">
                <p className="truncate text-sm font-medium">{item.filename}</p>
                <p className="mt-0.5 text-xs text-muted-foreground">
                  {item.error ? "Failed to process" : item.prediction}
                </p>
              </div>
              {item.error ? (
                <Badge variant="destructive">Error</Badge>
              ) : (
                <Badge variant={item.recognized ? "success" : "warning"}>
                  {formatPercent(item.confidence)}
                </Badge>
              )}
            </CardContent>
          </Card>
        ))}
      </div>
    </motion.div>
  );
}

/**
 * End-to-end prediction workflow for /identify:
 * upload → preview → predict → (single) navigate to results | (multi) inline batch.
 */
export function PredictWorkflow() {
  const router = useRouter();
  const { settings } = useSettings();
  const recordPrediction = useRecordPrediction();
  const predict = usePredict();
  const [files, setFiles] = useState<ValidatedImage[]>([]);
  const [batch, setBatch] = useState<BatchV1Response | null>(null);
  const [batchLoading, setBatchLoading] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  const isSingle = files.length === 1;
  const isPredicting = predict.isPending || batchLoading;

  const runSingle = useCallback(
    async (image: ValidatedImage) => {
      abortRef.current = new AbortController();
      try {
        const { response } = await predict.mutateAsync({
          source: "upload",
          payload: image.file,
          topK: settings.defaultTopK,
          signal: abortRef.current.signal,
        });
        setCurrentResult({ result: response, imageDataUrl: image.dataUrl, source: "upload" });
        if (settings.historyEnabled) {
          const thumbnail = await downscaleImage(image.file);
          const entry = recordPrediction(response, "upload", thumbnail);
          router.push(`/results?id=${entry.id}`);
        } else {
          router.push("/results");
        }
      } catch {
        /* error surfaced by the loading/error UI */
      }
    },
    [predict, router, settings.defaultTopK, settings.historyEnabled, recordPrediction],
  );

  const runBatch = useCallback(async () => {
    abortRef.current = new AbortController();
    setBatchLoading(true);
    try {
      const result = await predictV1Batch(
        files.map((f) => f.file),
        "json",
        settings.defaultTopK,
        abortRef.current.signal,
      );
      if (result instanceof Blob) return;
      setBatch(result);
      toast.success(`Analysed ${result.total} images in ${result.batch_latency_ms.toFixed(0)} ms.`);
    } catch (err) {
      toast.error(errorCode(err) === "network" ? "Backend unreachable." : "Batch prediction failed.");
    } finally {
      setBatchLoading(false);
    }
  }, [files, settings.defaultTopK]);

  const runPrediction = useCallback(() => {
    if (files.length === 0 || isPredicting) return;
    if (isSingle) {
      void runSingle(files[0]);
    } else {
      void runBatch();
    }
  }, [files, isPredicting, isSingle, runSingle, runBatch]);

  const cancel = useCallback(() => {
    abortRef.current?.abort();
    predict.reset();
    setBatchLoading(false);
  }, [predict]);

  const reset = useCallback(() => {
    cancel();
    setFiles([]);
    setBatch(null);
  }, [cancel]);

  return (
    <motion.div
      variants={staggerContainer}
      initial="hidden"
      animate="visible"
      className="flex w-full flex-col items-center gap-6"
    >
      <motion.div variants={fadeUp} className="w-full">
        <UploadZone
          files={files}
          onFilesChange={setFiles}
          maxFiles={5}
          maxSizeMb={10}
          disabled={isPredicting}
          onRejected={(reason) => toast.error(reason)}
        />
      </motion.div>

      <AnimatePresence mode="wait">
        {isPredicting ? (
          <motion.div
            key="loading"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="flex w-full flex-col items-center gap-4"
          >
            <PredictionLoading progress={batchLoading ? 0.65 : 0.9} />
            <Button variant="ghost" size="sm" onClick={cancel}>
              <Square className="mr-1 h-3.5 w-3.5" aria-hidden /> Cancel
            </Button>
          </motion.div>
        ) : batch ? (
          <motion.div key="batch" className="w-full">
            <BatchResults batch={batch} onReset={reset} />
          </motion.div>
        ) : predict.error ? (
          <motion.div key="error" className="w-full">
            <ErrorState error={predict.error} onRetry={runPrediction} />
          </motion.div>
        ) : files.length > 0 ? (
          <motion.div key="ready" variants={fadeUp} className="flex w-full flex-col items-center gap-2">
            {files.length > 1 && (
              <p className="text-sm text-muted-foreground">
                {files.length} images selected — this will run as a <strong>batch prediction</strong>.
              </p>
            )}
            <Button size="lg" onClick={runPrediction} className="min-w-56">
              <Sparkles className="mr-1" aria-hidden />
              {isSingle ? "Identify this breed" : "Analyse all images"}
              <ArrowRight className="ml-1" aria-hidden />
            </Button>
          </motion.div>
        ) : null}
      </AnimatePresence>
    </motion.div>
  );
}
