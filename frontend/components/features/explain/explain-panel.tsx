"use client";

/* eslint-disable @next/next/no-img-element -- data-URL images rendered client-side only */

import * as React from "react";
import { useCallback, useMemo, useState } from "react";
import { Download, Image as ImageIcon, Layers, SplitSquareHorizontal, Wand2, ZoomIn } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Slider } from "@/components/ui/slider";
import { Badge } from "@/components/ui/badge";
import { Label } from "@/components/ui/label";
import { ErrorState } from "@/components/common/error-state";
import { PredictionLoading } from "@/components/features/predict/prediction-loading";
import { COLORMAPS, EXPLAIN_METHODS } from "@/constants/explain";
import { useSettings } from "@/hooks/useSettings";
import { cn, downloadDataUrl, dataUrlToBlob, formatDuration } from "@/lib/utils";
import { ensureDataUrl } from "@/lib/image";
import { explainV1 } from "@/services/endpoints/prediction-v1.service";
import type { ExplainV1Response } from "@/types/v1";

type ViewMode = "original" | "heatmap" | "overlay" | "compare";
const ZOOM_LEVELS = [1, 1.5, 2, 3] as const;

interface ExplainPanelProps {
  /** Original image as a File (or data URL string). */
  source: File | string;
  filename?: string;
  breedName?: string;
}

/**
 * Grad-CAM explainability: live heatmap/overlay, opacity + colormap +
 * method controls, before/after comparison, zoom and downloads.
 */
export function ExplainPanel({ source, filename = "explanation" }: ExplainPanelProps) {
  const { settings, update } = useSettings();
  const [result, setResult] = useState<ExplainV1Response | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [view, setView] = useState<ViewMode>("overlay");
  const [opacity, setOpacity] = useState(settings.explainOpacity);
  const [zoom, setZoom] = useState<(typeof ZOOM_LEVELS)[number]>(1);
  const [split, setSplit] = useState(50);

  const method = settings.explainMethod;
  const colormap = settings.explainColormap;

  const generate = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const file = typeof source === "string" ? new File([dataUrlToBlob(source)], filename, { type: "image/png" }) : source;
      const res = await explainV1(
        file,
        { method, colormap, opacity: settings.explainOpacity, targetClass: undefined },
        undefined,
      );
      setResult(res);
    } catch (err) {
      setError(err);
    } finally {
      setLoading(false);
    }
  }, [source, filename, method, colormap, settings.explainOpacity]);

  const images = useMemo(
    () =>
      result
        ? {
            original: ensureDataUrl(result.original),
            heatmap: ensureDataUrl(result.heatmap),
            overlay: ensureDataUrl(result.overlay),
            card: ensureDataUrl(result.card),
          }
        : null,
    [result],
  );

  const liveOverlayStyle: React.CSSProperties = { opacity };
  const stats = result?.activation_stats as { coverage?: number; center?: number[]; bbox?: number[] } | undefined;

  const download = (dataUrl: string, name: string) => downloadDataUrl(dataUrl, name);

  if (!result && !loading && !error) {
    return (
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Wand2 className="h-4 w-4 text-primary" aria-hidden /> Explainability
          </CardTitle>
          <CardDescription>
            Generate a Grad-CAM heatmap showing which parts of the photo drove the prediction.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="mb-5 grid gap-4 sm:grid-cols-2">
            <div>
              <Label htmlFor="explain-method">Method</Label>
              <div className="mt-2 flex flex-wrap gap-2" role="radiogroup" aria-label="Explanation method">
                {EXPLAIN_METHODS.map((m) => (
                  <button
                    key={m.value}
                    type="button"
                    role="radio"
                    aria-checked={method === m.value}
                    onClick={() => update({ explainMethod: m.value })}
                    title={m.blurb}
                    className={cn(
                      "rounded-full border px-3 py-1.5 text-xs font-medium transition-colors",
                      method === m.value
                        ? "border-primary bg-primary text-primary-foreground"
                        : "hover:border-primary/50",
                    )}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            </div>
            <div>
              <Label>Colormap</Label>
              <div className="mt-2 flex flex-wrap gap-2" role="radiogroup" aria-label="Heatmap colormap">
                {COLORMAPS.map((c) => (
                  <button
                    key={c.value}
                    type="button"
                    role="radio"
                    aria-checked={colormap === c.value}
                    onClick={() => update({ explainColormap: c.value })}
                    className={cn(
                      "flex items-center gap-1.5 rounded-full border px-2.5 py-1.5 text-xs font-medium transition-colors",
                      colormap === c.value ? "border-primary ring-1 ring-primary" : "hover:border-primary/50",
                    )}
                  >
                    <span className="h-2.5 w-4 rounded-full" style={{ background: c.swatch }} aria-hidden />
                    {c.label}
                  </button>
                ))}
              </div>
            </div>
          </div>
          <Button onClick={() => void generate()} disabled={loading}>
            <Wand2 className="mr-1" aria-hidden /> Generate explanation
          </Button>
        </CardContent>
      </Card>
    );
  }

  if (loading) {
    return (
      <div className="flex justify-center py-10">
        <PredictionLoading progress={loading ? 0.8 : 0} />
      </div>
    );
  }

  if (error) {
    return (
      <Card>
        <CardContent className="pt-6">
          <ErrorState error={error} onRetry={() => void generate()} />
        </CardContent>
      </Card>
    );
  }

  if (!result || !images) return null;

  return (
    <Card>
      <CardHeader>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <CardTitle className="flex items-center gap-2">
              <Wand2 className="h-4 w-4 text-primary" aria-hidden /> Explainability
            </CardTitle>
            <CardDescription className="mt-1">
              {method} · {result.target_layer} · {formatDuration(result.timings.heatmap ?? 0)} to render
            </CardDescription>
          </div>
          <div className="flex flex-wrap gap-2">
            {[
              { value: "overlay" as const, label: "Overlay", icon: Layers },
              { value: "original" as const, label: "Original", icon: ImageIcon },
              { value: "heatmap" as const, label: "Heatmap", icon: Wand2 },
              { value: "compare" as const, label: "Compare", icon: SplitSquareHorizontal },
            ].map((mode) => (
              <Button
                key={mode.value}
                type="button"
                size="sm"
                variant={view === mode.value ? "default" : "outline"}
                onClick={() => setView(mode.value)}
                aria-pressed={view === mode.value}
              >
                <mode.icon className="mr-1 h-3.5 w-3.5" aria-hidden />
                {mode.label}
              </Button>
            ))}
          </div>
        </div>
      </CardHeader>

      <CardContent className="space-y-5">
        <div
          className="relative mx-auto max-h-[560px] max-w-full overflow-auto rounded-xl border bg-muted/40"
          style={{ width: "fit-content" }}
        >
          <div style={{ transform: `scale(${zoom})`, transformOrigin: "top center", transition: "transform 200ms" }}>
            {view === "original" && (
              <img src={images.original} alt="Original photo" className="max-h-[540px] w-auto" />
            )}
            {view === "heatmap" && (
              <img src={images.heatmap} alt="Grad-CAM heatmap" className="max-h-[540px] w-auto" />
            )}
            {view === "overlay" && (
              <div className="relative inline-block">
                <img src={images.original} alt="Original photo with heatmap overlay" className="max-h-[540px] w-auto" />
                <img
                  src={images.heatmap}
                  alt=""
                  aria-hidden
                  className="absolute inset-0 h-full w-full"
                  style={liveOverlayStyle}
                />
              </div>
            )}
            {view === "compare" && (
              <div className="relative inline-block select-none">
                <img src={images.original} alt="Original photo" className="max-h-[540px] w-auto" draggable={false} />
                <div
                  className="absolute inset-0 overflow-hidden"
                  style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
                >
                  <img
                    src={images.overlay}
                    alt="Heatmap overlay comparison"
                    className="max-h-[540px] w-auto"
                    draggable={false}
                  />
                </div>
                <div
                  aria-hidden
                  className="absolute inset-y-0 w-0.5 bg-white shadow-[0_0_0_1px_rgba(0,0,0,0.2)]"
                  style={{ left: `${split}%` }}
                />
              </div>
            )}
          </div>
        </div>

        {view === "compare" && (
          <div>
            <Label htmlFor="compare-split" className="mb-2 block">
              Comparison split
            </Label>
            <Slider
              id="compare-split"
              value={[split]}
              min={0}
              max={100}
              step={1}
              onValueChange={([value]) => setSplit(value ?? 50)}
            />
          </div>
        )}

        <div className="grid gap-4 sm:grid-cols-2">
          <div>
            <div className="mb-2 flex items-center justify-between">
              <Label htmlFor="overlay-opacity">Overlay opacity</Label>
              <span className="text-xs tabular-nums text-muted-foreground">{Math.round(opacity * 100)}%</span>
            </div>
            <Slider
              id="overlay-opacity"
              value={[opacity]}
              min={0.2}
              max={1}
              step={0.05}
              onValueChange={([value]) => setOpacity(value ?? 0.6)}
              onValueCommit={([value]) => {
                update({ explainOpacity: value ?? 0.6 });
              }}
            />
          </div>
          <div>
            <div className="mb-2 flex items-center justify-between">
              <Label>Zoom</Label>
              <span className="text-xs text-muted-foreground">{zoom}×</span>
            </div>
            <div className="flex gap-1.5" role="radiogroup" aria-label="Zoom level">
              {ZOOM_LEVELS.map((level) => (
                <Button
                  key={level}
                  type="button"
                  size="sm"
                  variant={zoom === level ? "default" : "outline"}
                  onClick={() => setZoom(level)}
                  aria-pressed={zoom === level}
                >
                  <ZoomIn className="mr-1 h-3.5 w-3.5" aria-hidden />
                  {level}×
                </Button>
              ))}
            </div>
          </div>
        </div>

        {stats && (
          <div className="flex flex-wrap gap-2">
            {typeof stats.coverage === "number" && (
              <Badge variant="secondary">Coverage {Math.round(stats.coverage * 100)}%</Badge>
            )}
            {stats.center && Array.isArray(stats.center) && (
              <Badge variant="secondary">
                Focus ({stats.center[0]?.toFixed(0)},{stats.center[1]?.toFixed(0)})
              </Badge>
            )}
            {stats.bbox && Array.isArray(stats.bbox) && (
              <Badge variant="secondary">Region {stats.bbox.map((v) => Math.round(v)).join(" × ")}</Badge>
            )}
          </div>
        )}

        <div className="flex flex-wrap gap-2 border-t pt-4">
          <Button size="sm" variant="outline" onClick={() => download(images.overlay, `${filename}-overlay.png`)}>
            <Download className="mr-1 h-3.5 w-3.5" aria-hidden /> Overlay
          </Button>
          <Button size="sm" variant="outline" onClick={() => download(images.heatmap, `${filename}-heatmap.png`)}>
            <Download className="mr-1 h-3.5 w-3.5" aria-hidden /> Heatmap
          </Button>
          <Button size="sm" variant="outline" onClick={() => download(images.card, `${filename}-card.png`)}>
            <Download className="mr-1 h-3.5 w-3.5" aria-hidden /> Prediction card
          </Button>
          <Button size="sm" variant="ghost" onClick={() => void generate()}>
            Regenerate
          </Button>
        </div>
      </CardContent>
    </Card>
  );
}
