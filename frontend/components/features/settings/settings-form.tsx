"use client";

import * as React from "react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { useTheme } from "@/components/providers/theme-provider";
import { Monitor, Moon, Sun, Trash2, RotateCcw, Download } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { COLORMAPS, EXPLAIN_METHODS } from "@/constants/explain";
import { useSettings, DEFAULT_SETTINGS } from "@/hooks/useSettings";
import { useHistory } from "@/hooks/useHistory";
import { cn } from "@/lib/utils";
import type { ExplainColormap, ExplainMethod } from "@/types/v1";

const schema = z.object({
  defaultTopK: z.coerce
    .number({ message: "Enter a number between 1 and 10." })
    .int("Must be a whole number.")
    .min(1, "At least 1 prediction.")
    .max(10, "At most 10 predictions."),
});

type FormValues = z.infer<typeof schema>;

const THEMES = [
  { value: "light", label: "Light", icon: Sun },
  { value: "dark", label: "Dark", icon: Moon },
  { value: "system", label: "System", icon: Monitor },
] as const;

export function SettingsForm() {
  const { settings, update, reset } = useSettings();
  const { theme, setTheme } = useTheme();
  const { entries, clearAll } = useHistory();
  const [confirming, setConfirming] = React.useState(false);

  const {
    register,
    handleSubmit,
    reset: resetForm,
    formState: { errors, isDirty },
  } = useForm<FormValues>({
    resolver: zodResolver(schema),
    defaultValues: { defaultTopK: settings.defaultTopK },
  });

  const onSubmit = (values: FormValues) => {
    update({ defaultTopK: values.defaultTopK });
    resetForm({ defaultTopK: values.defaultTopK });
    toast.success("Settings saved.");
  };

  const exportHistory = () => {
    const blob = new Blob([JSON.stringify(entries, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "petinsight-history.json";
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex w-full max-w-2xl flex-col gap-6">
      <Card>
        <CardHeader>
          <CardTitle className="text-base">Appearance</CardTitle>
          <CardDescription>Colour theme — stored locally and applied instantly.</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="flex gap-2" role="radiogroup" aria-label="Colour theme">
            {THEMES.map((option) => (
              <button
                key={option.value}
                type="button"
                role="radio"
                aria-checked={theme === option.value}
                onClick={() => setTheme(option.value)}
                className={cn(
                  "flex flex-1 flex-col items-center gap-2 rounded-xl border p-4 text-sm font-medium transition-colors",
                  theme === option.value
                    ? "border-primary bg-primary/5 ring-1 ring-primary"
                    : "hover:border-primary/40",
                )}
              >
                <option.icon className="h-5 w-5" aria-hidden />
                {option.label}
              </button>
            ))}
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="text-base">Prediction defaults</CardTitle>
          <CardDescription>Applied to every new prediction on this device.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-5">
          <form id="settings-form" onSubmit={handleSubmit(onSubmit)} className="space-y-5">
            <div>
              <Label htmlFor="defaultTopK">Number of ranked predictions (top-k)</Label>
              <Input
                id="defaultTopK"
                type="number"
                min={1}
                max={10}
                className="mt-1.5 max-w-40"
                aria-invalid={Boolean(errors.defaultTopK)}
                aria-describedby={errors.defaultTopK ? "topk-error" : undefined}
                {...register("defaultTopK")}
              />
              {errors.defaultTopK && (
                <p id="topk-error" className="mt-1.5 text-xs text-destructive" role="alert">
                  {errors.defaultTopK.message}
                </p>
              )}
            </div>
            <Button type="submit" disabled={!isDirty}>
              Save prediction defaults
            </Button>
          </form>

          <div className="border-t pt-5">
            <Label className="mb-2 block">Explanation method</Label>
            <div className="flex flex-wrap gap-2" role="radiogroup" aria-label="Explanation method">
              {EXPLAIN_METHODS.map((m) => (
                <button
                  key={m.value}
                  type="button"
                  role="radio"
                  aria-checked={settings.explainMethod === m.value}
                  onClick={() => update({ explainMethod: m.value as ExplainMethod })}
                  title={m.blurb}
                  className={cn(
                    "rounded-full border px-3 py-1.5 text-xs font-medium transition-colors",
                    settings.explainMethod === m.value
                      ? "border-primary bg-primary text-primary-foreground"
                      : "hover:border-primary/50",
                  )}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          <div className="border-t pt-5">
            <Label className="mb-2 block">Heatmap colormap</Label>
            <div className="flex flex-wrap gap-2" role="radiogroup" aria-label="Heatmap colormap">
              {COLORMAPS.map((c) => (
                <button
                  key={c.value}
                  type="button"
                  role="radio"
                  aria-checked={settings.explainColormap === c.value}
                  onClick={() => update({ explainColormap: c.value as ExplainColormap })}
                  className={cn(
                    "flex items-center gap-1.5 rounded-full border px-2.5 py-1.5 text-xs font-medium transition-colors",
                    settings.explainColormap === c.value
                      ? "border-primary ring-1 ring-primary"
                      : "hover:border-primary/50",
                  )}
                >
                  <span className="h-2.5 w-4 rounded-full" style={{ background: c.swatch }} aria-hidden />
                  {c.label}
                </button>
              ))}
            </div>
          </div>

          <div className="border-t pt-5">
            <div className="mb-2 flex items-center justify-between">
              <Label htmlFor="explainOpacity">Default overlay opacity</Label>
              <span className="text-xs tabular-nums text-muted-foreground">
                {Math.round(settings.explainOpacity * 100)}%
              </span>
            </div>
            <Slider
              id="explainOpacity"
              value={[settings.explainOpacity]}
              min={0.2}
              max={1}
              step={0.05}
              onValueChange={([value]) => update({ explainOpacity: value ?? 0.6 })}
            />
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="text-base">History</CardTitle>
          <CardDescription>
            {entries.length} predictions stored on this device
            {settings.historyEnabled ? " · recording enabled" : " · recording disabled"}.
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-wrap gap-2">
          <Button variant="outline" size="sm" onClick={exportHistory}>
            <Download className="mr-1 h-3.5 w-3.5" aria-hidden /> Export history
          </Button>
          {confirming ? (
            <>
              <Button
                variant="destructive"
                size="sm"
                onClick={() => {
                  clearAll();
                  setConfirming(false);
                  toast.success("History cleared.");
                }}
              >
                <Trash2 className="mr-1 h-3.5 w-3.5" aria-hidden /> Confirm — delete all
              </Button>
              <Button variant="ghost" size="sm" onClick={() => setConfirming(false)}>
                Cancel
              </Button>
            </>
          ) : (
            <Button
              variant="outline"
              size="sm"
              onClick={() => setConfirming(true)}
              disabled={entries.length === 0}
            >
              <Trash2 className="mr-1 h-3.5 w-3.5" aria-hidden /> Clear history
            </Button>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="text-base">Reset</CardTitle>
          <CardDescription>Restore every default value for this device.</CardDescription>
        </CardHeader>
        <CardContent>
          <Button
            variant="outline"
            size="sm"
            onClick={() => {
              reset();
              resetForm({ defaultTopK: DEFAULT_SETTINGS.defaultTopK });
              toast.success("Settings reset to defaults.");
            }}
          >
            <RotateCcw className="mr-1 h-3.5 w-3.5" aria-hidden /> Reset all settings
          </Button>
        </CardContent>
      </Card>
    </div>
  );
}
