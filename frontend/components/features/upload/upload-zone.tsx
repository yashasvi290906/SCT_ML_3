"use client";

import * as React from "react";
import { useCallback, useMemo, useState } from "react";
import { useDropzone } from "react-dropzone";
import { motion, AnimatePresence } from "framer-motion";
import { FileImage, ImagePlus, X, AlertCircle, ClipboardPaste } from "lucide-react";
import { toast } from "sonner";
import { cn } from "@/lib/utils";
import { imageFileFromClipboard, validateImageFile } from "@/lib/image";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";

export interface ValidatedImage {
  id: string;
  file: File;
  dataUrl: string;
  width: number;
  height: number;
  sizeMb: number;
}

export const DEFAULT_MAX_FILES = 5;
export const DEFAULT_MAX_SIZE_MB = 10;

interface UploadZoneProps {
  files: ValidatedImage[];
  onFilesChange: (files: ValidatedImage[]) => void;
  maxFiles?: number;
  maxSizeMb?: number;
  /** Hide the analyse-action area; just collect files. */
  disabled?: boolean;
  /** aria-label for the dropzone region. */
  label?: string;
  onRejected?: (reason: string) => void;
}

function newId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) return crypto.randomUUID();
  return `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

/**
 * Drag-and-drop / browse / paste upload surface with client-side
 * validation (type, size, decodability, dimensions) and previews.
 */
export function UploadZone({
  files,
  onFilesChange,
  maxFiles = DEFAULT_MAX_FILES,
  maxSizeMb = DEFAULT_MAX_SIZE_MB,
  disabled = false,
  label = "Upload pet photos",
  onRejected,
}: UploadZoneProps) {
  const [isDragOver, setIsDragOver] = useState(false);

  const handleFiles = useCallback(
    async (incoming: File[]) => {
      const room = maxFiles - files.length;
      if (incoming.length > room) {
        toast.error(`You can upload up to ${maxFiles} images at once.`);
        onRejected?.(`Too many files (max ${maxFiles}).`);
      }
      const accepted: ValidatedImage[] = [];
      for (const file of incoming.slice(0, Math.max(0, room))) {
        const result = await validateImageFile(file, maxSizeMb);
        if (!result.ok || !result.dataUrl) {
          toast.error(result.error ?? "Unsupported image.");
          onRejected?.(result.error ?? "Unsupported image.");
          continue;
        }
        accepted.push({
          id: newId(),
          file,
          dataUrl: result.dataUrl,
          width: result.width ?? 0,
          height: result.height ?? 0,
          sizeMb: result.sizeMb ?? 0,
        });
      }
      if (accepted.length > 0) onFilesChange([...files, ...accepted]);
    },
    [files, maxFiles, maxSizeMb, onFilesChange, onRejected],
  );

  const { getRootProps, getInputProps, open } = useDropzone({
    onDrop: (dropped) => void handleFiles(dropped),
    accept: { "image/jpeg": [".jpg", ".jpeg"], "image/png": [".png"], "image/webp": [".webp"] },
    multiple: maxFiles > 1,
    disabled,
    noClick: true,
    noKeyboard: true,
  });

  /* Paste support: capture images from the clipboard anywhere on the page. */
  React.useEffect(() => {
    const onPaste = (event: ClipboardEvent) => {
      if (disabled) return;
      const file = imageFileFromClipboard(event);
      if (file) {
        event.preventDefault();
        void handleFiles([file]);
        toast.success("Image pasted from clipboard.");
      }
    };
    document.addEventListener("paste", onPaste);
    return () => document.removeEventListener("paste", onPaste);
  }, [disabled, handleFiles]);

  const removeFile = useCallback(
    (id: string) => onFilesChange(files.filter((f) => f.id !== id)),
    [files, onFilesChange],
  );

  const replaceFile = useCallback(
    (index: number) => {
      const input = document.createElement("input");
      input.type = "file";
      input.accept = "image/jpeg,image/png,image/webp";
      input.onchange = () => {
        const next = input.files?.[0];
        if (next) {
          void handleFiles([next]).then(() => {
            if (files.length > index) removeFile(files[index].id);
          });
        }
      };
      input.click();
    },
    [files, handleFiles, removeFile],
  );

  const previews = useMemo(
    () =>
      files.map((file, index) => (
        <motion.div
          key={file.id}
          layout
          initial={{ opacity: 0, scale: 0.92 }}
          animate={{ opacity: 1, scale: 1 }}
          exit={{ opacity: 0, scale: 0.92 }}
          transition={{ duration: 0.25 }}
          className="group relative"
        >
          <Card className="overflow-hidden">
            <div className="relative aspect-square bg-muted">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={file.dataUrl}
                alt={`Preview ${file.file.name}`}
                className="h-full w-full object-cover"
              />
              <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/60 to-transparent p-2 pt-6 text-[11px] font-medium text-white opacity-0 transition-opacity group-hover:opacity-100">
                {file.width}×{file.height} · {file.sizeMb.toFixed(1)} MB
              </div>
            </div>
          </Card>
          <div className="absolute right-1.5 top-1.5 flex gap-1">
            {maxFiles === 1 && (
              <Button
                type="button"
                size="icon"
                variant="secondary"
                className="h-7 w-7 rounded-full opacity-90 shadow-sm"
                onClick={() => replaceFile(index)}
                aria-label={`Replace ${file.file.name}`}
              >
                <ImagePlus className="h-3.5 w-3.5" />
              </Button>
            )}
            <Button
              type="button"
              size="icon"
              variant="secondary"
              className="h-7 w-7 rounded-full opacity-90 shadow-sm"
              onClick={() => removeFile(file.id)}
              aria-label={`Remove ${file.file.name}`}
            >
              <X className="h-3.5 w-3.5" />
            </Button>
          </div>
        </motion.div>
      )),
    [files, maxFiles, removeFile, replaceFile],
  );

  const dropLabel = disabled ? "Processing…" : "Drop photos here";

  return (
    <div className="w-full">
      <div
        {...getRootProps()}
        onDragEnter={(e) => {
          e.preventDefault();
          if (!disabled) setIsDragOver(true);
        }}
        onDragLeave={(e) => {
          e.preventDefault();
          setIsDragOver(false);
        }}
        onDrop={() => setIsDragOver(false)}
        aria-label={label}
        className={cn(
          "relative flex flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-12 text-center transition-colors duration-200",
          isDragOver
            ? "border-primary bg-primary/5"
            : "border-input bg-card/60 hover:border-primary/50 hover:bg-card",
          disabled && "pointer-events-none opacity-60",
        )}
      >
        <input {...getInputProps()} aria-label="Image file input" />
        <motion.div
          animate={isDragOver ? { scale: 1.08 } : { scale: 1 }}
          transition={{ type: "spring", stiffness: 300, damping: 20 }}
          className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-primary/10 text-primary"
        >
          <FileImage className="h-7 w-7" />
        </motion.div>
        <p className="text-lg font-semibold text-balance">{dropLabel}</p>
        <p className="mt-1 max-w-sm text-sm text-muted-foreground">
          or{" "}
          <Button
            type="button"
            variant="link"
            className="h-auto p-0 text-sm font-medium"
            onClick={open}
            disabled={disabled}
          >
            browse your files
          </Button>
        </p>
        <p className="mt-3 flex items-center gap-1.5 text-xs text-muted-foreground">
          <ClipboardPaste className="h-3.5 w-3.5" />
          Paste from clipboard · JPEG, PNG or WebP · max {maxSizeMb} MB · min 50px
        </p>
        {files.length > 0 && (
          <div className="mt-4 flex flex-wrap items-center justify-center gap-2 text-xs">
            <span className="inline-flex items-center gap-1 rounded-full bg-accent/15 px-2.5 py-1 font-medium text-accent-foreground">
              {files.length} {files.length === 1 ? "image" : "images"} ready
            </span>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="h-7 text-xs"
              onClick={() => onFilesChange([])}
              disabled={disabled}
            >
              <X className="mr-1 h-3 w-3" /> Clear
            </Button>
          </div>
        )}
      </div>

      <AnimatePresence>{files.length > 0 && previews}</AnimatePresence>
      {files.some((f) => f.sizeMb > 0 && !f.dataUrl) && (
        <p className="mt-2 flex items-center gap-1.5 text-xs text-destructive" role="alert">
          <AlertCircle className="h-3.5 w-3.5" /> Some images could not be validated.
        </p>
      )}
    </div>
  );
}
