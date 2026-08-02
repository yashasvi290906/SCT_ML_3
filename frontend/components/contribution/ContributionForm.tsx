"use client";

import { useCallback, useState } from "react";
import { useDropzone } from "react-dropzone";
import { AlertTriangle, ImagePlus, Loader2, Send, X } from "lucide-react";

import { submitContribution } from "@/services/endpoints/contribution.service";
import type {
  ContributionFormData,
  DuplicateCandidate,
} from "@/types";

type Option = "existing_breed" | "new_breed";

const BREED_PRESETS = [
  "Persian Cat",
  "Siamese Cat",
  "Bengal Cat",
  "Maine Coon Cat",
  "Golden Retriever",
  "Labrador Retriever",
  "German Shepherd",
  "Beagle",
];

type Status =
  | { type: "idle" }
  | { type: "uploading"; progress: number }
  | { type: "success"; message: string }
  | { type: "error"; message: string };

export default function ContributionForm() {
  const [option, setOption] = useState<Option>("existing_breed");
  const [breedName, setBreedName] = useState("");
  const [species, setSpecies] = useState<"cat" | "dog">("cat");
  const [origin, setOrigin] = useState("");
  const [description, setDescription] = useState("");
  const [notes, setNotes] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [previews, setPreviews] = useState<string[]>([]);
  const [status, setStatus] = useState<Status>({ type: "idle" });

  // duplicate warning state
  const [duplicates, setDuplicates] = useState<DuplicateCandidate[]>([]);
  const [pendingPayload, setPendingPayload] =
    useState<ContributionFormData | null>(null);

  const onDrop = useCallback(
    (accepted: File[]) => {
      const next = [...files, ...accepted].slice(0, 5);
      setFiles(next);
      setPreviews(next.map((f) => URL.createObjectURL(f)));
    },
    [files],
  );

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { "image/jpeg": [".jpg", ".jpeg"], "image/png": [".png"] },
    maxSize: 10 * 1024 * 1024,
    maxFiles: 5,
    disabled: status.type === "uploading",
  });

  function removeFile(i: number) {
    URL.revokeObjectURL(previews[i]);
    setFiles((prev) => prev.filter((_, idx) => idx !== i));
    setPreviews((prev) => prev.filter((_, idx) => idx !== i));
  }

  function canSubmit(): boolean {
    if (!breedName.trim()) return false;
    if (files.length === 0) return false;
    if (option === "new_breed" && (!origin.trim() || !description.trim()))
      return false;
    return true;
  }

  function buildPayload(force = false): ContributionFormData {
    return {
      contributionType: option,
      breedName: breedName.trim(),
      species,
      ...(option === "new_breed"
        ? { origin: origin.trim(), description: description.trim() }
        : {}),
      notes: notes.trim() || undefined,
      force,
      images: files,
    };
  }

  async function send(payload: ContributionFormData) {
    setStatus({ type: "uploading", progress: 0 });
    try {
      const res = await submitContribution(payload, (pct) =>
        setStatus({ type: "uploading", progress: pct }),
      );

      if (res.success) {
        setStatus({ type: "success", message: res.message });
        reset();
      } else if (res.possible_duplicates && res.possible_duplicates.length > 0) {
        // show duplicate warning — keep payload for force-resubmit
        setDuplicates(res.possible_duplicates);
        setPendingPayload(payload);
        setStatus({ type: "idle" });
      } else {
        setStatus({
          type: "error",
          message: res.message || "Submission failed",
        });
      }
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : "Something went wrong";
      setStatus({ type: "error", message: msg });
    }
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!canSubmit()) return;
    await send(buildPayload(false));
  }

  async function handleForceSubmit() {
    if (!pendingPayload) return;
    setDuplicates([]);
    setPendingPayload(null);
    await send({ ...pendingPayload, force: true });
  }

  function handleCancel() {
    setDuplicates([]);
    setPendingPayload(null);
  }

  function reset() {
    setBreedName("");
    setOrigin("");
    setDescription("");
    setNotes("");
    previews.forEach(URL.revokeObjectURL);
    setFiles([]);
    setPreviews([]);
    setDuplicates([]);
    setPendingPayload(null);
  }

  // ── Duplicate warning overlay ────────────────────────────────────
  if (duplicates.length > 0) {
    return (
      <div className="space-y-6" role="alertdialog" aria-label="Possible duplicate detected">
        <div className="rounded-lg border border-amber-200 bg-amber-50 p-6 dark:border-amber-800 dark:bg-amber-950">
          <div className="mb-4 flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-full bg-amber-100 text-amber-600 dark:bg-amber-900 dark:text-amber-400">
              <AlertTriangle className="h-5 w-5" aria-hidden="true" />
            </div>
            <div>
              <h2 className="text-base font-semibold text-amber-800 dark:text-amber-300">
                Possible duplicate detected
              </h2>
              <p className="text-sm text-amber-700 dark:text-amber-400">
                We found breeds in our database that are very similar to
                &ldquo;{pendingPayload?.breedName}&rdquo;. Review the matches below —
                if you&apos;re confident this is a new breed, you can submit
                anyway for admin review.
              </p>
            </div>
          </div>

          <div className="space-y-3">
            {duplicates.map((d) => (
              <div
                key={d.breed_name}
                className="flex items-center justify-between rounded-md border border-amber-200 bg-white px-4 py-3 dark:border-amber-800 dark:bg-amber-900/40"
              >
                <div>
                  <p className="text-sm font-medium">{d.breed_name}</p>
                  <p className="text-xs text-muted-foreground capitalize">
                    {d.species}
                  </p>
                </div>
                <div className="text-right text-sm">
                  <span className="font-semibold text-amber-600 dark:text-amber-400">
                    {Math.round(d.total_score * 100)}%
                  </span>
                  <span className="ml-1 text-xs text-muted-foreground">
                    match
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="flex gap-3">
          <button
            type="button"
            onClick={handleCancel}
            className="flex-1 rounded-lg border border-input bg-background px-4 py-2.5 text-sm font-medium transition-colors hover:bg-muted"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={handleForceSubmit}
            className="flex-1 rounded-lg bg-amber-600 px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-amber-700"
          >
            Submit anyway for review
          </button>
        </div>
      </div>
    );
  }

  // ── Normal form ──────────────────────────────────────────────────
  return (
    <form onSubmit={handleSubmit} className="space-y-8">
      {/* ── Option selector ─────────────────────────────────────── */}
      <fieldset>
        <legend className="mb-3 text-sm font-medium text-muted-foreground">
          What are you contributing?
        </legend>
        <div className="flex gap-3" role="radiogroup" aria-label="Contribution type">
          {(
            [
              ["existing_breed", "Images for an existing breed"],
              ["new_breed", "Suggest a new breed"],
            ] as [Option, string][]
          ).map(([val, label]) => (
            <button
              key={val}
              type="button"
              role="radio"
              aria-checked={option === val}
              onClick={() => {
                setOption(val);
                setStatus({ type: "idle" });
              }}
              className={`flex-1 rounded-lg border-2 px-4 py-3 text-sm font-medium transition-colors ${
                option === val
                  ? "border-pet bg-pet-muted text-pet"
                  : "border-input bg-background text-muted-foreground hover:border-muted-foreground"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </fieldset>

      {/* ── Breed name ──────────────────────────────────────────── */}
      <div>
        <label className="mb-1.5 block text-sm font-medium">
          {option === "new_breed"
            ? "Proposed breed name"
            : "Breed name"}
          <span className="ml-0.5 text-destructive">*</span>
        </label>

        {option === "existing_breed" ? (
          <select
            value={breedName}
            onChange={(e) => setBreedName(e.target.value)}
            className="w-full rounded-lg border border-input bg-background px-3 py-2 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-pet"
            disabled={status.type === "uploading"}
          >
            <option value="">— Select a breed —</option>
            {BREED_PRESETS.map((b) => (
              <option key={b} value={b}>
                {b}
              </option>
            ))}
          </select>
        ) : (
          <input
            type="text"
            value={breedName}
            onChange={(e) => setBreedName(e.target.value)}
            placeholder="e.g. Siberian Cat"
            className="w-full rounded-lg border border-input bg-background px-3 py-2 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-pet"
            disabled={status.type === "uploading"}
          />
        )}
      </div>

      {/* ── Species ─────────────────────────────────────────────── */}
      <div>
        <label className="mb-1.5 block text-sm font-medium">
          Species <span className="ml-0.5 text-destructive">*</span>
        </label>
        <select
          value={species}
          onChange={(e) => setSpecies(e.target.value as "cat" | "dog")}
          className="w-full rounded-lg border border-input bg-background px-3 py-2 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-pet"
          disabled={status.type === "uploading"}
        >
          <option value="cat">Cat</option>
          <option value="dog">Dog</option>
        </select>
      </div>

      {/* ── New-breed fields ────────────────────────────────────── */}
      {option === "new_breed" && (
        <>
          <div>
            <label className="mb-1.5 block text-sm font-medium">
              Origin <span className="ml-0.5 text-destructive">*</span>
            </label>
            <input
              type="text"
              value={origin}
              onChange={(e) => setOrigin(e.target.value)}
              placeholder="e.g. Russia"
              className="w-full rounded-lg border border-input bg-background px-3 py-2 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-pet"
              disabled={status.type === "uploading"}
            />
          </div>

          <div>
            <label className="mb-1.5 block text-sm font-medium">
              Description <span className="ml-0.5 text-destructive">*</span>
            </label>
            <textarea
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="Describe the breed's appearance, temperament, and key traits..."
              rows={4}
              className="w-full rounded-lg border border-input bg-background px-3 py-2 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-pet resize-y"
              disabled={status.type === "uploading"}
            />
          </div>
        </>
      )}

      {/* ── File drop zone ──────────────────────────────────────── */}
      <div>
        <label className="mb-1.5 block text-sm font-medium">
          Images <span className="ml-0.5 text-destructive">*</span>
          <span className="ml-2 text-xs text-muted-foreground">
            (up to 5, max 10 MB each, JPG or PNG)
          </span>
        </label>

        <div
          {...getRootProps()}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed p-8 transition-colors ${
            isDragActive
              ? "border-pet bg-pet-muted"
              : "border-muted-foreground/30 bg-muted/20 hover:border-muted-foreground/50"
          }`}
        >
          <input {...getInputProps()} />
          <ImagePlus className="mb-2 h-8 w-8 text-muted-foreground" />
          {isDragActive ? (
            <p className="text-sm font-medium text-pet">Drop images here</p>
          ) : (
            <p className="text-sm text-muted-foreground">
              Drag & drop images here, or click to browse
            </p>
          )}
        </div>

        {previews.length > 0 && (
          <div className="mt-3 grid grid-cols-5 gap-2">
            {previews.map((url, i) => (
              <div
                key={i}
                className="group relative aspect-square overflow-hidden rounded-lg border bg-muted"
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={url}
                  alt={`Preview ${i + 1}`}
                  className="h-full w-full object-cover"
                />
                <button
                  type="button"
                  onClick={() => removeFile(i)}
                  className="absolute right-1 top-1 flex h-5 w-5 items-center justify-center rounded-full bg-black/60 text-white opacity-0 transition-opacity group-hover:opacity-100 focus-visible:opacity-100"
                  aria-label={`Remove image ${i + 1}`}
                  disabled={status.type === "uploading"}
                >
                  <X className="h-3 w-3" aria-hidden="true" />
                </button>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* ── Notes ───────────────────────────────────────────────── */}
      <div>
        <label className="mb-1.5 block text-sm font-medium">
          Additional notes
        </label>
        <textarea
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
          placeholder="Any extra info the review team should know..."
          rows={3}
          className="w-full rounded-lg border border-input bg-background px-3 py-2 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-pet resize-y"
          disabled={status.type === "uploading"}
        />
        {notes.length > 1000 && (
          <p className="mt-1 text-xs text-destructive">
            Maximum 1000 characters
          </p>
        )}
      </div>

      {/* ── Status feedback ─────────────────────────────────────── */}
      {status.type === "error" && (
        <div className="rounded-lg border border-destructive/30 bg-destructive/10 px-4 py-3 text-sm text-destructive">
          {status.message}
        </div>
      )}

      {status.type === "success" && (
        <div className="rounded-lg border border-pet/30 bg-pet-muted px-4 py-3 text-sm text-pet">
          {status.message}
        </div>
      )}

      {/* ── Submit ──────────────────────────────────────────────── */}
      <button
        type="submit"
        disabled={!canSubmit() || status.type === "uploading"}
        className="flex w-full items-center justify-center gap-2 rounded-lg bg-pet px-6 py-3 text-sm font-semibold text-white transition-colors hover:bg-pet/90 disabled:cursor-not-allowed disabled:opacity-50"
      >
        {status.type === "uploading" ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" />
            Uploading… {status.progress}%
          </>
        ) : (
          <>
            <Send className="h-4 w-4" />
            Submit for review
          </>
        )}
      </button>
    </form>
  );
}
