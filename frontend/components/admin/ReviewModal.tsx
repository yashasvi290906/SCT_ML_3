"use client";

import { memo, useEffect } from "react";

interface Props {
  type: "reject" | "request-info";
  reason: string;
  onReasonChange: (val: string) => void;
  onConfirm: () => void;
  onCancel: () => void;
}

function ReviewModalInner({ type, reason, onReasonChange, onConfirm, onCancel }: Props) {
  const headingId = "review-modal-heading";

  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") onCancel();
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onCancel]);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/40"
      role="dialog"
      aria-modal="true"
      aria-labelledby={headingId}
      onClick={(e) => {
        if (e.target === e.currentTarget) onCancel();
      }}
    >
      <div className="w-full max-w-md rounded-lg bg-card p-6 shadow-xl">
        <h2 id={headingId} className="mb-1 text-base font-semibold">
          {type === "reject" ? "Reject Contribution" : "Request More Information"}
        </h2>
        <p className="mb-4 text-sm text-muted-foreground">
          {type === "reject"
            ? "Provide a reason for rejection. The contributor will see this."
            : "Explain what additional information is needed."}
        </p>

        <label htmlFor="review-modal-reason" className="sr-only">
          {type === "reject" ? "Rejection reason" : "Additional information requested"}
        </label>
        <textarea
          id="review-modal-reason"
          value={reason}
          onChange={(e) => onReasonChange(e.target.value)}
          placeholder={
            type === "reject"
              ? "Reason for rejection..."
              : "What additional info is needed..."
          }
          rows={4}
          className="w-full resize-y rounded-lg border border-input bg-background px-3 py-2 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-pet"
          autoFocus
        />

        <div className="mt-4 flex justify-end gap-3">
          <button
            type="button"
            onClick={onCancel}
            className="rounded-lg border border-input px-4 py-2 text-sm font-medium transition-colors hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-pet"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={onConfirm}
            disabled={!reason.trim()}
            className="rounded-lg bg-pet px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-pet/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-pet disabled:opacity-50"
          >
            {type === "reject" ? "Confirm Reject" : "Send Request"}
          </button>
        </div>
      </div>
    </div>
  );
}

export const ReviewModal = memo(ReviewModalInner);
