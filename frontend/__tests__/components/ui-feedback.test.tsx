import { describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ConfidenceMeter, confidenceColor } from "@/components/features/predict/confidence-meter";
import { ErrorState, describeError } from "@/components/common/error-state";
import { StatusBadge } from "@/components/common/status-badge";
import { ApiError } from "@/services/api/client";

function matchMediaMock(matches: boolean) {
  return vi.fn().mockImplementation((query: string) => ({
    matches,
    media: query,
    onchange: null,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
    addListener: vi.fn(),
    removeListener: vi.fn(),
    dispatchEvent: vi.fn(),
  }));
}

describe("ConfidenceMeter", () => {
  it("shows the final value immediately when reduced motion is on", () => {
    const mql = matchMediaMock(true);
    vi.spyOn(window, "matchMedia").mockImplementation(mql);
    render(<ConfidenceMeter value={80} />);
    expect(screen.getByText("80%")).toBeInTheDocument();
  });

  it("exposes an accessible meter with the rounded value", () => {
    render(<ConfidenceMeter value={94.1} />);
    const meter = screen.getByRole("meter");
    expect(meter).toHaveAttribute("aria-valuenow", "94");
    expect(meter).toHaveAttribute("aria-valuemin", "0");
    expect(meter).toHaveAttribute("aria-valuemax", "100");
  });

  it("clamps out-of-range values", () => {
    const { rerender } = render(<ConfidenceMeter value={150} />);
    expect(screen.getByRole("meter")).toHaveAttribute("aria-valuenow", "100");
    rerender(<ConfidenceMeter value={-5} />);
    expect(screen.getByRole("meter")).toHaveAttribute("aria-valuenow", "0");
  });

  it("renders the label and unit", () => {
    render(<ConfidenceMeter value={50} />);
    expect(screen.getByText("confidence")).toBeInTheDocument();
  });

  it("animates to the final value", async () => {
    render(<ConfidenceMeter value={80} />);
    await waitFor(() => expect(screen.getByText("80%")).toBeInTheDocument(), { timeout: 3000 });
  });
});

describe("confidenceColor", () => {
  it("returns semantic chart colours per band", () => {
    expect(confidenceColor(90)).toBe("var(--chart-1)");
    expect(confidenceColor(70)).toBe("var(--chart-2)");
    expect(confidenceColor(30)).toBe("var(--chart-3)");
  });
});

describe("ErrorState", () => {
  it("describes ApiError codes into friendly copy", () => {
    const error = new ApiError("Model not loaded", 503, undefined, "model_unavailable");
    const detail = describeError(error);
    expect(detail.title).toBe("The model isn't loaded yet");
    expect(detail.kind).toBe("model");
  });

  it("renders an alert with a retry action", async () => {
    const user = userEvent.setup();
    const onRetry = vi.fn();
    render(<ErrorState error={new Error("boom")} onRetry={onRetry} />);
    expect(screen.getByRole("alert")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /try again/i }));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });
});

describe("StatusBadge", () => {
  it("shows backend online for healthy status", () => {
    render(<StatusBadge status="online" />);
    expect(screen.getByText("Backend online")).toBeInTheDocument();
  });

  it("shows backend offline when the API is unreachable", () => {
    render(<StatusBadge status="offline" />);
    expect(screen.getByText("Backend offline")).toBeInTheDocument();
  });
});
