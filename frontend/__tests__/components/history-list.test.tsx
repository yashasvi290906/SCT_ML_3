import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { HistoryProvider } from "@/hooks/useHistory";
import { HistoryList } from "@/components/features/history/history-list";
import type { HistoryEntry } from "@/hooks/useHistory";

const STORAGE_KEY = "petinsight.history";

function entry(overrides: Partial<HistoryEntry> = {}): HistoryEntry {
  return {
    id: "abc-123",
    imageDataUrl: "data:image/jpeg;base64,AAAA",
    prediction: "Beagle",
    confidence: 0.941,
    top3: [{ breed: "Beagle", confidence: 0.941, rank: 1 }],
    recognized: true,
    latencyMs: 45,
    model: "mobilenetv3",
    modelVersion: "v1",
    timestamp: "2026-07-01T10:00:00.000Z",
    source: "upload",
    ...overrides,
  };
}

function renderList(entries: HistoryEntry[]) {
  window.localStorage.setItem(STORAGE_KEY, JSON.stringify(entries));
  return render(
    <HistoryProvider>
      <HistoryList />
    </HistoryProvider>,
  );
}

describe("HistoryList", () => {
  it("renders saved predictions from localStorage", () => {
    renderList([entry()]);
    expect(screen.getByText("Beagle")).toBeInTheDocument();
    expect(screen.getByText(/1 of 1 predictions/i)).toBeInTheDocument();
  });

  it("shows an empty state when there is no history", () => {
    renderList([]);
    expect(screen.getByText(/no predictions yet/i)).toBeInTheDocument();
  });

  it("filters by search query", async () => {
    const user = userEvent.setup();
    renderList([entry({ id: "1", prediction: "Beagle" }), entry({ id: "2", prediction: "Shih Tzu" })]);
    const input = screen.getByRole("searchbox") ?? screen.getByPlaceholderText(/search/i);
    await user.type(input, "shih");
    expect(screen.getByText("Shih Tzu")).toBeInTheDocument();
    expect(screen.queryByText("Beagle")).not.toBeInTheDocument();
  });

  it("filters by recognition status", async () => {
    const user = userEvent.setup();
    renderList([entry({ id: "1", prediction: "Beagle" }), entry({ id: "2", recognized: false, prediction: "Unknown" })]);
    await user.click(screen.getByRole("button", { name: "Unrecognized" }));
    expect(screen.getByText("Unknown")).toBeInTheDocument();
    expect(screen.queryByText("Beagle")).not.toBeInTheDocument();
  });

  it("clears history after confirming the dialog", async () => {
    const user = userEvent.setup();
    renderList([entry()]);
    await user.click(screen.getByRole("button", { name: /clear all/i }));
    await user.click(await screen.findByRole("button", { name: /delete|clear/i }));
    expect(screen.getByText(/no predictions yet/i)).toBeInTheDocument();
  });
});
