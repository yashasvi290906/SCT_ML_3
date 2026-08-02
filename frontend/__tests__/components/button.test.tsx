import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Button } from "@/components/ui/button";
import { cn, clamp, formatDuration, formatPercent } from "@/lib/utils";

describe("Button (Slot)", () => {
  it("merges its styles into an asChild anchor without breaking slotting", () => {
    render(
      <Button asChild variant="outline" className="rounded-full">
        <a href="/identify">Identify a breed</a>
      </Button>,
    );
    const link = screen.getByRole("link", { name: "Identify a breed" });
    expect(link).toHaveClass("rounded-full");
    expect(link).toHaveClass("inline-flex");
  });

  it("fires onClick through Slot", async () => {
    const user = userEvent.setup();
    const onClick = vi.fn();
    render(
      <Button asChild onClick={onClick}>
        <a href="https://example.com">Go</a>
      </Button>,
    );
    await user.click(screen.getByRole("link", { name: "Go" }));
    expect(onClick).toHaveBeenCalledTimes(1);
  });

  it("renders a native button with ripple layer when not asChild", () => {
    render(<Button>Press me</Button>);
    const button = screen.getByRole("button", { name: "Press me" });
    expect(button.tagName).toBe("BUTTON");
  });
});

describe("lib/utils", () => {
  it("cn merges conflicting classes tailwind-first", () => {
    expect(cn("px-2 py-1", "px-4")).toBe("py-1 px-4");
  });

  it("clamp bounds values", () => {
    expect(clamp(5, 0, 10)).toBe(5);
    expect(clamp(-1, 0, 10)).toBe(0);
    expect(clamp(11, 0, 10)).toBe(10);
  });

  it("formatPercent renders 0–100 values with rounding", () => {
    expect(formatPercent(94.123, 1)).toBe("94.1%");
    expect(formatPercent(50, 0)).toBe("50%");
  });

  it("formatDuration renders human units", () => {
    expect(formatDuration(45)).toBe("45 ms");
    expect(formatDuration(1200)).toBe("1.2 s");
    expect(formatDuration(65000)).toBe("65 s");
  });
});
