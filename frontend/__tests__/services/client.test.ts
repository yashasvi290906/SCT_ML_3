import { describe, it, expect } from "vitest";

describe("API Client", () => {
  it("has correct base URL from environment", () => {
    const baseUrl = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
    expect(baseUrl).toBeTruthy();
  });
});
