import { describe, it, expect } from "vitest";

import type { PredictResponse } from "@/types";

describe("Prediction Service Types", () => {
  it("PredictResponse has required fields", () => {
    const resp: PredictResponse = {
      success: true,
      recognized: true,
      message: "Identified as Persian Cat",
      prediction: {
        breed: "Persian Cat",
        confidence: 94.2,
        top_predictions: [
          { breed: "Persian Cat", confidence: 94.2 },
          { breed: "Siamese Cat", confidence: 3.1 },
        ],
        processing_time_ms: 45.2,
      },
      breed_information: null,
      can_contribute: false,
    };
    expect(resp.success).toBe(true);
    expect(resp.recognized).toBe(true);
    expect(resp.prediction?.top_predictions).toHaveLength(2);
  });

  it("PredictResponse handles unrecognized", () => {
    const resp: PredictResponse = {
      success: true,
      recognized: false,
      message: "Could not confidently identify",
      prediction: {
        top_predictions: [
          { breed: "Persian Cat", confidence: 42.1 },
        ],
        processing_time_ms: 40.0,
      },
      can_contribute: true,
    };
    expect(resp.recognized).toBe(false);
    expect(resp.can_contribute).toBe(true);
  });
});
