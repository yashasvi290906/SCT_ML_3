import { describe, it, expect } from "vitest";

import type { BreedComparisonResponse } from "@/types";

describe("Comparison Service Types", () => {
  it("BreedComparisonResponse has breeds and shared_traits", () => {
    const resp: BreedComparisonResponse = {
      breeds: [
        {
          breed: "Persian Cat",
          details: {
            name: "Persian Cat",
            species: "cat",
            origin: "Iran",
            country: "Iran",
            lifespan: "12-17 years",
            weight: "3-7 kg",
            height: "25-38 cm",
            coat_type: "Long",
            temperament: "Sweet",
            energy_level: "low",
            trainability: "medium",
            exercise_needs: "Low",
            grooming_needs: "Daily",
            health_issues: "PKD",
            diet: "High-quality",
            climate_suitability: "Indoor",
            apartment_friendly: true,
            good_with_children: true,
            good_with_other_pets: true,
            interesting_facts: "Old breed",
            similar_breeds: ["Exotic"],
          },
        },
      ],
      shared_traits: ["apartment_friendly"],
    };
    expect(resp.breeds).toHaveLength(1);
    expect(resp.shared_traits).toContain("apartment_friendly");
  });
});
