import { describe, it, expect } from "vitest";

import type { BreedDetail, BreedListResponse } from "@/types";

describe("Breed Service Types", () => {
  it("BreedDetail has all required fields", () => {
    const breed: BreedDetail = {
      name: "Test",
      species: "cat",
      origin: "Test",
      country: "Test",
      lifespan: "10-15 years",
      weight: "3-5 kg",
      height: "25-30 cm",
      coat_type: "Short",
      temperament: "Friendly",
      energy_level: "medium",
      trainability: "medium",
      exercise_needs: "Low",
      grooming_needs: "Low",
      health_issues: "None",
      diet: "Standard",
      climate_suitability: "Indoor",
      apartment_friendly: true,
      good_with_children: true,
      good_with_other_pets: true,
      interesting_facts: "Fact",
      similar_breeds: ["Other"],
    };
    expect(breed.name).toBe("Test");
    expect(breed.species).toBe("cat");
    expect(breed.similar_breeds).toHaveLength(1);
  });

  it("BreedListResponse has count and breeds", () => {
    const resp: BreedListResponse = {
      count: 2,
      breeds: [
        { name: "A", species: "cat", origin: "X" },
        { name: "B", species: "dog", origin: "Y" },
      ],
    };
    expect(resp.count).toBe(2);
    expect(resp.breeds).toHaveLength(2);
  });
});
