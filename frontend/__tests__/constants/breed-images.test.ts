import { describe, expect, it } from "vitest";
import { breedImage } from "@/constants/breed-images";

describe("breedImage", () => {
  it("returns a public path for breeds with dataset photos", () => {
    expect(breedImage("American Bulldog")).toBe("/breeds/american-bulldog.jpg");
    expect(breedImage("Soft-Coated Wheaten Terrier")).toBe(
      "/breeds/soft-coated-wheaten-terrier.jpg",
    );
    expect(breedImage("Abyssinian Cat")).toBe("/breeds/abyssinian-cat.jpg");
  });

  it("returns null for breeds without dataset photos", () => {
    for (const name of ["German Shepherd", "Golden Retriever", "Great Dane", "Labrador Retriever", "Lhasa Apso"]) {
      expect(breedImage(name)).toBeNull();
    }
  });

  it("is case-insensitive and tolerates extra whitespace", () => {
    expect(breedImage("  shiba inu  ")).toBe("/breeds/shiba-inu.jpg");
  });
});
