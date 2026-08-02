import type { Metadata } from "next";
import PageContainer from "@/components/common/PageContainer";
import { BreedExplorer } from "@/components/features/breeds/breed-explorer";

export const metadata: Metadata = {
  title: "Breed Explorer",
  description:
    "Browse all 37 supported dog and cat breeds. Search, filter and open detailed profiles with temperament, size, lifespan, grooming and health notes.",
  openGraph: {
    title: "Pet Breed Explorer | PetInsight AI",
    description:
      "Explore detailed profiles of every supported dog and cat breed — temperament, size, lifespan, grooming and health traits.",
    url: "/breeds",
  },
  twitter: {
    title: "Pet Breed Explorer | PetInsight AI",
    description:
      "Explore detailed profiles of every supported dog and cat breed.",
  },
};

export default function Breeds() {
  return (
    <PageContainer
      title="Breed Explorer"
      description="All 37 breeds the model can recognise — search, filter by species and open a full profile."
    >
      <BreedExplorer />
    </PageContainer>
  );
}
