import type { Metadata } from "next";
import PageContainer from "@/components/common/PageContainer";
import ComparisonClient from "@/components/comparison/ComparisonClient";

export const metadata: Metadata = {
  title: "Compare Breeds",
  description:
    "Select two or more pet breeds to compare their traits side by side. Evaluate size, temperament, exercise needs, grooming frequency, lifespan, and health considerations to find your perfect match.",
  openGraph: {
    title: "Compare Pet Breeds Side by Side | PetInsight AI",
    description:
      "Select breeds to compare across key attributes: size, temperament, exercise needs, grooming frequency, and health considerations.",
    url: "/compare",
  },
  twitter: {
    title: "Compare Pet Breeds Side by Side | PetInsight AI",
    description:
      "Select breeds to compare across key attributes: size, temperament, exercise needs, grooming frequency, and health considerations.",
  },
};

export default function Compare() {
  return (
    <PageContainer
      title="Compare Breeds"
      description="Select two or more breeds to compare their traits side by side and find the best match for your lifestyle."
    >
      <ComparisonClient />
    </PageContainer>
  );
}
