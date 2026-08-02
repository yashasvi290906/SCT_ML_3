import type { Metadata } from "next";
import PageContainer from "@/components/common/PageContainer";
import { PredictWorkflow } from "@/components/features/predict/predict-workflow";

export const metadata: Metadata = {
  title: "Identify a Breed",
  description:
    "Upload a photo of your dog or cat and get an instant, explainable breed prediction. Top-3 confidence scores, Grad-CAM heatmaps and full breed profiles.",
  openGraph: {
    title: "Identify a Pet Breed | PetInsight AI",
    description:
      "Upload a pet photo and our AI identifies the breed instantly — with confidence scores, explainability heatmaps and detailed breed information.",
    url: "/identify",
  },
  twitter: {
    title: "Identify a Pet Breed | PetInsight AI",
    description: "Upload a pet photo and our AI identifies the breed instantly.",
  },
};

export default function Identify() {
  return (
    <PageContainer
      title="Identify a Breed"
      description="Drop, paste or browse to a photo of your pet. The model answers in under a second — with confidence scores and an explainable heatmap."
    >
      <PredictWorkflow />
    </PageContainer>
  );
}
