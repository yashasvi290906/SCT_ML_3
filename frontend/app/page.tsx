import type { Metadata } from "next";
import dynamic from "next/dynamic";
import { Suspense } from "react";
import Hero from "@/components/sections/Hero";
import Features from "@/components/sections/Features";
import ExamplePredictions from "@/components/sections/ExamplePredictions";

const HowItWorks = dynamic(() => import("@/components/sections/HowItWorks"), {
  loading: () => <div className="h-96" />,
});
const ModelPerformance = dynamic(() => import("@/components/sections/ModelPerformance"), {
  loading: () => <div className="h-64" />,
});
const TechStack = dynamic(() => import("@/components/sections/TechStack"), {
  loading: () => <div className="h-64" />,
});
const DatasetOverview = dynamic(() => import("@/components/sections/DatasetOverview"), {
  loading: () => <div className="h-64" />,
});
const Faq = dynamic(() => import("@/components/sections/Faq"), {
  loading: () => <div className="h-64" />,
});
const CTA = dynamic(() => import("@/components/sections/CTA"), {
  loading: () => <div className="h-48" />,
});

export const metadata: Metadata = {
  title: "Home",
  description:
    "Identify your pet's breed instantly with AI. Upload a photo of your dog or cat for confidence-scored predictions with explainable Grad-CAM heatmaps, and explore 37 detailed breed profiles.",
  openGraph: {
    title: "PetInsight AI — Know your pet, pixel by pixel",
    description:
      "Upload a photo of your dog or cat to instantly identify its breed with confidence scores, explainable heatmaps and full breed profiles.",
    url: "/",
  },
  twitter: {
    title: "PetInsight AI — Know your pet, pixel by pixel",
    description:
      "Upload a photo of your dog or cat to instantly identify its breed with confidence scores and explainable heatmaps.",
  },
};

export default function Home() {
  return (
    <>
      <Hero />
      <Features />
      <Suspense fallback={<div className="h-96" />}>
        <ExamplePredictions />
      </Suspense>
      <Suspense fallback={<div className="h-96" />}>
        <HowItWorks />
      </Suspense>
      <Suspense fallback={<div className="h-64" />}>
        <ModelPerformance />
      </Suspense>
      <Suspense fallback={<div className="h-64" />}>
        <TechStack />
      </Suspense>
      <Suspense fallback={<div className="h-64" />}>
        <DatasetOverview />
      </Suspense>
      <Suspense fallback={<div className="h-64" />}>
        <Faq />
      </Suspense>
      <Suspense fallback={<div className="h-48" />}>
        <CTA />
      </Suspense>
    </>
  );
}
