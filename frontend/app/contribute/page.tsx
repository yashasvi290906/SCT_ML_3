import type { Metadata } from "next";
import dynamic from "next/dynamic";
import { Suspense } from "react";
import { Camera, Loader2 } from "lucide-react";

import PageContainer from "@/components/common/PageContainer";

const ContributionForm = dynamic(
  () => import("@/components/contribution/ContributionForm"),
  {
    loading: () => (
      <div className="flex items-center justify-center py-16">
        <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
      </div>
    ),
  },
);

export const metadata: Metadata = {
  title: "Contribute",
  description:
    "Help improve PetInsight AI's breed identification accuracy. Submit labeled pet photos and breed information to expand our training dataset and make the model smarter for everyone.",
  openGraph: {
    title: "Contribute Pet Photos | PetInsight AI",
    description:
      "Submit images and breed information to help improve our AI breed identification model. Every contribution makes the classifier more accurate.",
    url: "/contribute",
  },
  twitter: {
    title: "Contribute Pet Photos | PetInsight AI",
    description:
      "Submit images and breed information to help improve our AI breed identification model.",
  },
};

export default function Contribute() {
  return (
    <PageContainer
      title="Contribute"
      description="Help us improve PetInsight AI. Submit images and breed information to make the model smarter for everyone."
    >
      <div className="grid gap-10 lg:grid-cols-3">
        {/* ── sidebar — how it works ──────────────────────────────── */}
        <aside className="space-y-6 lg:col-span-1">
          <div className="rounded-lg border bg-card p-6">
            <div className="mb-4 flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-full bg-pet-muted text-pet">
                <Camera className="h-5 w-5" />
              </div>
              <h2 className="text-lg font-semibold">How it works</h2>
            </div>

            <ol className="ml-5 list-decimal space-y-3 text-sm text-muted-foreground">
              <li>Select what you&apos;re contributing to&mdash;an existing breed or a new one.</li>
              <li>Fill in the required fields and upload clear images (JPG or PNG, up to 5).</li>
              <li>Our team reviews every submission before it enters the training pipeline.</li>
              <li>Once approved, your contribution helps improve breed identification accuracy.</li>
            </ol>
          </div>

          <div className="rounded-lg border bg-card p-6">
            <h3 className="mb-2 text-sm font-semibold">Image tips</h3>
            <ul className="space-y-1.5 text-xs text-muted-foreground">
              <li>&bull; Use well-lit, front-facing shots</li>
              <li>&bull; Avoid heavy filters or cropping</li>
              <li>&bull; One pet per image works best</li>
              <li>&bull; Minimum 500&times;500 pixels recommended</li>
              <li>&bull; Accepted formats: JPEG, PNG</li>
            </ul>
          </div>
        </aside>

        {/* ── form ────────────────────────────────────────────────── */}
        <div className="lg:col-span-2">
          <div className="rounded-lg border bg-card p-6 sm:p-8">
            <Suspense fallback={<div className="flex items-center justify-center py-16"><Loader2 className="h-6 w-6 animate-spin text-muted-foreground" /></div>}><ContributionForm /></Suspense>
          </div>
        </div>
      </div>
    </PageContainer>
  );
}
