import type { Metadata } from "next";
import PageContainer from "@/components/common/PageContainer";
import { StatusPage } from "@/components/features/status/status-page";

export const metadata: Metadata = {
  title: "API Status",
  description:
    "Live status of the PetInsight AI backend: liveness, readiness, model state, latency and configured limits.",
};

export default function ApiStatus() {
  return (
    <PageContainer
      title="API Status"
      description="Live health of the inference backend — liveness, model readiness, latency and policy limits."
    >
      <StatusPage />
    </PageContainer>
  );
}
