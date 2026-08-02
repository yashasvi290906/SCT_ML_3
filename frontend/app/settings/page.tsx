import type { Metadata } from "next";
import PageContainer from "@/components/common/PageContainer";
import { SettingsForm } from "@/components/features/settings/settings-form";

export const metadata: Metadata = {
  title: "Settings",
  description:
    "Personalise PetInsight AI: theme, prediction defaults, explainability preferences and on-device history management.",
};

export default function Settings() {
  return (
    <PageContainer
      title="Settings"
      description="Everything here is stored locally in your browser — nothing is sent to the server."
    >
      <SettingsForm />
    </PageContainer>
  );
}
