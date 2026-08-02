import type { Metadata } from "next";
import PageContainer from "@/components/common/PageContainer";
import { HistoryList } from "@/components/features/history/history-list";

export const metadata: Metadata = {
  title: "Prediction History",
  description:
    "Your on-device prediction history. Search, filter, reopen and clear saved predictions — nothing leaves your browser.",
};

export default function History() {
  return (
    <PageContainer
      title="Prediction History"
      description="Every prediction you've made on this device. Search, filter, reopen — or clear everything with one click."
    >
      <HistoryList />
    </PageContainer>
  );
}
