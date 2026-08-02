import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Admin — Review Contributions",
  description:
    "Review and moderate user-submitted breed contributions. Approve, reject, or request additional information for pending submissions to the PetInsight AI training dataset.",
  robots: { index: false, follow: false },
  openGraph: {
    title: "Admin Dashboard | PetInsight AI",
    description:
      "Admin moderation panel for reviewing pet breed contributions.",
    url: "/admin",
  },
  twitter: {
    title: "Admin Dashboard | PetInsight AI",
    description:
      "Admin moderation panel for reviewing pet breed contributions.",
  },
};

export default function AdminLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return children;
}
