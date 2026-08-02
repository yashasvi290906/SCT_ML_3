import type { Metadata } from "next";
import PageContainer from "@/components/common/PageContainer";
import JsonLd from "@/components/common/JsonLd";

export const metadata: Metadata = {
  title: "About",
  description:
    "Learn about PetInsight AI — an open-source AI-powered pet breed identification platform. Discover the SVM and HOG technology behind breed recognition and how you can contribute.",
  openGraph: {
    title: "About PetInsight AI",
    description:
      "Learn about the open-source AI platform for pet breed identification. Discover SVM/HOG technology, the community dataset, and how to get involved.",
    url: "/about",
  },
  twitter: {
    title: "About PetInsight AI",
    description:
      "Learn about the open-source AI platform for pet breed identification.",
  },
};

export default function About() {
  return (
    <PageContainer
      title="About PetInsight AI"
      description="Learn about the project, the technology behind it, and how you can get involved."
    >
      <JsonLd
        data={{
          "@context": "https://schema.org",
          "@type": "Organization",
          name: "PetInsight AI",
          description:
            "Open-source AI-powered pet breed identification platform using SVM and HOG feature extraction.",
          url: "https://petinsight.vercel.app",
          application: {
            "@type": "WebApplication",
            name: "PetInsight AI",
            applicationCategory: "Multimedia",
          },
        }}
      />
      <div className="space-y-6">
        <section>
          <h2 className="mb-2 text-xl font-semibold">Project</h2>
          <p className="text-muted-foreground">
            PetInsight AI is an open-source platform that uses machine learning
            to identify dog breeds from photographs. The project combines a
            Support Vector Machine classifier trained on coat and轮廓 features
            with a community-contributed dataset that grows more accurate over
            time.
          </p>
        </section>
        <section>
          <h2 className="mb-2 text-xl font-semibold">Technology</h2>
          <p className="text-muted-foreground">
            The frontend is built with Next.js and Tailwind CSS. The backend
            API runs on FastAPI with a MongoDB Atlas database. Breed
            classification is performed by a linear SVM trained on HOG-based
            feature vectors extracted from dog face regions.
          </p>
        </section>
        <section>
          <h2 className="mb-2 text-xl font-semibold">Contributing</h2>
          <p className="text-muted-foreground">
            Contributions are welcome through the Contribute page, where you
            can submit labeled dog photos. Developers can also contribute via
            the GitHub repository — pull requests, bug reports, and feature
            suggestions are appreciated.
          </p>
        </section>
      </div>
    </PageContainer>
  );
}
