import {
  Brain,
  BookOpen,
  GitCompare,
  Shield,
  Users,
  BarChart3,
} from "lucide-react";
import FeatureCard from "@/components/common/FeatureCard";

const features = [
  {
    icon: Brain,
    title: "AI Breed Identification",
    description:
      "Upload a dog photo and our SVM classifier predicts the breed with confidence scoring and visual feature breakdown.",
  },
  {
    icon: BookOpen,
    title: "Breed Encyclopedia",
    description:
      "Browse detailed profiles covering temperament, size, lifespan, coat type, grooming needs, and health considerations.",
  },
  {
    icon: GitCompare,
    title: "Breed Comparison",
    description:
      "Compare breeds side by side across key traits to find the best match for your lifestyle and living situation.",
  },
  {
    icon: Shield,
    title: "Pet Care Guide",
    description:
      "Access breed-specific care recommendations covering nutrition, exercise requirements, training tips, and common health issues.",
  },
  {
    icon: Users,
    title: "Community Contributions",
    description:
      "Submit labeled dog photos to help improve model accuracy and expand breed coverage across the platform.",
  },
  {
    icon: BarChart3,
    title: "Growing Dataset",
    description:
      "Track the size and diversity of our training dataset as the community contributes more images and breed varieties.",
  },
];

export default function Features() {
  return (
    <section className="border-t bg-muted/30">
      <div className="content-container py-16 sm:py-20">
        <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {features.map((feature) => (
            <FeatureCard
              key={feature.title}
              icon={feature.icon}
              title={feature.title}
              description={feature.description}
            />
          ))}
        </div>
      </div>
    </section>
  );
}
