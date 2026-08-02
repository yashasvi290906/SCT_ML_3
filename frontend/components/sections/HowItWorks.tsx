"use client";

import { Fragment } from "react";
import { motion } from "framer-motion";
import {
  Upload,
  Cpu,
  Search,
  BookOpen,
  ArrowRight,
  ArrowDown,
} from "lucide-react";
import StepCard from "@/components/common/StepCard";

const steps = [
  {
    icon: Upload,
    title: "Upload Image",
    description: "Take or upload a clear photo of your dog or cat.",
  },
  {
    icon: Cpu,
    title: "AI Extracts Features",
    description: "Our model analyzes coat patterns, face shape, and key traits.",
  },
  {
    icon: Search,
    title: "SVM Identifies Breed",
    description: "A trained classifier matches features against known breeds.",
  },
  {
    icon: BookOpen,
    title: "Explore Breed Profile",
    description: "View origin, temperament, health, grooming, and care tips.",
  },
];

const containerVariants = {
  hidden: { opacity: 0 },
  visible: {
    opacity: 1,
    transition: { staggerChildren: 0.2 },
  },
};

const stepVariants = {
  hidden: { opacity: 0, y: 24 },
  visible: { opacity: 1, y: 0, transition: { duration: 0.5 } },
};

export default function HowItWorks() {
  return (
    <section className="border-t">
      <div className="content-container py-16 sm:py-20">
        <div className="mb-12 text-center">
          <h2 className="text-3xl font-bold tracking-tight sm:text-4xl">
            How It Works
          </h2>
          <p className="mt-2 text-muted-foreground">
            From photo to breed profile in four simple steps.
          </p>
        </div>

        <motion.div
          className="flex flex-col items-center md:flex-row md:items-start"
          variants={containerVariants}
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true, margin: "-80px" }}
        >
          {steps.map((step, index) => (
            <Fragment key={step.title}>
              <motion.div
                className="flex-1"
                variants={stepVariants}
              >
                <StepCard
                  number={index + 1}
                  icon={step.icon}
                  title={step.title}
                  description={step.description}
                />
              </motion.div>

              {index < steps.length - 1 && (
                <>
                  <div className="flex items-center py-3 text-muted-foreground md:hidden">
                    <ArrowDown className="h-5 w-5" aria-hidden="true" />
                  </div>
                  <div className="hidden items-center px-2 text-muted-foreground md:flex">
                    <ArrowRight className="h-5 w-5" aria-hidden="true" />
                  </div>
                </>
              )}
            </Fragment>
          ))}
        </motion.div>
      </div>
    </section>
  );
}
