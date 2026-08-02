"use client";

import { motion } from "framer-motion";
import { Gauge } from "lucide-react";
import StatCard from "@/components/common/StatCard";
import { SectionHeading } from "@/components/common/section-heading";
import { MODEL_PERFORMANCE } from "@/constants/content";
import { fadeUp, staggerContainer } from "@/lib/motion";

/** Model performance metrics with animated count-up. */
export default function ModelPerformance() {
  return (
    <section className="border-y bg-muted/30 py-20" aria-labelledby="performance-heading">
      <div className="wide-container">
        <SectionHeading
          eyebrow="Model performance"
          title="Fast, accurate, and honest about it"
          description="Evaluated on a held-out test split. When the model isn't sure, it says so — and shows you why."
        />
        <motion.div
          variants={staggerContainer}
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true, margin: "-80px" }}
          className="mt-12 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4"
        >
          {MODEL_PERFORMANCE.map((metric) => (
            <motion.div key={metric.label} variants={fadeUp} className="relative">
              <StatCard
                icon={Gauge}
                value={metric.value}
                suffix={metric.suffix}
                label={metric.label}
              />
              <p className="mt-2 text-center text-xs text-muted-foreground">{metric.detail}</p>
            </motion.div>
          ))}
        </motion.div>
      </div>
    </section>
  );
}
