"use client";

import { motion } from "framer-motion";
import { SectionHeading } from "@/components/common/section-heading";
import { DATASET_BREAKDOWN } from "@/constants/content";
import { fadeUp, staggerContainer } from "@/lib/motion";

/** Dataset overview with species breakdown bars. */
export default function DatasetOverview() {
  return (
    <section className="border-y bg-muted/30 py-20" aria-labelledby="dataset-heading">
      <div className="wide-container">
        <div className="grid items-center gap-12 lg:grid-cols-2">
          <SectionHeading
            align="left"
            eyebrow="The dataset"
            title="Community-curated, growing every day"
            description="Photos are validated by human reviewers before they join the training set. Contributions feed the next model round — the dataset is the product."
          />
          <motion.div
            variants={staggerContainer}
            initial="hidden"
            whileInView="visible"
            viewport={{ once: true, margin: "-80px" }}
            className="space-y-6"
          >
            {DATASET_BREAKDOWN.map((group) => (
              <motion.div key={group.label} variants={fadeUp}>
                <div className="mb-2 flex items-baseline justify-between text-sm">
                  <span className="font-medium">{group.label}</span>
                  <span className="tabular-nums text-muted-foreground">
                    {group.value} breeds
                  </span>
                </div>
                <div className="h-3 overflow-hidden rounded-full bg-secondary" role="progressbar" aria-valuemin={0} aria-valuemax={25} aria-valuenow={group.value} aria-label={`${group.label} breeds`}>
                  <motion.div
                    className="h-full rounded-full"
                    style={{ backgroundColor: group.color }}
                    initial={{ width: 0 }}
                    whileInView={{ width: `${(group.value / 25) * 100}%` }}
                    viewport={{ once: true }}
                    transition={{ duration: 0.9, ease: "easeOut" }}
                  />
                </div>
              </motion.div>
            ))}
            <motion.p variants={fadeUp} className="text-xs text-muted-foreground">
              Currently 7.3k labelled images across 37 breeds. Every approved contribution adds
              photos AND a richer breed profile to the explorer.
            </motion.p>
          </motion.div>
        </div>
      </div>
    </section>
  );
}
