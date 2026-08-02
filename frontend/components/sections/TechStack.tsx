"use client";

import { motion } from "framer-motion";
import { SectionHeading } from "@/components/common/section-heading";
import { TECH_STACK } from "@/constants/content";
import { fadeUp, staggerContainer } from "@/lib/motion";

/** Technology stack grid. */
export default function TechStack() {
  return (
    <section className="py-20" aria-labelledby="stack-heading">
      <div className="wide-container">
        <SectionHeading
          eyebrow="Technology"
          title="A modern stack, end to end"
          description="PyTorch for inference, FastAPI for the API, and a Next.js interface tuned for speed."
        />
        <motion.ul
          variants={staggerContainer}
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true, margin: "-80px" }}
          className="mt-12 grid gap-4 sm:grid-cols-2 lg:grid-cols-3"
        >
          {TECH_STACK.map((tech) => (
            <motion.li
              key={tech.name}
              variants={fadeUp}
              className="rounded-xl border bg-card p-5 transition-colors hover:border-primary/40"
            >
              <p className="text-[11px] font-semibold uppercase tracking-wider text-primary">
                {tech.category}
              </p>
              <h3 className="mt-1.5 font-heading text-base font-semibold">{tech.name}</h3>
              <p className="mt-1.5 text-sm leading-relaxed text-muted-foreground">
                {tech.description}
              </p>
            </motion.li>
          ))}
        </motion.ul>
      </div>
    </section>
  );
}
