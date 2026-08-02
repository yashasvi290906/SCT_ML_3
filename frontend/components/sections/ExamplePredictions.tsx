"use client";

import Link from "next/link";
import Image from "next/image";
import { motion } from "framer-motion";
import { ArrowRight } from "lucide-react";
import { SectionHeading } from "@/components/common/section-heading";
import { EXAMPLE_PREDICTIONS } from "@/constants/content";
import { fadeUp, staggerContainer } from "@/lib/motion";

/** Live-demo preview: real dataset photos with their top predictions. */
export default function ExamplePredictions() {
  return (
    <section id="examples" className="scroll-mt-20 py-20" aria-labelledby="examples-heading">
      <div className="wide-container">
        <SectionHeading
          eyebrow="Live demo"
          title="Real photos, real predictions"
          description="A preview of what the model sees — every image below is from the training dataset, with its top-1 prediction and confidence."
        />
        <motion.div
          variants={staggerContainer}
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true, margin: "-80px" }}
          className="mt-12 grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6"
        >
          {EXAMPLE_PREDICTIONS.map((example) => (
            <motion.div key={example.image} variants={fadeUp} className="group">
              <Link
                href="/identify"
                aria-label={`Try it: predicted as ${example.breed}`}
                className="relative block aspect-square overflow-hidden rounded-xl border bg-muted"
              >
                <Image
                  src={example.image}
                  alt={example.alt}
                  fill
                  sizes="(max-width: 640px) 50vw, (max-width: 1024px) 33vw, 16vw"
                  className="object-cover transition-transform duration-500 group-hover:scale-105"
                />
                <div className="absolute inset-0 bg-gradient-to-t from-black/70 via-transparent to-transparent opacity-80 transition-opacity group-hover:opacity-95" />
                <div className="absolute inset-x-0 bottom-0 p-2.5">
                  <p className="text-xs font-semibold text-white">{example.breed}</p>
                  <p className="text-[10px] tabular-nums text-white/70">{example.confidence}%</p>
                </div>
                <span className="absolute right-2 top-2 rounded-full bg-black/40 p-1 text-white opacity-0 backdrop-blur transition-opacity group-hover:opacity-100">
                  <ArrowRight className="h-3 w-3" aria-hidden />
                </span>
              </Link>
            </motion.div>
          ))}
        </motion.div>
        <motion.p
          variants={fadeUp}
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true }}
          className="mt-8 text-center text-sm text-muted-foreground"
        >
          Bring your own photo —{" "}
          <Link href="/identify" className="font-medium text-primary hover:underline">
            try the live classifier
          </Link>
        </motion.p>
      </div>
    </section>
  );
}
