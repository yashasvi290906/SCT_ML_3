"use client";

import Link from "next/link";
import { motion, useReducedMotion } from "framer-motion";
import { Dog, Cat, Sparkles, Upload, PlayCircle, ChevronDown } from "lucide-react";
import { StatusBadge } from "@/components/common/status-badge";
import { useHealth } from "@/hooks/useHealth";
import { fadeUp, staggerContainer } from "@/lib/motion";

const floatAnimation = {
  y: [0, -10, 0],
  transition: { duration: 4, repeat: Infinity, ease: "easeInOut" as const },
};

const floatAnimation2 = {
  y: [0, 10, 0],
  transition: { duration: 5, repeat: Infinity, ease: "easeInOut" as const, delay: 0.6 },
};

export default function Hero() {
  const health = useHealth();
  const reduceMotion = useReducedMotion();

  return (
    <section className="relative overflow-hidden" aria-label="Hero">
      {/* Animated background: soft emerald/gold orbs + grid */}
      <div aria-hidden className="pointer-events-none absolute inset-0">
        <div className="absolute -top-32 left-1/2 h-96 w-[42rem] -translate-x-1/2 rounded-full bg-primary/15 blur-3xl" />
        <div className="absolute right-[8%] top-1/3 h-72 w-72 rounded-full bg-accent/15 blur-3xl" />
        <div
          className="absolute inset-0 opacity-[0.35] dark:opacity-[0.15]"
          style={{
            backgroundImage:
              "linear-gradient(to right, var(--border) 1px, transparent 1px), linear-gradient(to bottom, var(--border) 1px, transparent 1px)",
            backgroundSize: "56px 56px",
            maskImage: "radial-gradient(ellipse 70% 60% at 50% 0%, black 40%, transparent 100%)",
            WebkitMaskImage:
              "radial-gradient(ellipse 70% 60% at 50% 0%, black 40%, transparent 100%)",
          }}
        />
      </div>

      <div className="wide-container relative z-10">
        <motion.div
          className="flex min-h-[calc(100vh-4rem)] flex-col items-center gap-12 py-16 lg:flex-row lg:py-0"
          variants={staggerContainer}
          initial="hidden"
          animate="visible"
        >
          <div className="flex-1 space-y-6 text-center lg:text-left">
            <motion.div variants={fadeUp}>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-primary/20 bg-primary/10 px-3.5 py-1 text-xs font-medium text-primary">
                <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                AI-Powered Pet Breed Identification
              </span>
            </motion.div>

            <motion.h1
              className="text-balance font-heading text-4xl font-semibold tracking-tight sm:text-5xl lg:text-6xl"
              variants={fadeUp}
            >
              Know your pet,{" "}
              <span className="bg-gradient-to-r from-primary via-emerald-500 to-teal-500 bg-clip-text text-transparent">
                pixel by pixel
              </span>
            </motion.h1>

            <motion.p
              className="mx-auto max-w-xl text-lg leading-relaxed text-muted-foreground lg:mx-0"
              variants={fadeUp}
            >
              Upload a photo of your dog or cat. In under a second you get a ranked,
              confidence-scored prediction — backed by a Grad-CAM heatmap that shows you
              exactly what the model saw.
            </motion.p>

            <motion.div
              className="flex flex-col items-center gap-4 sm:flex-row lg:items-start"
              variants={fadeUp}
            >
              <Link
                href="/identify"
                className="inline-flex h-12 items-center gap-2 rounded-xl bg-primary px-6 text-sm font-medium text-primary-foreground shadow-md transition-all duration-200 hover:-translate-y-0.5 hover:shadow-lg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring active:translate-y-0"
              >
                <Upload className="h-4 w-4" aria-hidden="true" />
                Upload a photo
              </Link>

              <Link
                href="#examples"
                className="inline-flex h-12 items-center gap-2 rounded-xl border bg-background/60 px-6 text-sm font-medium text-foreground backdrop-blur transition-all duration-200 hover:-translate-y-0.5 hover:bg-background focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring"
              >
                <PlayCircle className="h-4 w-4" aria-hidden="true" />
                See it live
              </Link>
            </motion.div>

            <motion.div className="flex items-center gap-3 pt-2" variants={fadeUp}>
              <StatusBadge status={health} />
            </motion.div>
          </div>

          <motion.div
            className="relative flex-1"
            initial={reduceMotion ? false : { opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.7, delay: 0.25 }}
          >
            <div className="relative mx-auto flex aspect-square max-w-sm items-center justify-center">
              <div className="absolute inset-0 rounded-[2rem] bg-gradient-to-br from-primary/15 via-primary/5 to-accent/20" />
              <div className="absolute left-4 top-4 h-28 w-28 rounded-full bg-primary/20 blur-2xl" />
              <div className="absolute bottom-8 right-6 h-20 w-20 rounded-full bg-accent/20 blur-xl" />

              <motion.div className="absolute left-8 top-10" animate={reduceMotion ? undefined : floatAnimation}>
                <div className="glass flex h-20 w-20 items-center justify-center rounded-2xl shadow-sm">
                  <Dog className="h-10 w-10 text-primary" aria-hidden="true" />
                </div>
              </motion.div>

              <motion.div className="absolute right-8 top-10" animate={reduceMotion ? undefined : floatAnimation2}>
                <div className="glass flex h-20 w-20 items-center justify-center rounded-2xl shadow-sm">
                  <Cat className="h-10 w-10 text-accent-foreground" aria-hidden="true" />
                </div>
              </motion.div>

              <motion.div
                className="absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2"
                animate={
                  reduceMotion
                    ? undefined
                    : { scale: [1, 1.12, 1], opacity: [0.7, 1, 0.7] }
                }
                transition={{ duration: 2.5, repeat: Infinity, ease: "easeInOut" }}
              >
                <Sparkles className="h-8 w-8 text-primary" aria-hidden="true" />
              </motion.div>

              <motion.div
                className="absolute bottom-14 left-1/2 -translate-x-1/2"
                animate={reduceMotion ? undefined : floatAnimation}
              >
                <div className="glass flex items-center gap-2 rounded-xl px-4 py-2.5 shadow-sm">
                  <span className="h-2 w-2 rounded-full bg-emerald-500" aria-hidden="true" />
                  <span className="text-xs font-medium">37 breeds · ~553 ms</span>
                </div>
              </motion.div>
            </div>
          </motion.div>
        </motion.div>
      </div>

      {/* Scrolling indicator */}
      <motion.a
        href="#features"
        aria-label="Scroll to features"
        className="absolute bottom-6 left-1/2 hidden -translate-x-1/2 flex-col items-center gap-1.5 text-muted-foreground transition-colors hover:text-foreground md:flex"
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 1.2 }}
      >
        <span className="text-[10px] font-medium uppercase tracking-[0.2em]">Scroll</span>
        <span className="flex h-8 w-5 items-start justify-center rounded-full border border-current p-1">
          <span className="h-1.5 w-1 animate-[scroll-pulse_1.8s_ease-in-out_infinite] rounded-full bg-current" />
        </span>
        <ChevronDown className="h-3.5 w-3.5" aria-hidden />
      </motion.a>
    </section>
  );
}
