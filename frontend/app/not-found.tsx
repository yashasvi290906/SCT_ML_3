"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { PawPrint } from "lucide-react";
import { Button } from "@/components/ui/button";
import { fadeUp, staggerContainer } from "@/lib/motion";

export default function NotFound() {
  return (
    <div className="content-container flex flex-col items-center py-24 text-center">
      <motion.div
        variants={staggerContainer}
        initial="hidden"
        animate="visible"
        className="flex flex-col items-center"
      >
        <motion.div
          variants={fadeUp}
          className="mb-6 flex h-20 w-20 items-center justify-center rounded-3xl bg-primary/10 text-primary"
        >
          <PawPrint className="h-10 w-10" aria-hidden />
        </motion.div>
        <motion.p variants={fadeUp} className="text-xs font-semibold uppercase tracking-[0.2em] text-primary">
          404
        </motion.p>
        <motion.h1
          variants={fadeUp}
          className="mt-2 font-heading text-4xl font-semibold tracking-tight text-balance sm:text-5xl"
        >
          This page wandered off
        </motion.h1>
        <motion.p variants={fadeUp} className="mt-4 max-w-md text-base text-muted-foreground">
          The page you are looking for does not exist — it may have been renamed, or the URL
          contains a typo.
        </motion.p>
        <motion.div variants={fadeUp} className="mt-8 flex flex-wrap justify-center gap-3">
          <Button asChild>
            <Link href="/">Back home</Link>
          </Button>
          <Button asChild variant="outline">
            <Link href="/identify">Identify a breed</Link>
          </Button>
        </motion.div>
      </motion.div>
    </div>
  );
}
