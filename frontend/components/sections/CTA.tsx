"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { Search, ArrowRight } from "lucide-react";

export default function CTA() {
  return (
    <section className="border-t">
      <div className="content-container py-16 sm:py-20">
        <motion.div
          className="relative overflow-hidden rounded-2xl border bg-gradient-to-br from-pet/10 via-pet/5 to-accent/10 px-6 py-14 text-center shadow-sm sm:px-12 sm:py-20"
          initial={{ opacity: 0, y: 24 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, margin: "-80px" }}
          transition={{ duration: 0.6 }}
        >
          <h2 className="text-3xl font-bold tracking-tight sm:text-4xl">
            Ready to Discover Your Pet?
          </h2>
          <p className="mx-auto mt-3 max-w-lg text-muted-foreground">
            Upload an image and explore detailed information about your pet&apos;s
            breed in seconds.
          </p>
          <div className="mt-8 flex flex-col items-center justify-center gap-4 sm:flex-row">
            <Link
              href="/identify"
              className="inline-flex items-center gap-2 rounded-lg bg-primary px-6 py-3 text-sm font-medium text-primary-foreground shadow-sm transition-all duration-200 hover:scale-105 hover:shadow-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring active:scale-100"
            >
              <Search className="h-4 w-4" aria-hidden="true" />
              Identify Now
            </Link>
            <Link
              href="/breeds"
              className="inline-flex items-center gap-2 rounded-lg border bg-background px-6 py-3 text-sm font-medium text-foreground transition-all duration-200 hover:scale-105 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring active:scale-100"
            >
              Browse Breeds
              <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </Link>
          </div>
        </motion.div>
      </div>
    </section>
  );
}
