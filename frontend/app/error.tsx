"use client";

import { motion } from "framer-motion";
import Link from "next/link";
import { AlertTriangle, RotateCcw, Home } from "lucide-react";
import { Button } from "@/components/ui/button";
import { scaleIn } from "@/lib/motion";

export default function ErrorPage({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <div className="content-container flex flex-col items-center py-24 text-center">
      <motion.div
        variants={scaleIn}
        initial="hidden"
        animate="visible"
        className="flex flex-col items-center"
      >
        <div className="mb-6 flex h-20 w-20 items-center justify-center rounded-3xl bg-destructive/10 text-destructive">
          <AlertTriangle className="h-10 w-10" aria-hidden />
        </div>
        <h1 className="font-heading text-3xl font-semibold tracking-tight sm:text-4xl">
          Something went wrong
        </h1>
        <p className="mt-3 max-w-md text-base text-muted-foreground">
          An unexpected error interrupted this page. You can retry — if it keeps happening, the
          backend may be unavailable.
        </p>
        <p className="mt-2 max-w-md break-all font-mono text-xs text-muted-foreground" aria-hidden>
          {error.digest ?? error.message}
        </p>
        <div className="mt-8 flex flex-wrap justify-center gap-3">
          <Button onClick={reset}>
            <RotateCcw className="mr-1" aria-hidden /> Try again
          </Button>
          <Button asChild variant="outline">
            <Link href="/">
              <Home className="mr-1" aria-hidden /> Back home
            </Link>
          </Button>
        </div>
      </motion.div>
    </div>
  );
}
