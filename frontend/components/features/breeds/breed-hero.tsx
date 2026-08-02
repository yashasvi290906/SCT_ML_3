"use client";

import Image from "next/image";
import { motion } from "framer-motion";
import { Globe2, HeartPulse, Ruler, Scale } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { fadeUp, staggerContainer } from "@/lib/motion";
import { breedImage } from "@/constants/breed-images";
import type { BreedDetail } from "@/types";

/** Breed detail hero: designed art panel + headline facts. */
export function BreedHero({ breed }: { breed: BreedDetail }) {
  const facts = [
    { icon: Globe2, label: "Origin", value: breed.origin || breed.country || "—" },
    { icon: Ruler, label: "Height", value: breed.height || "—" },
    { icon: Scale, label: "Weight", value: breed.weight || "—" },
    { icon: HeartPulse, label: "Life span", value: breed.lifespan || "—" },
  ].filter((f) => f.value !== "—");

  const initials = breed.name
    .split(" ")
    .slice(0, 2)
    .map((w) => w[0]?.toUpperCase())
    .join("");

  const image = breedImage(breed.name);

  return (
    <motion.div
      variants={staggerContainer}
      initial="hidden"
      animate="visible"
      className="grid gap-6 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]"
    >
      <motion.div
        variants={fadeUp}
        className="relative flex aspect-[16/10] items-center justify-center overflow-hidden rounded-2xl bg-gradient-to-br from-emerald-600/30 via-emerald-800/15 to-amber-400/20 lg:aspect-auto lg:min-h-72"
      >
        {image ? (
          <Image
            src={image}
            alt={`${breed.name} reference photo`}
            fill
            sizes="(max-width: 1024px) 100vw, 40vw"
            className="object-cover"
            priority
          />
        ) : (
          <motion.span
            initial={{ opacity: 0, scale: 0.9 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ delay: 0.15, duration: 0.5 }}
            aria-hidden
            className="font-heading text-8xl font-semibold tracking-tight text-primary/60"
          >
            {initials}
          </motion.span>
        )}
        <Badge variant="gold" className="absolute left-4 top-4 capitalize">
          {breed.species}
        </Badge>
      </motion.div>

      <motion.div variants={fadeUp} className="flex flex-col justify-center gap-4">
        <div>
          <h1 className="font-heading text-3xl font-semibold tracking-tight text-balance sm:text-5xl">
            {breed.name}
          </h1>
          {breed.country && (
            <p className="mt-2 text-base text-muted-foreground">
              Originating from {breed.country}
            </p>
          )}
        </div>
        {breed.temperament && (
          <p className="max-w-xl text-sm leading-relaxed text-foreground/85 sm:text-base">
            {breed.temperament}
          </p>
        )}
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          {facts.map((fact) => (
            <div key={fact.label} className="rounded-xl border bg-card p-3">
              <fact.icon className="mb-1.5 h-4 w-4 text-primary" aria-hidden />
              <p className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                {fact.label}
              </p>
              <p className="mt-0.5 text-sm font-semibold">{fact.value}</p>
            </div>
          ))}
        </div>
      </motion.div>
    </motion.div>
  );
}
