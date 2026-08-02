"use client";

import Link from "next/link";
import Image from "next/image";
import { motion } from "framer-motion";
import { ArrowUpRight } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { fadeUp } from "@/lib/motion";
import { breedImage } from "@/constants/breed-images";
import { cn } from "@/lib/utils";

interface BreedCardProps {
  name: string;
  species: string;
  origin: string;
  index?: number;
}

function initials(name: string): string {
  return name
    .split(" ")
    .filter(Boolean)
    .slice(0, 2)
    .map((w) => w[0]?.toUpperCase())
    .join("");
}

const GRADIENTS = [
  "from-emerald-500/25 via-emerald-700/10 to-transparent",
  "from-teal-500/25 via-emerald-800/10 to-transparent",
  "from-amber-400/25 via-emerald-700/10 to-transparent",
  "from-emerald-600/30 via-teal-700/10 to-transparent",
];

/** Breed grid card: dataset photo (or monogram fallback) + name + origin. */
export function BreedCard({ name, species, origin, index = 0 }: BreedCardProps) {
  const gradient = GRADIENTS[index % GRADIENTS.length];
  const image = breedImage(name);

  return (
    <motion.div variants={fadeUp} initial="hidden" animate="visible" className="group">
      <Link
        href={`/breeds/${name}`}
        className="flex h-full flex-col overflow-hidden rounded-xl border bg-card transition-all duration-200 hover:-translate-y-0.5 hover:border-primary/40 hover:shadow-md focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring"
        aria-label={`Open ${name} breed profile`}
      >
        <div
          className={cn(
            "relative flex aspect-[16/10] items-center justify-center overflow-hidden bg-gradient-to-br",
            gradient,
          )}
        >
          {image ? (
            <Image
              src={image}
              alt={`${name} reference photo`}
              fill
              sizes="(max-width: 768px) 50vw, 33vw"
              className="object-cover transition-transform duration-300 group-hover:scale-110"
            />
          ) : (
            <span
              aria-hidden
              className="font-heading text-6xl font-semibold tracking-tight text-primary/55 transition-transform duration-300 group-hover:scale-110"
            >
              {initials(name)}
            </span>
          )}
          <Badge
            variant="secondary"
            className="absolute left-3 top-3 bg-background/70 capitalize backdrop-blur"
          >
            {species}
          </Badge>
          <ArrowUpRight
            className="absolute right-3 top-3 h-4 w-4 text-muted-foreground opacity-0 transition-opacity group-hover:opacity-100"
            aria-hidden
          />
        </div>
        <div className="flex flex-1 flex-col p-4">
          <h3 className="font-heading text-base font-semibold tracking-tight">{name}</h3>
          <p className="mt-0.5 text-xs text-muted-foreground">{origin || "Origin unknown"}</p>
        </div>
      </Link>
    </motion.div>
  );
}
