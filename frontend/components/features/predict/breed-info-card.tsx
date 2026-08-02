"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import {
  Globe2,
  HeartPulse,
  Ruler,
  Scale,
  Activity,
  Scissors,
  Baby,
  PawPrint,
  Lightbulb,
  ArrowRight,
} from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { fadeUp } from "@/lib/motion";
import type { BreedDetail } from "@/types";

const TRUE_ITEMS = [
  { label: "Apartment friendly", key: "apartment_friendly" as const },
  { label: "Good with children", key: "good_with_children" as const },
  { label: "Good with other pets", key: "good_with_other_pets" as const },
];

/** Structured breed profile shown with a recognised prediction. */
export function BreedInfoCard({ breed, variant = "full" }: { breed: BreedDetail; variant?: "full" | "compact" }) {
  const facts = [
    { icon: Globe2, label: "Origin", value: breed.origin || breed.country },
    { icon: Ruler, label: "Height", value: breed.height },
    { icon: Scale, label: "Weight", value: breed.weight },
    { icon: HeartPulse, label: "Life span", value: breed.lifespan },
    { icon: Activity, label: "Energy level", value: breed.energy_level },
    { icon: Activity, label: "Exercise needs", value: breed.exercise_needs },
    { icon: Scissors, label: "Grooming", value: breed.grooming_needs },
  ].filter((f) => f.value);

  return (
    <motion.div variants={fadeUp} initial="hidden" animate="visible">
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <CardTitle className="text-xl">{breed.name}</CardTitle>
              <CardDescription className="mt-1">
                {breed.species === "dog" ? "Dog breed" : "Cat breed"} ·{" "}
                {breed.country || breed.origin || "Origin unknown"}
              </CardDescription>
            </div>
            {variant === "full" && (
              <Badge variant="gold" className="capitalize">
                {breed.temperament?.split(",")[0]?.trim() || "Friendly"}
              </Badge>
            )}
          </div>
        </CardHeader>
        <CardContent className="space-y-5">
          {variant === "full" && breed.temperament && (
            <div>
              <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Temperament
              </h4>
              <p className="text-sm leading-relaxed text-foreground/90">{breed.temperament}</p>
            </div>
          )}

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {facts.map((fact) => (
              <div key={fact.label} className="flex items-center gap-3 rounded-lg border bg-muted/30 p-3">
                <fact.icon className="h-4 w-4 shrink-0 text-primary" aria-hidden />
                <div className="min-w-0">
                  <p className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                    {fact.label}
                  </p>
                  <p className="truncate text-sm font-medium">{fact.value}</p>
                </div>
              </div>
            ))}
          </div>

          {variant === "full" && (
            <>
              <div className="flex flex-wrap gap-2">
                {TRUE_ITEMS.filter((item) => breed[item.key]).map((item) => (
                  <Badge key={item.key} variant="success">
                    <Baby className="mr-1 h-3 w-3" aria-hidden />
                    {item.label}
                  </Badge>
                ))}
              </div>

              {breed.health_issues && (
                <div>
                  <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                    Health notes
                  </h4>
                  <p className="text-sm leading-relaxed text-foreground/90">{breed.health_issues}</p>
                </div>
              )}

              {breed.interesting_facts && (
                <div className="flex gap-2.5 rounded-lg border border-accent/30 bg-accent/10 p-3.5">
                  <Lightbulb className="mt-0.5 h-4 w-4 shrink-0 text-accent-foreground" aria-hidden />
                  <p className="text-sm leading-relaxed">{breed.interesting_facts}</p>
                </div>
              )}

              {breed.similar_breeds.length > 0 && (
                <div className="flex flex-wrap items-center gap-2">
                  <PawPrint className="h-4 w-4 text-muted-foreground" aria-hidden />
                  <span className="text-xs font-medium text-muted-foreground">Similar breeds:</span>
                  {breed.similar_breeds.map((similar) => (
                    <Link
                      key={similar}
                      href={`/breeds/${similar}`}
                      className="inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-medium transition-colors hover:border-primary hover:text-primary"
                    >
                      {similar}
                    </Link>
                  ))}
                  <Link
                    href={`/breeds/${breed.name}`}
                    className="ml-auto inline-flex items-center gap-1 text-xs font-semibold text-primary hover:underline"
                  >
                    Full profile <ArrowRight className="h-3 w-3" aria-hidden />
                  </Link>
                </div>
              )}
            </>
          )}
        </CardContent>
      </Card>
    </motion.div>
  );
}
