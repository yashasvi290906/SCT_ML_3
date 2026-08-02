"use client";

import * as React from "react";
import Link from "next/link";
import { notFound } from "next/navigation";
import { motion } from "framer-motion";
import { ArrowLeft, HeartPulse, Lightbulb, PawPrint } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ErrorState } from "@/components/common/error-state";
import { BreedHero } from "@/components/features/breeds/breed-hero";
import { TraitBar, traitLevel } from "@/components/features/breeds/trait-bars";
import { BreedCard } from "@/components/features/breeds/breed-card";
import { useBreed } from "@/hooks/useBreeds";
import { fadeUp, staggerContainer } from "@/lib/motion";
import { cn } from "@/lib/utils";

const TRAITS: { key: "energy_level" | "trainability" | "exercise_needs" | "grooming_needs"; label: string }[] = [
  { key: "energy_level", label: "Energy level" },
  { key: "trainability", label: "Trainability" },
  { key: "exercise_needs", label: "Exercise needs" },
  { key: "grooming_needs", label: "Grooming needs" },
];

export default function BreedDetailPage({ params }: { params: Promise<{ name: string }> }) {
  const { name } = React.use(params);
  const { data: breed, isLoading, isError, error, refetch } = useBreed(name);

  React.useEffect(() => {
    if (breed) {
      document.title = `${breed.name} — Breed Profile | PetInsight AI`;
    }
  }, [breed]);

  if (isLoading) return null; // covered by the route-level loading.tsx
  if (isError) {
    if ((error as { status?: number })?.status === 404) notFound();
    return <ErrorState error={error} onRetry={() => void refetch()} />;
  }
  if (!breed) return null;

  const truthyFacts = [
    { label: "Apartment friendly", value: breed.apartment_friendly },
    { label: "Good with children", value: breed.good_with_children },
    { label: "Good with other pets", value: breed.good_with_other_pets },
  ].filter((f) => f.value);

  return (
    <div className="content-container flex flex-col gap-10 py-12">
      <Link
        href="/breeds"
        className="inline-flex w-fit items-center gap-1.5 text-sm font-medium text-muted-foreground transition-colors hover:text-foreground"
      >
        <ArrowLeft className="h-4 w-4" aria-hidden /> All breeds
      </Link>

      <BreedHero breed={breed} />

      <motion.div
        variants={staggerContainer}
        initial="hidden"
        animate="visible"
        className="grid gap-6 lg:grid-cols-2"
      >
        <motion.div variants={fadeUp}>
          <Card className="h-full">
            <CardHeader>
              <CardTitle className="text-lg">Trait profile</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              {TRAITS.map((trait) => (
                <TraitBar
                  key={trait.key}
                  label={trait.label}
                  level={traitLevel(breed[trait.key]) ?? 3}
                />
              ))}
              {breed.climate_suitability && (
                <TraitBar label="Climate suitability" level={traitLevel(breed.climate_suitability) ?? 3} />
              )}
              <div className="flex flex-wrap gap-2 pt-2">
                {truthyFacts.map((fact) => (
                  <Badge key={fact.label} variant="success">
                    {fact.label}
                  </Badge>
                ))}
                {breed.coat_type && (
                  <Badge variant="secondary">{breed.coat_type} coat</Badge>
                )}
                {breed.diet && <Badge variant="secondary">Diet: {breed.diet}</Badge>}
              </div>
            </CardContent>
          </Card>
        </motion.div>

        <motion.div variants={fadeUp}>
          <Card className="h-full">
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-lg">
                <HeartPulse className="h-4 w-4 text-primary" aria-hidden /> Health & care
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              {breed.health_issues && (
                <div>
                  <h3 className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                    Health notes
                  </h3>
                  <p className="text-sm leading-relaxed">{breed.health_issues}</p>
                </div>
              )}
              {breed.interesting_facts && (
                <div className={cn("flex gap-2.5 rounded-lg border border-accent/30 bg-accent/10 p-3.5")}>
                  <Lightbulb className="mt-0.5 h-4 w-4 shrink-0 text-accent-foreground" aria-hidden />
                  <p className="text-sm leading-relaxed">{breed.interesting_facts}</p>
                </div>
              )}
            </CardContent>
          </Card>
        </motion.div>
      </motion.div>

      {breed.similar_breeds.length > 0 && (
        <motion.section variants={fadeUp} initial="hidden" animate="visible" aria-labelledby="similar-heading">
          <h2 id="similar-heading" className="mb-5 flex items-center gap-2 font-heading text-xl font-semibold tracking-tight">
            <PawPrint className="h-5 w-5 text-primary" aria-hidden /> Similar breeds
          </h2>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {breed.similar_breeds.map((similar, index) => (
              <BreedCard key={similar} name={similar} species={breed.species} origin="" index={index} />
            ))}
          </div>
        </motion.section>
      )}
    </div>
  );
}
