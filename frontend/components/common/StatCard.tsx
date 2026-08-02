"use client";

import { useEffect, useRef, useState } from "react";
import { useInView } from "framer-motion";
import type { LucideIcon } from "lucide-react";

type StatCardProps = {
  icon: LucideIcon;
  value: number;
  label: string;
  suffix?: string;
};

function AnimatedNumber({ value }: { value: number }) {
  const [display, setDisplay] = useState(0);
  const ref = useRef<HTMLSpanElement>(null);
  const inView = useInView(ref, { once: true });

  useEffect(() => {
    if (!inView) return;
    const duration = 2000;
    const start = performance.now();
    let raf: number;

    function update(now: number) {
      const elapsed = now - start;
      const progress = Math.min(elapsed / duration, 1);
      const eased = 1 - (1 - progress) * (1 - progress);
      setDisplay(Math.round(eased * value));
      if (progress < 1) raf = requestAnimationFrame(update);
    }

    raf = requestAnimationFrame(update);
    return () => cancelAnimationFrame(raf);
  }, [inView, value]);

  return (
    <span ref={ref} className="tabular-nums">
      {display.toLocaleString()}
    </span>
  );
}

export default function StatCard({
  icon: Icon,
  value,
  label,
  suffix = "",
}: StatCardProps) {
  return (
    <article className="flex flex-col items-center gap-2 rounded-xl border bg-card p-8 text-center text-card-foreground shadow-sm">
      <div className="rounded-lg bg-pet/10 p-2.5 text-pet">
        <Icon className="h-5 w-5" aria-hidden="true" />
      </div>
      <p className="text-4xl font-bold tracking-tight sm:text-5xl">
        <AnimatedNumber value={value} />
        <span className="text-pet">{suffix}</span>
      </p>
      <p className="text-sm text-muted-foreground">{label}</p>
    </article>
  );
}
