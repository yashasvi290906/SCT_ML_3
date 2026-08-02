"use client";

import { Database, Image as ImageIcon, Percent, Shapes } from "lucide-react";
import StatCard from "@/components/common/StatCard";
import { STATS } from "@/constants/stats";

const icons = [Database, ImageIcon, Percent, Shapes];

export default function Stats() {
  return (
    <section className="border-t border-b bg-muted/50">
      <div className="content-container py-16 sm:py-20">
        <div className="grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
          {STATS.map((stat, index) => (
            <StatCard
              key={stat.label}
              icon={icons[index]}
              value={stat.value}
              label={stat.label}
              suffix={stat.suffix}
            />
          ))}
        </div>
      </div>
    </section>
  );
}
