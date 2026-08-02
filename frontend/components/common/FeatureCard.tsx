import { memo } from "react";
import type { LucideIcon } from "lucide-react";

type FeatureCardProps = {
  icon: LucideIcon;
  title: string;
  description: string;
};

function FeatureCardInner({
  icon: Icon,
  title,
  description,
}: FeatureCardProps) {
  return (
    <article className="group flex flex-col items-start gap-3 rounded-xl border bg-card p-6 text-card-foreground shadow-sm transition-all duration-200 hover:-translate-y-1 hover:shadow-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
      <div className="rounded-lg bg-pet/10 p-2.5 text-pet transition-colors duration-200 group-hover:bg-pet group-hover:text-pet-foreground">
        <Icon className="h-5 w-5" aria-hidden="true" />
      </div>
      <h3 className="text-base font-semibold">{title}</h3>
      <p className="text-sm leading-relaxed text-muted-foreground">
        {description}
      </p>
    </article>
  );
}

export default memo(FeatureCardInner);
