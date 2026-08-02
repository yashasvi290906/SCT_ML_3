import { memo } from "react";
import type { LucideIcon } from "lucide-react";

type StepCardProps = {
  number: number;
  icon: LucideIcon;
  title: string;
  description: string;
};

function StepCardInner({
  number,
  icon: Icon,
  title,
  description,
}: StepCardProps) {
  return (
    <article className="flex flex-col items-center gap-3 text-center">
      <div className="flex h-12 w-12 items-center justify-center rounded-full bg-pet text-sm font-bold text-pet-foreground">
        {number}
      </div>
      <div className="rounded-lg bg-pet/10 p-2.5 text-pet">
        <Icon className="h-5 w-5" aria-hidden="true" />
      </div>
      <h3 className="text-base font-semibold">{title}</h3>
      <p className="max-w-[20ch] text-sm leading-relaxed text-muted-foreground">
        {description}
      </p>
    </article>
  );
}

export default memo(StepCardInner);
