import { cn } from "@/lib/utils";

interface BrandMarkProps {
  className?: string;
}

/** Combined dog + cat brand mark (mirrors public/favicon.svg). */
export function BrandMark({ className }: BrandMarkProps) {
  return (
    <svg
      viewBox="0 0 64 64"
      aria-hidden="true"
      className={cn("h-8 w-8", className)}
    >
      <defs>
        <linearGradient id="brand-mark-bg" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#34d399" />
          <stop offset="1" stopColor="#15803d" />
        </linearGradient>
      </defs>
      <rect width="64" height="64" rx="14" fill="url(#brand-mark-bg)" />
      {/* Dog: floppy ear + head + snout (left, facing right) */}
      <ellipse cx="15" cy="34" rx="7" ry="11" fill="#ffffff" />
      <circle cx="24" cy="29" r="12.5" fill="#ffffff" />
      <rect x="28" y="26" width="10" height="10" rx="4" fill="#ffffff" />
      <circle cx="26" cy="25.5" r="1.9" fill="#14532d" />
      <circle cx="36.5" cy="30.5" r="1.8" fill="#14532d" />
      {/* Cat: pointed ears + head + snout (right, facing left) */}
      <polygon points="31,18 35,7 42,13" fill="#ffffff" />
      <polygon points="42.5,12 50.5,6 49,18" fill="#ffffff" />
      <polygon points="32.5,15.5 35,10 39,13.5" fill="#15803d" />
      <polygon points="44.5,12.5 48,9 46.5,15" fill="#15803d" />
      <circle cx="40" cy="30" r="11.5" fill="#ffffff" />
      <rect x="26" y="26" width="9" height="9" rx="3.5" fill="#ffffff" />
      <polygon points="27,29.6 30,29.6 28.5,32" fill="#14532d" />
      <circle cx="42.5" cy="26.5" r="1.9" fill="#14532d" />
    </svg>
  );
}
