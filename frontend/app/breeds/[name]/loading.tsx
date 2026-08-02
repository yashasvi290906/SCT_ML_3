import { Skeleton } from "@/components/ui/skeleton";

export default function BreedDetailLoading() {
  return (
    <div className="content-container flex flex-col gap-10 py-12">
      <Skeleton className="h-4 w-24" />
      <div className="grid gap-6 lg:grid-cols-[2fr_3fr]">
        <Skeleton className="aspect-[16/10] rounded-2xl" />
        <div className="space-y-4">
          <Skeleton className="h-10 w-2/3" />
          <Skeleton className="h-4 w-1/2" />
          <Skeleton className="h-24 w-full" />
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {Array.from({ length: 4 }).map((_, i) => (
              <Skeleton key={i} className="h-24 rounded-xl" />
            ))}
          </div>
        </div>
      </div>
      <div className="grid gap-6 lg:grid-cols-2">
        <Skeleton className="h-64 rounded-xl" />
        <Skeleton className="h-64 rounded-xl" />
      </div>
    </div>
  );
}
