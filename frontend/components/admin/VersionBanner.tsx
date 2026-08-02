import { memo } from "react";
import type { DatasetVersionInfo } from "@/services/endpoints/dataset.service";

function VersionBannerInner({ info }: { info: DatasetVersionInfo | null }) {
  if (!info || info.version_number === "0.0.0") return null;

  return (
    <div className="mb-6 rounded-lg border bg-card px-4 py-3">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-1 text-sm">
        <span className="font-medium text-pet">v{info.version_number}</span>
        <span className="text-muted-foreground">
          {info.total_images.toLocaleString()} images
        </span>
        <span className="text-muted-foreground">
          {info.total_breeds} breeds
        </span>
        {info.added_images > 0 && (
          <span className="text-xs text-muted-foreground">
            (+{info.added_images} images in this version)
          </span>
        )}
        {info.added_breeds.length > 0 && (
          <span className="text-xs text-muted-foreground">
            New: {info.added_breeds.join(", ")}
          </span>
        )}
      </div>
    </div>
  );
}

export const VersionBanner = memo(VersionBannerInner);
