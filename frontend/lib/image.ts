export interface ImageValidationResult {
  ok: boolean;
  error?: string;
  dataUrl?: string;
  width?: number;
  height?: number;
  sizeMb?: number;
}

export const ACCEPTED_IMAGE_TYPES = ["image/jpeg", "image/png", "image/webp"];
export const ACCEPTED_EXTENSIONS = ["jpg", "jpeg", "png", "webp"];

/** Decode a File into a base64 data URL (used for preview + base64 upload). */
export function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error("Could not read the image file."));
    reader.readAsDataURL(file);
  });
}

/** Load image dimensions from a data URL. */
export function getImageDimensions(dataUrl: string): Promise<{ width: number; height: number }> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve({ width: img.naturalWidth, height: img.naturalHeight });
    img.onerror = () => reject(new Error("Could not decode the image."));
    img.src = dataUrl;
  });
}

/**
 * Validate an uploaded image: type, size, and decodability.
 * Client-side checks mirror the backend rules (JPEG/PNG/WebP, 10 MB cap,
 * minimum dimension of 50px) so failures surface before the request.
 */
export async function validateImageFile(
  file: File,
  maxSizeMb = 10,
  minDimension = 50,
): Promise<ImageValidationResult> {
  if (!ACCEPTED_IMAGE_TYPES.includes(file.type)) {
    return { ok: false, error: "Unsupported image type. Upload a JPEG, PNG or WebP." };
  }
  const sizeMb = file.size / (1024 * 1024);
  if (sizeMb > maxSizeMb) {
    return { ok: false, error: `Image is ${sizeMb.toFixed(1)} MB. Maximum allowed is ${maxSizeMb} MB.` };
  }
  if (sizeMb === 0) {
    return { ok: false, error: "The file appears to be empty or corrupted." };
  }
  try {
    const dataUrl = await fileToDataUrl(file);
    const { width, height } = await getImageDimensions(dataUrl);
    if (width < minDimension || height < minDimension) {
      return {
        ok: false,
        error: `Image is ${width}×${height}px. Minimum supported size is ${minDimension}px per side.`,
      };
    }
    return { ok: true, dataUrl, width, height, sizeMb };
  } catch {
    return { ok: false, error: "This file could not be decoded as an image. It may be corrupted." };
  }
}

/** Read pasted clipboard items and extract the first image file, if any. */
export function imageFileFromClipboard(event: ClipboardEvent): File | null {
  const items = Array.from(event.clipboardData?.items ?? []);
  const item = items.find((i) => i.type.startsWith("image/"));
  const file = item?.getAsFile();
  return file ?? null;
}

/** Prefix a raw base64 payload with a data URL header when missing. */
export function ensureDataUrl(base64: string, mime = "image/png"): string {
  if (base64.startsWith("data:")) return base64;
  return `data:${mime};base64,${base64}`;
}

/**
 * Downscale an image to fit within `maxDim` and return a JPEG data URL.
 * Used to keep localStorage history thumbnails small.
 */
export function downscaleImage(
  source: File | string,
  maxDim = 320,
  quality = 0.8,
): Promise<string> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    let objectUrl: string | null = null;

    img.onload = () => {
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      try {
        const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
        const canvas = document.createElement("canvas");
        canvas.width = Math.max(1, Math.round(img.width * scale));
        canvas.height = Math.max(1, Math.round(img.height * scale));
        const ctx = canvas.getContext("2d");
        if (!ctx) throw new Error("Canvas is not supported.");
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        resolve(canvas.toDataURL("image/jpeg", quality));
      } catch (error) {
        reject(error instanceof Error ? error : new Error("Could not process the image."));
      }
    };

    img.onerror = () => {
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      reject(new Error("Could not decode the image."));
    };

    if (typeof source === "string") {
      img.src = source;
    } else {
      objectUrl = URL.createObjectURL(source);
      img.src = objectUrl;
    }
  });
}
