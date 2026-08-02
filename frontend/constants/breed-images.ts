/* Auto-generated from backend/datasets/raw (Oxford-IIIT Pet subset).
   One representative photo per breed, cover-cropped to 16:10.
   Breeds without dataset photos fall back to the monogram placeholder. */

const BREED_IMAGE_SLUGS = new Set<string>([
  "abyssinian-cat",
  "american-bulldog",
  "american-pit-bull-terrier",
  "basset-hound",
  "beagle",
  "bengal-cat",
  "birman-cat",
  "boxer",
  "british-shorthair-cat",
  "chihuahua",
  "english-cocker-spaniel",
  "english-setter",
  "egyptian-mau-cat",
  "havanese",
  "japanese-chin",
  "keeshond",
  "maine-coon-cat",
  "miniature-pinscher",
  "newfoundland",
  "persian-cat",
  "pomeranian",
  "pug",
  "ragdoll-cat",
  "russian-blue-cat",
  "saint-bernard",
  "samoyed",
  "scottish-terrier",
  "shiba-inu",
  "siamese-cat",
  "sphynx-cat",
  "staffordshire-bull-terrier",
  "soft-coated-wheaten-terrier",
  "yorkshire-terrier",
]);

function slugify(name: string): string {
  return name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

/** Public path to a breed photo, or null when the breed has no dataset image. */
export function breedImage(name: string): string | null {
  const slug = slugify(name);
  return BREED_IMAGE_SLUGS.has(slug) ? `/breeds/${slug}.jpg` : null;
}
