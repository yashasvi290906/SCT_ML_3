import {
  BrainCircuit,
  Camera,
  Gauge,
  Globe2,
  HeartPulse,
  Lock,
  ScanSearch,
  ShieldCheck,
  Sparkles,
  Timer,
  Users,
  Zap,
  type LucideIcon,
} from "lucide-react";

/* ── Feature cards (landing) ────────────────────────────────────── */

export interface FeatureItem {
  icon: LucideIcon;
  title: string;
  description: string;
}

export const FEATURES: FeatureItem[] = [
  {
    icon: Zap,
    title: "Sub-second predictions",
    description:
      "A distillation of ResNet features through a compact classifier answers in tens of milliseconds.",
  },
  {
    icon: ScanSearch,
    title: "Grad-CAM explainability",
    description:
      "Every prediction can be justified with a heatmap showing exactly which parts of the photo the model looked at.",
  },
  {
    icon: Gauge,
    title: "Top-3 ranked answers",
    description:
      "Not sure between two similar breeds? Get a ranked shortlist with calibrated confidence scores.",
  },
  {
    icon: Globe2,
    title: "37 breed profiles",
    description:
      "Origin, temperament, exercise needs and health notes for every supported breed — one click away.",
  },
  {
    icon: ShieldCheck,
    title: "Private by default",
    description:
      "Photos are processed in-memory and never persisted. Prediction history stays on your device.",
  },
  {
    icon: Lock,
    title: "Hardened API",
    description:
      "Rate limiting, request IDs, upload validation and structured errors on every endpoint.",
  },
];

/* ── How it works ───────────────────────────────────────────────── */

export interface StepItem {
  step: string;
  title: string;
  description: string;
  icon: LucideIcon;
}

export const HOW_IT_WORKS: StepItem[] = [
  {
    step: "01",
    title: "Upload a photo",
    description: "Drag, drop or paste a clear photo of your pet — JPEG, PNG or WebP up to 10 MB.",
    icon: Camera,
  },
  {
    step: "02",
    title: "The model looks",
    description:
      "The image is normalised, features are extracted and the classifier scores all 37 breeds.",
    icon: BrainCircuit,
  },
  {
    step: "03",
    title: "Understand the verdict",
    description:
      "See top-3 confidence, a Grad-CAM heatmap and a full breed profile with temperament and care notes.",
    icon: Sparkles,
  },
  {
    step: "04",
    title: "Explore & compare",
    description: "Dive into breed profiles, compare traits side by side, or rerun from your history.",
    icon: Users,
  },
];

/* ── Tech stack ─────────────────────────────────────────────────── */

export interface TechItem {
  name: string;
  category: string;
  description: string;
}

export const TECH_STACK: TechItem[] = [
  { name: "PyTorch", category: "Inference", description: "EfficientNet-B0 backbone with fine-tuned classifier." },
  { name: "FastAPI", category: "Backend", description: "Async REST API with typed schemas and OpenAPI docs." },
  { name: "Next.js 15+", category: "Frontend", description: "App Router, RSC + client islands, edge-ready." },
  { name: "Tailwind CSS", category: "Frontend", description: "Utility-first styling on a semantic token system." },
  { name: "Grad-CAM family", category: "Explainability", description: "Grad-CAM, Grad-CAM++ and HiResCAM heatmaps." },
  { name: "Prometheus", category: "Observability", description: "Request, error and inference latency metrics." },
];

/* ── Model performance ──────────────────────────────────────────── */

export interface MetricItem {
  value: number;
  decimals: number;
  suffix: string;
  label: string;
  detail: string;
}

export const MODEL_PERFORMANCE: MetricItem[] = [
  { value: 95.2, decimals: 1, suffix: "%", label: "Top-1 accuracy", detail: "Best validation accuracy" },
  { value: 37, decimals: 0, suffix: "", label: "Breeds supported", detail: "25 dogs · 12 cats" },
  { value: 553, decimals: 0, suffix: " ms", label: "Average latency", detail: "CPU inference, GPU ready" },
  { value: 5.1, decimals: 1, suffix: "k", label: "Training images", detail: "Oxford-IIIT Pet subset" },
];

export const DATASET_BREAKDOWN = [
  { label: "Dogs", value: 25, color: "var(--chart-1)" },
  { label: "Cats", value: 12, color: "var(--chart-2)" },
];

/* ── FAQ ────────────────────────────────────────────────────────── */

export interface FaqItem {
  question: string;
  answer: string;
}

export const FAQS: FaqItem[] = [
  {
    question: "How accurate is the model?",
    answer:
      "The current model reaches ~95% top-1 accuracy on a held-out validation split across all 37 breeds. Accuracy varies with photo quality — front-facing, well-lit, centred subjects give the best results.",
  },
  {
    question: "Is my photo stored anywhere?",
    answer:
      "No. Photos are processed in memory and discarded after the response is sent. Your prediction history never leaves your device — it lives in your browser's local storage and can be cleared at any time.",
  },
  {
    question: "Which breeds are supported?",
    answer:
      "37 breeds in total — 25 dog breeds and 12 cat breeds, covering popular companions from Pugs and Shiba Inus to Maine Coons and Siamese cats. See the Breed Explorer for the full list.",
  },
  {
    question: "What does the heatmap mean?",
    answer:
      "The Grad-CAM heatmap highlights the image regions that most influenced the prediction. Red-hot areas are the strongest evidence — for example, the ears, muzzle or coat pattern of your pet.",
  },
  {
    question: "Why is the model sometimes unsure?",
    answer:
      "Some breeds look similar (e.g. the American Pit Bull Terrier and Staffordshire Bull Terrier). When confidence is below the recognition threshold the API reports the result as unrecognised and suggests contributing the photo to the dataset instead.",
  },
  {
    question: "Can I contribute new photos?",
    answer:
      "Yes. The contribute page accepts up to five images per breed. Approved contributions feed the next training round, growing both the dataset and the model's coverage.",
  },
];

/* ── Example predictions (landing) ──────────────────────────────── */

export interface ExamplePrediction {
  image: string;
  alt: string;
  breed: string;
  confidence: number;
}

export const EXAMPLE_PREDICTIONS: ExamplePrediction[] = [
  { image: "/examples/beagle.jpg", alt: "Beagle", breed: "Beagle", confidence: 97.4 },
  { image: "/examples/shiba-inu.jpg", alt: "Shiba Inu", breed: "Shiba Inu", confidence: 96.1 },
  { image: "/examples/pug.jpg", alt: "Pug", breed: "Pug", confidence: 95.8 },
  { image: "/examples/chihuahua.jpg", alt: "Chihuahua", breed: "Chihuahua", confidence: 94.6 },
  { image: "/examples/american-bulldog.jpg", alt: "American Bulldog", breed: "American Bulldog", confidence: 93.2 },
  { image: "/examples/samoyed.jpg", alt: "Samoyed", breed: "Samoyed", confidence: 92.7 },
];

/* ── Navigation ─────────────────────────────────────────────────── */

export interface NavLink {
  href: string;
  label: string;
}

export const NAV_LINKS: NavLink[] = [
  { href: "/identify", label: "Identify" },
  { href: "/breeds", label: "Breeds" },
  { href: "/history", label: "History" },
  { href: "/about", label: "About" },
];

export const FOOTER_LINKS: { title: string; links: NavLink[] }[] = [
  {
    title: "Product",
    links: [
      { href: "/identify", label: "Identify a breed" },
      { href: "/breeds", label: "Breed explorer" },
      { href: "/history", label: "Prediction history" },
      { href: "/compare", label: "Compare breeds" },
      { href: "/contribute", label: "Contribute" },
    ],
  },
  {
    title: "Platform",
    links: [
      { href: "/api-status", label: "API status" },
      { href: "/settings", label: "Settings" },
      { href: "/about", label: "About" },
      { href: "/admin", label: "Admin" },
    ],
  },
];

/* ── Misc ───────────────────────────────────────────────────────── */

export const APP_NAME = "PetInsight AI";

export const STATS: { icon: LucideIcon; value: string; label: string }[] = [
  { icon: Camera, value: "7.3k", label: "Dataset images" },
  { icon: Sparkles, value: "37", label: "Breeds supported" },
  { icon: Timer, value: "553ms", label: "Average inference" },
  { icon: HeartPulse, value: "95%", label: "Validation accuracy" },
];
