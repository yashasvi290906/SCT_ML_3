import type { ExplainColormap, ExplainMethod } from "@/types/v1";

export const EXPLAIN_METHODS: { value: ExplainMethod; label: string; blurb: string }[] = [
  {
    value: "gradcam",
    label: "Grad-CAM",
    blurb: "Class-discriminative localisation via gradient-weighted activations.",
  },
  {
    value: "gradcam++",
    label: "Grad-CAM++",
    blurb: "Improved weighting for multiple-object images and localised regions.",
  },
  {
    value: "hirescam",
    label: "HiResCAM",
    blurb: "Element-wise weighting that preserves fine activation detail.",
  },
];

export const COLORMAPS: { value: ExplainColormap; label: string; swatch: string }[] = [
  { value: "jet", label: "Jet", swatch: "linear-gradient(90deg,#0000b3,#00e5ff,#ffe600,#ff3b00)" },
  { value: "inferno", label: "Inferno", swatch: "linear-gradient(90deg,#000004,#420a68,#a1294f,#f98e09,#fcffa4)" },
  { value: "viridis", label: "Viridis", swatch: "linear-gradient(90deg,#440154,#3b528b,#21918c,#5ec962,#fde725)" },
  { value: "magma", label: "Magma", swatch: "linear-gradient(90deg,#000004,#2c115f,#721f81,#bc375e,#f9765c,#fcfdbf)" },
];
