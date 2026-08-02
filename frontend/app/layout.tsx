import type { Metadata, Viewport } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import { Toaster } from "sonner";
import Navbar from "@/components/layout/Navbar";
import Footer from "@/components/layout/Footer";
import JsonLd from "@/components/common/JsonLd";
import { TooltipProvider } from "@/components/ui/tooltip";
import { AppProviders } from "@/components/providers/app-providers";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-mono",
  subsets: ["latin"],
});

const SITE_URL = "https://petinsight.vercel.app";

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#fafaf7" },
    { media: "(prefers-color-scheme: dark)", color: "#0e1513" },
  ],
};

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: {
    default: "PetInsight AI — AI-Powered Pet Breed Identification",
    template: "%s | PetInsight AI",
  },
  description:
    "Identify dog and cat breeds instantly with AI. Upload a photo, get confidence-scored predictions with explainable Grad-CAM heatmaps, and explore 37 detailed breed profiles.",
  keywords: [
    "pet breed identification",
    "dog breed identifier",
    "cat breed identifier",
    "AI pet recognition",
    "Grad-CAM",
    "explainable AI",
    "pet analytics",
  ],
  authors: [{ name: "PetInsight AI" }],
  creator: "PetInsight AI",
  publisher: "PetInsight AI",
  robots: { index: true, follow: true },
  icons: {
    icon: "/favicon.svg",
    apple: "/favicon.svg",
  },
  manifest: "/manifest.webmanifest",
  openGraph: {
    type: "website",
    locale: "en_US",
    siteName: "PetInsight AI",
    title: "PetInsight AI — AI-Powered Pet Breed Identification",
    description:
      "Identify dog and cat breeds instantly with AI. Confidence-scored predictions, explainable heatmaps and 37 breed profiles.",
    url: SITE_URL,
    images: [
      {
        url: "/og-image.png",
        width: 1200,
        height: 630,
        alt: "PetInsight AI — AI-Powered Pet Breed Identification",
      },
    ],
  },
  twitter: {
    card: "summary_large_image",
    title: "PetInsight AI — AI-Powered Pet Breed Identification",
    description:
      "Identify dog and cat breeds instantly with AI. Confidence-scored predictions, explainable heatmaps and 37 breed profiles.",
    images: ["/og-image.png"],
  },
  appleWebApp: {
    capable: true,
    title: "PetInsight AI",
    statusBarStyle: "black-translucent",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      data-scroll-behavior="smooth"
      suppressHydrationWarning
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
    >
      <head>
        <link rel="preconnect" href="https://res.cloudinary.com" />
        <link rel="dns-prefetch" href="https://res.cloudinary.com" />
      </head>
      <body className="flex min-h-full flex-col">
        <AppProviders>
          <a href="#main-content" className="skip-link">
            Skip to main content
          </a>
          <JsonLd
            data={{
              "@context": "https://schema.org",
              "@type": "WebApplication",
              name: "PetInsight AI",
              url: SITE_URL,
              applicationCategory: "Multimedia",
              operatingSystem: "Web",
              description:
                "AI-powered pet breed identification and exploration platform.",
              offers: {
                "@type": "Offer",
                price: "0",
                priceCurrency: "USD",
              },
              author: {
                "@type": "Organization",
                name: "PetInsight AI",
              },
            }}
          />
          <TooltipProvider delayDuration={200}>
            <Navbar />
            <main id="main-content" className="flex-1" tabIndex={-1}>
              {children}
            </main>
            <Footer />
          </TooltipProvider>
          <Toaster position="top-center" richColors closeButton />
        </AppProviders>
      </body>
    </html>
  );
}
