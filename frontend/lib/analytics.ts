/**
 * Analytics adapter layer.
 *
 * The app talks to a small internal interface (`AnalyticsProvider`). Concrete
 * providers (Google Analytics, PostHog, Microsoft Clarity) are registered
 * lazily — either through `registerAnalyticsProvider` at runtime or through
 * the env-driven defaults below — so swapping tools never touches feature
 * code.
 *
 * All calls are fire-and-forget and never throw.
 */

export type AnalyticsProps = Record<string, unknown>;

export interface AnalyticsProvider {
  readonly name: string;
  /** Called once on the client at boot time. */
  init?: () => void;
  /** Track a named event with optional properties. */
  track?: (event: string, props?: AnalyticsProps) => void;
  /** Track a page view. */
  page?: (path: string, title?: string) => void;
  /** Identify a user (email, id, ...). Optional. */
  identify?: (id: string, traits?: AnalyticsProps) => void;
}

const providers = new Map<string, AnalyticsProvider>();

export function registerAnalyticsProvider(provider: AnalyticsProvider): void {
  providers.set(provider.name, provider);
}

function gtagCall(command: string, ...args: unknown[]): void {
  const w = window as unknown as { dataLayer?: unknown[]; gtag?: (...a: unknown[]) => void };
  if (typeof w.gtag === "function") {
    w.gtag(command, ...args);
    return;
  }
  w.dataLayer = w.dataLayer ?? [];
  w.dataLayer.push([command, ...args]);
}

export function gaProvider(measurementId: string): AnalyticsProvider {
  return {
    name: "google-analytics",
    init() {
      const w = window as unknown as { dataLayer?: unknown[] };
      w.dataLayer = w.dataLayer ?? [];
      const script = document.createElement("script");
      script.async = true;
      script.src = `https://www.googletagmanager.com/gtag/js?id=${measurementId}`;
      document.head.appendChild(script);
      gtagCall("js", new Date());
      gtagCall("config", measurementId);
    },
    track(event, props = {}) {
      gtagCall("event", event, props);
    },
    page(path, title) {
      gtagCall("event", "page_view", { page_path: path, page_title: title });
    },
  };
}

export function clarityProvider(projectId: string): AnalyticsProvider {
  return {
    name: "microsoft-clarity",
    init() {
      const w = window as unknown as Record<string, unknown>;
      w["clarity"] = (...args: unknown[]) => {
        ((w["clarity"] as unknown as { q?: unknown[] }).q ??= []).push(args);
      };
      const script = document.createElement("script");
      script.async = true;
      script.src = `https://www.clarity.ms/tag/${projectId}`;
      document.head.appendChild(script);
    },
    track(event, props = {}) {
      (window as unknown as { clarity?: (a: string, ...b: unknown[]) => void }).clarity?.(
        "event",
        event,
        props,
      );
    },
  };
}

type PostHogGlobal = {
  q: unknown[];
  init: (key: string, options?: Record<string, unknown>) => void;
  capture: (event: string, props?: Record<string, unknown>) => void;
  identify: (id: string, traits?: Record<string, unknown>) => void;
};

export function posthogProvider(projectKey: string): AnalyticsProvider {
  return {
    name: "posthog",
    init() {
      const w = window as unknown as Record<string, unknown>;
      const ph: PostHogGlobal = {
        q: [],
        init: () => undefined,
        capture: () => undefined,
        identify: () => undefined,
      };
      w["posthog"] = ph;
      const script = document.createElement("script");
      script.async = true;
      script.src = `https://us-assets.i.posthog.com/static/array.js`;
      document.head.appendChild(script);
      script.onload = () => {
        try {
          (w["posthog"] as PostHogGlobal).init(projectKey, {
            api_host: process.env.NEXT_PUBLIC_POSTHOG_HOST ?? "https://us.i.posthog.com",
          });
        } catch {
          /* ignore */
        }
      };
    },
    track(event, props = {}) {
      (window as unknown as { posthog?: PostHogGlobal }).posthog?.capture(event, props);
    },
    page(path) {
      (window as unknown as { posthog?: PostHogGlobal }).posthog?.capture("$pageview", { path });
    },
    identify(id, traits = {}) {
      (window as unknown as { posthog?: PostHogGlobal }).posthog?.identify(id, traits);
    },
  };
}

/* ── Singleton ──────────────────────────────────────────────────── */

class Analytics {
  private ready = false;

  /** Boot providers once, based on NEXT_PUBLIC_* flags (or explicit registration). */
  init(): void {
    if (this.ready || typeof window === "undefined") return;
    this.ready = true;
    const gaId = process.env.NEXT_PUBLIC_GA_MEASUREMENT_ID;
    const clarityId = process.env.NEXT_PUBLIC_CLARITY_PROJECT_ID;
    const posthogKey = process.env.NEXT_PUBLIC_POSTHOG_KEY;
    if (gaId && !providers.has("google-analytics")) {
      providers.set("google-analytics", gaProvider(gaId));
    }
    if (clarityId && !providers.has("microsoft-clarity")) {
      providers.set("microsoft-clarity", clarityProvider(clarityId));
    }
    if (posthogKey && !providers.has("posthog")) {
      providers.set("posthog", posthogProvider(posthogKey));
    }
    for (const provider of providers.values()) {
      try {
        provider.init?.();
      } catch {
        /* analytics must never break the app */
      }
    }
  }

  track(event: string, props?: AnalyticsProps): void {
    for (const provider of providers.values()) {
      try {
        provider.track?.(event, props);
      } catch {
        /* ignore */
      }
    }
  }

  page(path: string, title?: string): void {
    for (const provider of providers.values()) {
      try {
        provider.page?.(path, title);
      } catch {
        /* ignore */
      }
    }
  }
}

export const analytics = new Analytics();
