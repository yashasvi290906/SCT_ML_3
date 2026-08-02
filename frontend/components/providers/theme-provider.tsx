"use client";

import * as React from "react";
import { useServerInsertedHTML } from "next/navigation";

export type Theme = "light" | "dark" | "system";
export type ResolvedTheme = "light" | "dark";

const STORAGE_KEY = "theme";

const VALID_THEMES: readonly Theme[] = ["light", "dark", "system"];

/**
 * Anti-FOUC script: sets the theme class on <html> before React hydrates.
 * Injected via useServerInsertedHTML so it lives outside the React tree
 * (React 19 warns about <script> tags rendered inside components).
 */
const THEME_SCRIPT = `(function(){try{var t=localStorage.getItem("theme")||"system";var d=t==="system"?(window.matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light"):t;document.documentElement.classList.toggle("dark",d==="dark")}catch(e){}})();`;

interface ThemeContextValue {
  theme: Theme;
  setTheme: (theme: Theme) => void;
  resolvedTheme: ResolvedTheme | undefined;
  systemTheme: ResolvedTheme;
}

const ThemeContext = React.createContext<ThemeContextValue | null>(null);

function readStoredTheme(): Theme | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (VALID_THEMES.includes(raw as Theme)) return raw as Theme;
  } catch {
    /* storage may be unavailable */
  }
  return null;
}

function systemPref(): ResolvedTheme {
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function applyTheme(theme: Theme) {
  const root = document.documentElement;
  root.classList.toggle("dark", (theme === "system" ? systemPref() : theme) === "dark");
}

interface ThemeProviderProps {
  children: React.ReactNode;
  /** Supported for next-themes API compatibility (class-only). */
  attribute?: string;
  defaultTheme?: Theme;
  enableSystem?: boolean;
  disableTransitionOnChange?: boolean;
}

/** Light / dark / system theme provider (drop-in next-themes replacement). */
export function ThemeProvider({
  children,
  defaultTheme = "system",
  disableTransitionOnChange = false,
}: ThemeProviderProps) {
  const [theme, setThemeState] = React.useState<Theme>(defaultTheme);
  const [mounted, setMounted] = React.useState(false);
  const [systemTheme, setSystemTheme] = React.useState<ResolvedTheme>("light");

  useServerInsertedHTML(() => (
    <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
  ));

  React.useEffect(() => {
    const initial = readStoredTheme() ?? defaultTheme;
    // Hydrate persisted theme after mount so server/client HTML match.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setThemeState(initial);
    setSystemTheme(systemPref());
    setMounted(true);
    applyTheme(initial);

    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onMqChange = () => setSystemTheme(systemPref());
    const onStorage = (event: StorageEvent) => {
      if (event.key === STORAGE_KEY && VALID_THEMES.includes(event.newValue as Theme)) {
        setThemeState(event.newValue as Theme);
        applyTheme(event.newValue as Theme);
      }
    };
    mq.addEventListener("change", onMqChange);
    window.addEventListener("storage", onStorage);
    return () => {
      mq.removeEventListener("change", onMqChange);
      window.removeEventListener("storage", onStorage);
    };
  }, [defaultTheme]);

  const setTheme = React.useCallback(
    (next: Theme) => {
      setThemeState(next);
      applyTheme(next);
      try {
        window.localStorage.setItem(STORAGE_KEY, next);
      } catch {
        /* storage may be unavailable */
      }
      if (disableTransitionOnChange) {
        const style = document.createElement("style");
        style.textContent = "*{transition:none!important}";
        document.head.appendChild(style);
        requestAnimationFrame(() => style.remove());
      }
    },
    [disableTransitionOnChange],
  );

  const value = React.useMemo<ThemeContextValue>(
    () => ({
      theme,
      setTheme,
      resolvedTheme: mounted ? (theme === "system" ? systemTheme : theme) : undefined,
      systemTheme,
    }),
    [theme, setTheme, mounted, systemTheme],
  );

  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
}

export function useTheme(): ThemeContextValue {
  const ctx = React.useContext(ThemeContext);
  if (!ctx) throw new Error("useTheme must be used within <ThemeProvider>");
  return ctx;
}
