"use client";

import { ThemeProvider } from "@/components/providers/theme-provider";
import { QueryProvider } from "@/components/providers/query-provider";
import { SettingsProvider } from "@/hooks/useSettings";
import { HistoryProvider } from "@/hooks/useHistory";

/** Application-wide provider composition (theme → settings → history → queries). */
export function AppProviders({ children }: { children: React.ReactNode }) {
  return (
    <ThemeProvider attribute="class" defaultTheme="system" enableSystem disableTransitionOnChange>
      <SettingsProvider>
        <HistoryProvider>
          <QueryProvider>{children}</QueryProvider>
        </HistoryProvider>
      </SettingsProvider>
    </ThemeProvider>
  );
}
