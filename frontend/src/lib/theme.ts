import { useEffect, useState } from "react";

export type ThemeChoice = "system" | "light" | "dark";
const STORAGE = "sw5-theme";

/** The viewer's saved choice; the deep-space (dark) look is the default until they pick another. */
export function storedTheme(): ThemeChoice {
  const t = localStorage.getItem(STORAGE);
  return t === "light" || t === "dark" || t === "system" ? t : "dark";
}

export function applyTheme(choice: ThemeChoice): void {
  if (choice === "system") {
    delete document.documentElement.dataset.theme;
    localStorage.setItem(STORAGE, "system");
  } else {
    document.documentElement.dataset.theme = choice;
    localStorage.setItem(STORAGE, choice);
  }
  window.dispatchEvent(new Event("sw5-theme"));
}

/** The effective mode, re-evaluated when the viewer's choice or the OS setting changes. */
export function useResolvedTheme(): "light" | "dark" {
  const resolve = () => {
    const t = document.documentElement.dataset.theme;
    if (t === "light" || t === "dark") return t;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  };
  const [mode, setMode] = useState<"light" | "dark">(resolve);
  useEffect(() => {
    const update = () => setMode(resolve());
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    mq.addEventListener("change", update);
    window.addEventListener("sw5-theme", update);
    return () => {
      mq.removeEventListener("change", update);
      window.removeEventListener("sw5-theme", update);
    };
  }, []);
  return mode;
}

/** Current value of a CSS custom property on <html> (colours for Plotly, which cannot read CSS variables). */
export function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}
