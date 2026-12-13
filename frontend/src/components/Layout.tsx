import { useEffect, useRef, useState, type CSSProperties, type RefObject } from "react";
import { NavLink, Outlet, useLocation } from "react-router";
import { api } from "../api";
import { applyTheme, storedTheme, useResolvedTheme, type ThemeChoice } from "../lib/theme";
import { useFetch } from "../lib/useFetch";
import { SatSearch } from "./SatSearch";
import { AlertBell } from "./AlertBell";
import { EarthBackdrop } from "./EarthBackdrop";

const NAV = [
  { to: "/overview", label: "Overview", end: true, icon: "M3 12a9 9 0 1 0 18 0a9 9 0 1 0 -18 0M3.6 9h16.8M3.6 15h16.8M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18" },
  { to: "/alerts", label: "Collision Predictions", end: false, icon: "M6 8a6 6 0 1 1 12 0c0 7 3 9 3 9H3s3-2 3-9M10.3 21a1.94 1.94 0 0 0 3.4 0" },
  { to: "/reports", label: "Collision Reports", end: false, icon: "M14 3v4a1 1 0 0 0 1 1h4M17 21H7a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h7l5 5v11a2 2 0 0 1-2 2zM9 13h6M9 17h4" },
  { to: "/satellites", label: "Satellite Inspector", end: false, icon: "M13 7l4-4l4 4l-4 4zM3 17l4-4l4 4l-4 4zM9.5 14.5l5-5M14 17a3 3 0 0 0 3-3M14 21a7 7 0 0 0 7-7" },
  { to: "/evaluation", label: "Model evaluation", end: false, icon: "M9 5H7a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2h-2M9 5a2 2 0 0 0 2 2h2a2 2 0 0 0 2-2M9 5a2 2 0 0 1 2-2h2a2 2 0 0 1 2 2M9 14l2 2l4-4" },
  { to: "/how", label: "How it works", end: false, icon: "M4 20V10M10 20V4M16 20v-7M22 20H2" },
  { to: "/", label: "Intro", end: true, icon: "M5 3l14 9l-14 9z" },
];

function NavIcon({ d }: { d: string }) {
  return (
    <svg className="size-[18px] shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={d} />
    </svg>
  );
}

function NavLinks({ onNavigate }: { onNavigate?: () => void }) {
  const { pathname } = useLocation();
  return (
    <nav aria-label="Main" className="flex flex-col gap-1">
      {NAV.map((n) => (
        <NavLink key={n.to} to={n.to} end={n.end} onClick={onNavigate} className={({ isActive }) => `side-link ${isActive || (n.to === "/satellites" && pathname.startsWith("/satellite/")) ? "active" : ""}`}>
          <NavIcon d={n.icon} />
          {n.label}
        </NavLink>
      ))}
    </nav>
  );
}

function ThemeToggle() {
  const [choice, setChoice] = useState<ThemeChoice>(storedTheme);
  return (
    <label className="theme-toggle flex items-center gap-2 text-xs text-ink-2">
      <span className="sr-only">Colour theme</span>
      <select
        value={choice}
        onChange={(e) => {
          const c = e.target.value as ThemeChoice;
          setChoice(c);
          applyTheme(c);
        }}
        className="pill-select"
      >
        <option value="system">System theme</option>
        <option value="light">Light</option>
        <option value="dark">Dark</option>
      </select>
    </label>
  );
}

function HealthDot() {
  const { data, error } = useFetch(api.health, "health");
  const ok = data?.status === "ok";
  const text = error ? "API unreachable" : !data ? "Connecting…" : ok ? `Model ${data.model_version}` : data.model_error ?? "Degraded";
  const colour = error ? "var(--status-critical)" : ok ? "var(--status-good)" : "var(--status-warning)";
  return (
    <span className="status-pill flex max-w-[22rem] items-center gap-2 truncate text-xs text-ink-2" title={text}>
      <span className="pulse-dot inline-block size-2 shrink-0 rounded-full" style={{ background: colour, color: colour }} aria-hidden="true" />
      <span className="truncate">{text}</span>
    </span>
  );
}

/** Parallax, warp and card-spotlight effects; all write CSS variables or classes directly (no React re-renders). */
function useSpaceMotion(root: RefObject<HTMLDivElement | null>, pathname: string) {
  // pointer + scroll parallax
  useEffect(() => {
    const el = root.current;
    if (!el || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let raf = 0;
    let px = 0, py = 0;
    const flush = () => {
      raf = 0;
      el.style.setProperty("--px", px.toFixed(3));
      el.style.setProperty("--py", py.toFixed(3));
      el.style.setProperty("--sy", String(Math.min(window.scrollY, 1600)));
    };
    const queue = () => { if (!raf) raf = requestAnimationFrame(flush); };
    const onMove = (e: PointerEvent) => {
      if (e.pointerType !== "mouse") return;
      px = (e.clientX / window.innerWidth) * 2 - 1;
      py = (e.clientY / window.innerHeight) * 2 - 1;
      queue();
    };
    window.addEventListener("pointermove", onMove, { passive: true });
    window.addEventListener("scroll", queue, { passive: true });
    queue();
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("scroll", queue);
    };
  }, [root]);

  // a short hyperspace streak on every page change (and on first load)
  useEffect(() => {
    const el = root.current;
    if (!el) return;
    el.classList.remove("warp");
    void el.offsetWidth; // restart the animation
    el.classList.add("warp");
    const t = window.setTimeout(() => el.classList.remove("warp"), 1100);
    return () => window.clearTimeout(t);
  }, [root, pathname]);

  // soft light that follows the cursor over cards
  useEffect(() => {
    let raf = 0;
    let target: HTMLElement | null = null, x = 0, y = 0;
    const onMove = (e: PointerEvent) => {
      const panel = (e.target as Element | null)?.closest?.(".panel") as HTMLElement | null;
      if (!panel) return;
      target = panel;
      x = e.clientX;
      y = e.clientY;
      if (!raf)
        raf = requestAnimationFrame(() => {
          raf = 0;
          if (!target) return;
          const r = target.getBoundingClientRect();
          target.style.setProperty("--mx", `${x - r.left}px`);
          target.style.setProperty("--my", `${y - r.top}px`);
        });
    };
    document.addEventListener("pointermove", onMove, { passive: true });
    return () => {
      cancelAnimationFrame(raf);
      document.removeEventListener("pointermove", onMove);
    };
  }, []);
}

/** Decorative deep space: Milky Way, coloured nebula, drifting and flaring stars, orbit rings, satellites, shooting
 * stars, and the Earth with planets orbiting it. */
function SpaceBackdrop({ pathname }: { pathname: string }) {
  const theme = useResolvedTheme();
  const ref = useRef<HTMLDivElement>(null);
  useSpaceMotion(ref, pathname);
  return (
    <div ref={ref} className="space-backdrop" aria-hidden="true">
      <div className="plx" style={{ "--d": 4, "--ds": 0.02 } as CSSProperties}>
        <div className="milky-way" />
        <div className="nebula" />
        <div className="nebula-color" />
      </div>
      <div className="grid-lines" />
      <div className="plx" style={{ "--d": 6, "--ds": 0.04 } as CSSProperties}>
        <div className="stars s1" />
      </div>
      <div className="plx" style={{ "--d": 12, "--ds": 0.07 } as CSSProperties}>
        <div className="stars s2" />
      </div>
      <div className="plx" style={{ "--d": 20, "--ds": 0.11 } as CSSProperties}>
        <div className="stars s3" />
        {theme === "dark" && (
          <>
            <span className="flare-star f1" />
            <span className="flare-star f2" />
            <span className="flare-star f3" />
            <span className="flare-star f4" />
            <span className="flare-star f5" />
            <span className="meteor m1" />
            <span className="meteor m2" />
            <span className="meteor m3" />
          </>
        )}
      </div>
      <div className="plx" style={{ "--d": 10, "--ds": 0.05 } as CSSProperties}>
        <svg className="orbits" viewBox="0 0 1000 1000" fill="none">
          <defs>
            <linearGradient id="orbit-fade" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0" stopColor="var(--series-1)" stopOpacity="0.9" />
              <stop offset="1" stopColor="var(--accent-2)" stopOpacity="0.2" />
            </linearGradient>
          </defs>
          <ellipse cx="500" cy="500" rx="470" ry="180" stroke="var(--orbit-line)" transform="rotate(-18 500 500)" />
          <ellipse cx="500" cy="500" rx="360" ry="300" stroke="var(--orbit-line)" strokeDasharray="2 10" transform="rotate(25 500 500)" />
          <ellipse cx="500" cy="500" rx="250" ry="90" stroke="var(--orbit-line)" transform="rotate(60 500 500)" />
          <path id="orbit-path" d="M30,500 a470,180 0 1,0 940,0 a470,180 0 1,0 -940,0" transform="rotate(-18 500 500)" stroke="url(#orbit-fade)" strokeOpacity="0.35" />
          <circle r="4" fill="var(--series-1)">
            <animateMotion dur="40s" repeatCount="indefinite" rotate="auto">
              <mpath href="#orbit-path" />
            </animateMotion>
          </circle>
        </svg>
      </div>
      {theme === "dark" ? (
        <div className="plx plx-earth" style={{ "--d": 14, "--ds": -0.12 } as CSSProperties}>
          <EarthBackdrop />
          <span className="sat s-a" />
          <span className="sat s-b" />
          <span className="sat s-c" />
        </div>
      ) : (
        <div className="horizon" />
      )}
      {theme === "dark" && <div className="warp-streaks" />}
      <div className="vignette" />
    </div>
  );
}

function BrandMark() {
  return (
    <svg className="brand-mark size-7" viewBox="0 0 32 32" aria-hidden="true">
      <defs>
        <radialGradient id="brand-planet" cx="0.35" cy="0.35" r="0.75">
          <stop offset="0" stopColor="#9cc2ff" />
          <stop offset="0.55" stopColor="var(--series-1)" />
          <stop offset="1" stopColor="var(--accent-2)" />
        </radialGradient>
      </defs>
      <circle cx="16" cy="16" r="6.5" fill="url(#brand-planet)" />
      <ellipse cx="16" cy="16" rx="14" ry="5.5" fill="none" stroke="var(--ink-2)" strokeWidth="1.6" transform="rotate(-25 16 16)" />
      <circle cx="28" cy="10.5" r="2.6" fill="var(--series-2)" />
    </svg>
  );
}

export function Layout() {
  const { pathname } = useLocation();
  const [menuOpen, setMenuOpen] = useState(false);
  useEffect(() => setMenuOpen(false), [pathname]);
  return (
    <div className="relative min-h-screen">
      <SpaceBackdrop pathname={pathname} />
      {/* left sidebar (desktop) */}
      <aside className="side-nav fixed inset-y-0 left-0 z-30 hidden w-60 flex-col px-3 py-5 md:flex">
        <div className="brand mb-8 flex items-center gap-2.5 px-2">
          <BrandMark />
          <span className="brand-name tracking-[0.14em]">ASTRAVEX</span>
          <span className="ml-auto"><AlertBell placement="side" /></span>
        </div>
        <div className="mb-5 px-1"><SatSearch /></div>
        <NavLinks />
        <div className="mt-auto flex flex-col gap-3 px-1">
          <HealthDot />
          <ThemeToggle />
        </div>
      </aside>
      {/* top bar with a menu drawer (phones and small tablets) */}
      <header className="site-header sticky top-0 z-30 md:hidden">
        <div className="flex items-center gap-3 px-4 py-3">
          <button
            type="button"
            className="menu-button"
            aria-label={menuOpen ? "Close the menu" : "Open the menu"}
            aria-expanded={menuOpen}
            onClick={() => setMenuOpen((o) => !o)}
          >
            <NavIcon d={menuOpen ? "M6 6l12 12M18 6L6 18" : "M4 7h16M4 12h16M4 17h16"} />
          </button>
          <div className="brand flex items-center gap-2.5">
            <BrandMark />
            <span className="brand-name tracking-[0.14em]">ASTRAVEX</span>
          </div>
          <div className="ml-auto w-40"><SatSearch /></div>
          <span><AlertBell placement="top" /></span>
        </div>
      </header>
      {menuOpen && (
        <div className="fixed inset-0 z-40 md:hidden" role="dialog" aria-modal="true" aria-label="Menu">
          <button type="button" className="absolute inset-0 bg-black/50" aria-label="Close the menu" onClick={() => setMenuOpen(false)} />
          <aside className="side-nav relative flex h-full w-64 flex-col px-3 py-5">
            <div className="brand mb-8 flex items-center gap-2.5 px-2">
              <BrandMark />
              <span className="brand-name tracking-[0.14em]">ASTRAVEX</span>
            </div>
            <NavLinks onNavigate={() => setMenuOpen(false)} />
            <div className="mt-auto flex flex-col gap-3 px-1">
              <HealthDot />
              <ThemeToggle />
            </div>
          </aside>
        </div>
      )}
      <div className="md:pl-60">
        <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 sm:py-10">
          <div key={pathname} className="page-enter">
            <Outlet />
          </div>
        </main>
        <footer className="site-footer mx-auto max-w-7xl px-4 pt-6 pb-10 text-xs text-ink-2 sm:px-6">
          Decision support only: recommendations never replace an operator's judgement. Data: ESA Kelvins Collision
          Avoidance Challenge (CC BY 4.0).
        </footer>
      </div>
    </div>
  );
}
