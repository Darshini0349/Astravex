// Shared state between the HTML story (scroll, HUD) and the 3-D scene, without React re-renders per frame.
export const CHAPTERS = ["Deep space", "Earth", "Debris cloud", "Near miss", "ASTRAVEX steps in", "Results", "How it works", "Launch"];

export const story = {
  progress: 0, // 0 … CHAPTERS.length - 1, continuous, from the page scroll
  mouseX: 0, // -1 … 1
  mouseY: 0,
  revealAt: -1, // seconds (scene clock) when the debris cloud started to materialise
  quality: "high" as "high" | "low",
  fps: 0,
  fpsByChapter: {} as Record<number, number[]>,
  warp: 0, // 0 … 1 star-streak at launch
};

type Fn = () => void;
const subs = new Set<Fn>();
export const onQuality = (f: Fn) => (subs.add(f), () => void subs.delete(f));
export function setQuality(q: "high" | "low") {
  if (story.quality === q) return;
  story.quality = q;
  subs.forEach((f) => f());
}

// lets the browser console (and our FPS check) read the numbers
(window as unknown as { __astravex: typeof story }).__astravex = story;
