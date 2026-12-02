import { useEffect, useRef, useState } from "react";

export function clamp01(t: number): number {
  return Math.max(0, Math.min(1, t));
}

export function easeOutCubic(t: number): number {
  const c = clamp01(t);
  return 1 - Math.pow(1 - c, 3);
}

export function easeInOutCubic(t: number): number {
  const c = clamp01(t);
  return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * clamp01(t);
}

export function prefersReducedMotion(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return false;
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/** Smoothly animates a numeric readout using requestAnimationFrame. */
export function useAnimatedNumber(target: number, durationMs = 750): number {
  const [val, setVal] = useState(target);
  const currentRef = useRef(target);

  useEffect(() => {
    if (prefersReducedMotion() || durationMs <= 0) {
      currentRef.current = target;
      setVal(target);
      return;
    }
    const startVal = currentRef.current;
    if (Math.abs(startVal - target) < 1e-4) return;
    const t0 = performance.now();
    let raf = 0;
    const tick = (now: number) => {
      const p = clamp01((now - t0) / durationMs);
      const next = startVal + (target - startVal) * easeOutCubic(p);
      currentRef.current = next;
      setVal(next);
      if (p < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [target, durationMs]);

  return val;
}

/** Exact Euclidean arc-length of a polyline for crisp SVG stroke-dashoffset drawing. */
export function computePolylineLength(pts: ReadonlyArray<readonly [number, number]>): number {
  let total = 0;
  for (let i = 1; i < pts.length; i++) {
    const dx = pts[i][0] - pts[i - 1][0];
    const dy = pts[i][1] - pts[i - 1][1];
    total += Math.hypot(dx, dy);
  }
  return Math.max(1, total);
}

/** Interpolates an exact (x, y) point along a polyline at normalized progress u in [0, 1]. */
export function samplePolylineAt(
  pts: ReadonlyArray<readonly [number, number]>,
  u: number
): [number, number] {
  if (pts.length === 0) return [0, 0];
  if (pts.length === 1) return [pts[0][0], pts[0][1]];
  const c = clamp01(u);
  const segLens: number[] = [];
  let total = 0;
  for (let i = 1; i < pts.length; i++) {
    const l = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
    segLens.push(l);
    total += l;
  }
  if (total <= 0) return [pts[0][0], pts[0][1]];
  let targetDist = c * total;
  for (let i = 0; i < segLens.length; i++) {
    const l = segLens[i];
    if (targetDist <= l || i === segLens.length - 1) {
      const localT = l > 0 ? clamp01(targetDist / l) : 1;
      return [
        pts[i][0] + (pts[i + 1][0] - pts[i][0]) * localT,
        pts[i][1] + (pts[i + 1][1] - pts[i][1]) * localT,
      ];
    }
    targetDist -= l;
  }
  const last = pts[pts.length - 1];
  return [last[0], last[1]];
}

/** Builds an SVG path string from [x, y] pairs. */
export function toSvgPath(pts: ReadonlyArray<readonly [number, number]>): string {
  return pts.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
}

/**
 * Ambient 0..1 sawtooth phase loop for subtle live motion even when the film is paused.
 * Returns a fixed phase when prefers-reduced-motion is enabled.
 */
export function useAmbientPhase(periodMs = 3200, active = true): number {
  const [phase, setPhase] = useState(0.35);

  useEffect(() => {
    if (!active || prefersReducedMotion()) return;
    let raf = 0;
    const t0 = performance.now();
    const tick = (now: number) => {
      setPhase(((now - t0) % periodMs) / periodMs);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [periodMs, active]);

  return phase;
}
