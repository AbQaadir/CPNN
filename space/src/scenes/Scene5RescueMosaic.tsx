import React, { useEffect, useMemo, useRef, useState } from "react";
import { Lightbulb, RotateCcw, CheckCircle2, Filter } from "lucide-react";
import type { ReproBundle } from "../types";
import { clamp01, easeOutCubic, prefersReducedMotion, useAnimatedNumber } from "../utils/motion";

interface Props {
  bundle: ReproBundle;
  activeVisual: string;
  cueProgress: number;
  isPlaying: boolean;
  onPauseMovie: () => void;
}

const GRID_SIDE = 93; // 93 x 93 = 8,649 slots -> renders EVERY ONE of the 8,595 real forgotten puzzles (1 dot = 1 puzzle!)

export const Scene5RescueMosaic: React.FC<Props> = ({
  bundle,
  activeVisual,
  cueProgress,
  isPlaying,
  onPauseMovie,
}) => {
  const [manualMode, setManualMode] = useState<null |"zero" |"n100" |"n10k">(null);
  const [waveNonce, setWaveNonce] = useState(0);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (isPlaying) setManualMode(null);
  }, [isPlaying, activeVisual]);

  const tr = bundle.layer13.transfer;
  const leak = bundle.audits.leakage;

  const activeMode: "zero" | "n100" | "n10k" =
    manualMode ??
    (!isPlaying
      ? "n10k"
      : activeVisual === "s6_norm"
        ? "n10k"
        : activeVisual === "s6_wave"
          ? "n100"
          : "zero");

  const applied = activeMode !== "zero";
  const targetRecovered =
    activeMode === "zero"
      ? 0
      : activeMode === "n100"
        ? tr.n_recovered_n100
        : tr.n_recovered_n10000;

  const displayCount = Math.round(useAnimatedNumber(targetRecovered, 950));
  const currentPct = (displayCount / tr.n_heldout_clean) * 100;
  const bonusDelta = tr.n_recovered_n10000 - tr.n_recovered_n100; // +26 gold norm-ablation rescues!

  // Precompute deterministic 1-dot-per-puzzle table for all 8,595 clean forgotten puzzles
  const cells = useMemo(() => {
    const total = tr.n_heldout_clean;
    const half = (GRID_SIDE - 1) / 2;
    const maxDist = Math.hypot(half, half);
    const out: Array<{ r: number; c: number; dist: number; status: 0 | 1 | 2 }> = [];
    for (let i = 0; i < total; i++) {
      const r = Math.floor(i / GRID_SIDE);
      const c = i % GRID_SIDE;
      // Knuth multiplicative hash distributes rescued & gold-bonus puzzles evenly across the square
      const h = ((i * 2654435761) >>> 0) % total;
      const status: 0 | 1 | 2 =
        h < tr.n_recovered_n100 ? 1 : h < tr.n_recovered_n10000 ? 2 : 0;
      const dist = Math.hypot(r - half, c - half) / maxDist;
      out.push({ r, c, dist, status });
    }
    return out;
  }, [tr.n_heldout_clean, tr.n_recovered_n100, tr.n_recovered_n10000]);

  // 60fps Canvas radial shockwave animation (1 dot = 1 real puzzle!)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssSize = 408;
    if (canvas.width !== cssSize * dpr) {
      canvas.width = cssSize * dpr;
      canvas.height = cssSize * dpr;
    }

    const reduced = prefersReducedMotion();
    const startTs = performance.now();
    const durationMs = reduced ? 1 : 1250;
    let raf = 0;

    const renderFrame = (now: number) => {
      const localP = clamp01((now - startTs) / durationMs);
      const waveRadius = activeMode === "zero" ? 0 : easeOutCubic(localP) * 1.18;
      const goldRadius = activeMode === "n10k" ? easeOutCubic(localP) * 1.2 : 0;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.fillStyle = "#080C15";
      ctx.fillRect(0, 0, cssSize, cssSize);

      const pad = 6;
      const usable = cssSize - pad * 2;
      const step = usable / GRID_SIDE;
      const dotSize = Math.max(2.2, step - 1.15);

      for (let i = 0; i < cells.length; i++) {
        const cell = cells[i];
        const x = pad + cell.c * step;
        const y = pad + cell.r * step;

        const hitTeal =
          activeMode !== "zero" && cell.status === 1 && cell.dist <= waveRadius;
        const hitGold =
          activeMode === "n10k" && cell.status === 2 && cell.dist <= goldRadius;

        if (hitGold) {
          ctx.fillStyle = "#FBBF24";
          ctx.fillRect(x - 0.35, y - 0.35, dotSize + 0.7, dotSize + 0.7);
        } else if (hitTeal) {
          const nearFront = Math.abs(cell.dist - waveRadius) < 0.08 && localP < 0.98;
          ctx.fillStyle = nearFront ? "#A7F3D0" : "#00E5B8";
          ctx.fillRect(x, y, dotSize, dotSize);
        } else {
          ctx.fillStyle = activeMode === "zero" ? "#451829" : "#271422";
          ctx.fillRect(x, y, dotSize, dotSize);
        }
      }

      // Luminous expanding radial shockwave ring while sweeping
      if (activeMode !== "zero" && localP < 0.98 && !reduced) {
        const cx = cssSize / 2;
        const cy = cssSize / 2;
        const ringPx = waveRadius * (usable * 0.72);
        ctx.beginPath();
        ctx.arc(cx, cy, ringPx, 0, Math.PI * 2);
        ctx.strokeStyle =
          activeMode === "n10k"
            ? `rgba(251, 191, 36, ${(1 - localP) * 0.85})`
            : `rgba(0, 229, 184, ${(1 - localP) * 0.85})`;
        ctx.lineWidth = 3;
        ctx.stroke();
      }

      ctx.restore();
      if (localP < 1 && !reduced) {
        raf = requestAnimationFrame(renderFrame);
      }
    };

    raf = requestAnimationFrame(renderFrame);
    return () => cancelAnimationFrame(raf);
  }, [cells, activeMode, waveNonce]);

  const funnelHighlight = activeMode === "zero" && cueProgress > 0.35;

  return (
    <div className="w-full lg:h-full lg:flex-1 lg:min-h-0 flex flex-col gap-3 pb-3 lg:pb-0 animate-fade-in">
      {/* Slim Header + Leakage-Clean Funnel Strip */}
      <div className="shrink-0 flex flex-col lg:flex-row lg:items-end justify-between gap-2">
        <div>
          <span className="text-[11px] font-mono-code uppercase tracking-widest text-teal-400">
            Scene 8 of 10 · Generalizing to Thousands of Unseen Puzzles
          </span>
          <h2 className="text-xl sm:text-2xl xl:text-3xl font-editorial font-semibold text-[#FAF7F0] leading-tight">
            From One Board to 6,162 Rescued Puzzles
          </h2>
        </div>

        <div
          className={`rounded-xl border px-3.5 py-1.5 flex flex-wrap items-center gap-2.5 text-[11px] font-mono-code transition-all duration-500 ${
            funnelHighlight
              ? "bg-amber-950/35 border-amber-400/55 text-amber-100"
              : "bg-[#0B101D]/90 border-slate-800 text-slate-300"
          }`}
        >
          <span className="inline-flex items-center gap-1.5 text-slate-300">
            <Filter className="w-3.5 h-3.5 text-teal-400" />
            <strong>{leak.n_forgotten_raw.toLocaleString()}</strong> raw
          </span>
          <span className="text-rose-300">− {leak.n_puzzle_id_overlap} overlaps</span>
          <span className="text-emerald-300">0 FEN leaks</span>
          <span className="px-2 py-0.5 rounded-md bg-slate-900 border border-slate-700 text-white font-bold">
            = {tr.n_heldout_clean.toLocaleString()} clean
          </span>
        </div>
      </div>

      {/* Equal-Height Full-Viewport 2-Column Stage */}
      <div className="lg:flex-1 lg:min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-4 lg:gap-5 items-stretch">
        {/* LEFT (6 cols): Huge Centered 8,595-Dot Canvas Mosaic */}
        <div className="lg:col-span-6 lg:h-full lg:min-h-0 rounded-2xl border border-slate-800 bg-[#0B101B] p-4 shadow-2xl flex flex-col justify-between gap-3">
          <div className="shrink-0 flex flex-wrap items-center justify-between gap-2 text-xs font-mono-code text-slate-400">
            <span>Every 1 Dot = 1 Real Forgotten Puzzle (8,595)</span>
            <span className={applied ? "text-teal-300 font-semibold" : "text-rose-300"}>
              {activeMode === "n10k"
                ? "α = -0.5 (n=10k norm)"
                : activeMode === "n100"
                  ? "α = -0.5 (n=100 norm)"
                  : "Unsteered α = 0.0"}
            </span>
          </div>

          <div className="lg:flex-1 lg:min-h-0 w-full flex items-center justify-center">
            <div className="w-full max-w-[295px] sm:max-w-[380px] lg:h-full lg:w-auto lg:max-h-[540px] aspect-square max-w-full relative rounded-xl overflow-hidden border border-slate-800/90 bg-[#080C15]">
              <canvas
                ref={canvasRef}
                className="w-full h-full block"
                aria-label="8,595 forgotten chess puzzles recovery mosaic"
              />
            </div>
          </div>

          <div className="shrink-0 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono-code text-slate-400">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-sm bg-[#00E5B8]" /> Rescued ({tr.recovery_pct_n100.toFixed(2)}%)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-sm bg-[#FBBF24]" /> +{bonusDelta} n=10k Norm ({tr.recovery_pct_n10000.toFixed(2)}%)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-sm bg-[#451829] border border-rose-900" /> Missed
            </span>
          </div>
        </div>

        {/* RIGHT (6 cols): Live Recovery Counter, Norm Comparison Bars & Interactive Wave Triggers */}
        <div className="lg:col-span-6 lg:h-full lg:min-h-0 rounded-2xl border border-slate-800 bg-[#0D1320]/95 p-4 sm:p-6 shadow-xl flex flex-col justify-between gap-4 sm:gap-5">
          <div className="flex items-baseline justify-between gap-4">
            <div>
              <div className="text-xs font-mono-code uppercase text-slate-400">
                Puzzles Recovered (Frozen <span className="normal-case">α</span> = -0.5)
              </div>
              <div className="text-4xl sm:text-6xl font-mono-code font-bold text-teal-300 mt-1 tabular-nums">
                {currentPct.toFixed(2)}%
              </div>
            </div>
            <div className="text-right font-mono-code">
              <div className="text-3xl sm:text-4xl font-bold text-white tabular-nums">
                {displayCount.toLocaleString()}
              </div>
              <div className="text-xs text-slate-400 mt-0.5">
                of {tr.n_heldout_clean.toLocaleString()} forgotten
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 py-3 border-y border-slate-800/80 text-xs font-mono-code">
            <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 font-bold">
              <CheckCircle2 className="w-3.5 h-3.5" /> Paper target: {tr.paper_target_pct.toFixed(1)}%
            </span>
            <span className="text-amber-200/90">
              {tr.recovery_pct_n100.toFixed(2)}% (n=100) → <strong>{tr.recovery_pct_n10000.toFixed(2)}%</strong> (n=10k, Δ = 0.01 pp)
            </span>
          </div>

          {/* Visual Recovery Comparison Bars */}
          <div className="space-y-4 my-auto">
            {[
              { label: "Unsteered Leela (α = 0.0)", pct: 0, count: "0 / 8,595", bar: "bg-rose-500", txt: "text-rose-300" },
              {
                label: "Paper Norm Protocol (n = 100 CCRL)",
                pct: tr.recovery_pct_n100,
                count: `${tr.n_recovered_n100.toLocaleString()} / 8,595`,
                bar: "bg-gradient-to-r from-sky-500 to-teal-400",
                txt: "text-teal-300",
              },
              {
                label: "Full-CCRL Norm (n = 10,000 CCRL)",
                pct: tr.recovery_pct_n10000,
                count: `${tr.n_recovered_n10000.toLocaleString()} / 8,595`,
                bar: "bg-gradient-to-r from-teal-400 to-amber-300 shadow-[0_0_18px_rgba(0,229,184,0.35)]",
                txt: "text-amber-300",
              },
            ].map((row) => (
              <div key={row.label} className="space-y-1.5">
                <div className="flex justify-between text-xs font-mono-code">
                  <span className="text-slate-200">{row.label}</span>
                  <span className={`${row.txt} font-bold tabular-nums`}>
                    {row.pct.toFixed(2)}% <span className="text-slate-500 font-normal">({row.count})</span>
                  </span>
                </div>
                <div className="h-3.5 rounded-full bg-slate-900 border border-slate-800 overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-700 ${row.bar}`}
                    style={{ width: `${Math.max(1.5, row.pct)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>

          {/* 3 Interactive Shockwave Mode Triggers */}
          <div className="grid grid-cols-3 gap-2.5 pt-2">
            {[
              { id: "zero" as const, lbl: "0% Unsteered", icon: RotateCcw },
              { id: "n100" as const, lbl: "71.39% (n=100)", icon: Lightbulb },
              { id: "n10k" as const, lbl: "71.69% (n=10k)", icon: Lightbulb },
            ].map((b) => {
              const Icon = b.icon;
              const isAct = activeMode === b.id;
              return (
                <button
                  key={b.id}
                  onClick={() => {
                    onPauseMovie();
                    setManualMode(b.id);
                    setWaveNonce((n) => n + 1);
                  }}
                  className={`inline-flex items-center justify-center gap-1.5 px-3 py-2.5 rounded-xl text-xs font-bold border transition cursor-pointer ${
                    isAct
                      ? b.id === "n10k"
                        ? "bg-amber-400 border-amber-300 text-slate-950"
                        : b.id === "n100"
                          ? "bg-teal-400 border-teal-300 text-slate-950"
                          : "bg-slate-800 border-slate-600 text-white"
                      : "bg-slate-900 border-slate-800 text-slate-300 hover:border-slate-600"
                  }`}
                >
                  <Icon className="w-3.5 h-3.5 shrink-0" />
                  <span className="truncate">{b.lbl}</span>
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
