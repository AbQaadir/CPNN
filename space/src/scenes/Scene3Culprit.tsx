import React, { useMemo, useState } from "react";
import { Flame, ShieldAlert, Layers, Lightbulb } from "lucide-react";
import type { ReproBundle } from "../types";
import { clamp01, computePolylineLength, easeOutCubic, samplePolylineAt, toSvgPath } from "../utils/motion";

interface Props {
  bundle: ReproBundle;
  activeVisual: string;
  cueProgress: number;
  isPlaying: boolean;
}

const ALL_SAFETY_SERIES = [
  { key: "king_safety_opponent_ph", short: "Opp. King Attack", group: "aggressive" as const, color: "#FBBF24" },
  { key: "threats_mine_ph", short: "My Threats", group: "aggressive" as const, color: "#F472B6" },
  { key: "king_safety_mine_ph", short: "My King Safety", group: "defensive" as const, color: "#38BDF8" },
  { key: "threats_opponent_ph", short: "Opp. Threats (Hero)", group: "defensive" as const, color: "#00E5B8" },
] as const;

export const Scene3Culprit: React.FC<Props> = ({
  bundle,
  activeVisual,
  cueProgress,
  isPlaying,
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [showAllFour, setShowAllFour] = useState(true);

  const prefsMap = bundle.figure6.preferences;
  const heroPrefs = prefsMap.threats_opponent_ph.means_cp;
  const labels = bundle.meta.layer_labels;
  const n = labels.length;

  const revealStep =
    activeVisual === "s4_bold" ? 0 : activeVisual === "s4_habit" ? 1 : 2;

  // Smooth continuous reveal fraction [0..1] along the 16 layers locked to audio clock when playing;
  // show complete X-Crossover immediately when browsing paused so all 16 layers are inspectable!
  const smoothReveal = useMemo(() => {
    if (!isPlaying) return 1.0;
    if (revealStep === 0) return 0.08 + easeOutCubic(cueProgress) * 0.34; // Input -> L5
    if (revealStep === 1) return 0.42 + easeOutCubic(cueProgress) * 0.58; // L6 -> Final X-crossover!
    return 1.0;
  }, [revealStep, cueProgress, isPlaying]);

  const showClash = !isPlaying || revealStep >= 2;

  const W = 740;
  const H = 160;
  const padL = 64;
  const padR = 26;
  const padT = 18;
  const padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xAt = (i: number) => padL + (i / (n - 1)) * plotW;
  const yMin = -25;
  const yMax = 14;
  const yAt = (v: number) => padT + ((yMax - v) / (yMax - yMin)) * plotH;

  const seriesGeom = useMemo(() => {
    return ALL_SAFETY_SERIES.map((meta) => {
      const means = prefsMap[meta.key]?.means_cp ?? [];
      const pts = means.map((v, i): [number, number] => [xAt(i), yAt(v)]);
      return {
        ...meta,
        means,
        pts,
        path: toSvgPath(pts),
        length: computePolylineLength(pts),
      };
    });
  }, [prefsMap]);

  const heroGeom = seriesGeom[3];
  const heroHead = samplePolylineAt(heroGeom.pts, smoothReveal);

  // Active layer index for telemetry & Tug-of-War meter
  const autoIdx = Math.min(n - 1, Math.max(0, Math.round(smoothReveal * (n - 1))));
  const activeIdx = hoverIdx ?? (showClash ? 14 : autoIdx);
  const activeVal = heroPrefs[activeIdx] ?? 0;
  const activeLbl = labels[activeIdx] ?? "13";

  // Live Bold <-> Safety Tug-of-War balance (0 = full Bold Tactician, 100 = full Safety Guard)
  const aggVal =
    ((prefsMap.king_safety_opponent_ph?.means_cp[activeIdx] ?? 0) +
      (prefsMap.threats_mine_ph?.means_cp[activeIdx] ?? 0)) /
    2;
  const defVal =
    ((prefsMap.threats_opponent_ph?.means_cp[activeIdx] ?? 0) +
      (prefsMap.king_safety_mine_ph?.means_cp[activeIdx] ?? 0)) /
    2;
  // Early layers: defVal ~ -10, aggVal ~ +8 (diff ~ -18 -> Bold 12%); Final: defVal ~ +1.5, aggVal ~ +3.5 (diff ~ -2 -> Safety 88%)
  const balancePct = clamp01((defVal - aggVal + 21) / 21) * 100;

  return (
    <div className="w-full lg:h-full lg:flex-1 lg:min-h-0 flex flex-col gap-3 pb-3 lg:pb-0 animate-fade-in">
      <div className="shrink-0 flex flex-col sm:flex-row sm:items-end justify-between gap-2">
        <div className="space-y-0.5">
          <span className="text-[11px] font-mono-code uppercase tracking-widest text-amber-400">
            Scene 6 of 10 · Stockfish 8 Concept Shift (10,000 CCRL Games)
          </span>
          <h2 className="text-xl sm:text-2xl xl:text-3xl font-editorial font-semibold text-[#FAF7F0] leading-tight">
            Two Voices Inside One Brain: Bold Tactician vs. Safety Guard
          </h2>
        </div>

        <button
          onClick={() => setShowAllFour((v) => !v)}
          className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-mono-code font-semibold border transition cursor-pointer self-start sm:self-auto ${
            showAllFour
              ? "bg-teal-500/15 border-teal-400/50 text-teal-200"
              : "bg-slate-900 border-slate-700 text-slate-300 hover:text-white"
          }`}
        >
          <Layers className="w-3.5 h-3.5" />
          {showAllFour ? "Showing All 4 Safety Concepts" : "Show All 4 X-Crossover"}
        </button>
      </div>

      {/* Compact Live Telemetry Character Strip + Tug-of-War Beam (Zero Static Prose!) */}
      <div className="shrink-0 grid grid-cols-1 lg:grid-cols-12 gap-3 items-stretch">
        <div
          className={`lg:col-span-4 rounded-xl border px-3.5 py-2.5 flex items-center justify-between gap-2 transition-all duration-500 ${
            revealStep === 0 || balancePct < 45
              ? "bg-teal-950/45 border-teal-400/70 shadow-[0_0_24px_rgba(0,229,184,0.14)]"
              : "bg-teal-950/20 border-teal-500/25 opacity-80"
          }`}
        >
          <div className="flex items-center gap-2.5">
            <div className="p-1.5 rounded-lg bg-teal-500/20 text-teal-300">
              <Flame className="w-4 h-4" />
            </div>
            <div>
              <div className="text-[10px] font-mono-code text-teal-300 uppercase">Early (In → 5)</div>
              <div className="text-sm font-semibold text-white">Bold Tactician</div>
            </div>
          </div>
          <span className="text-xs font-mono-code font-bold text-amber-300 tabular-nums">
            {aggVal >= 0 ? "+" : ""}
            {aggVal.toFixed(1)} cp
          </span>
        </div>

        <div className="lg:col-span-4 rounded-xl border border-slate-800/90 bg-[#0B101D]/90 px-4 py-2.5 flex items-center gap-3">
          <span className="text-[10px] font-mono-code font-bold text-teal-300 uppercase shrink-0">Bold</span>
          <div className="flex-1 h-2.5 rounded-full bg-gradient-to-r from-teal-500/60 via-slate-800 to-amber-500/75 relative overflow-visible">
            <div
              className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-4 h-4 rounded-full bg-white border-2 border-slate-950 shadow-[0_0_12px_rgba(255,255,255,0.7)] transition-all duration-150"
              style={{ left: `${Math.max(4, Math.min(96, balancePct))}%` }}
            />
          </div>
          <span className="text-[10px] font-mono-code font-bold text-amber-300 uppercase shrink-0">Safe</span>
        </div>

        <div
          className={`lg:col-span-4 rounded-xl border px-3.5 py-2.5 flex items-center justify-between gap-2 transition-all duration-500 ${
            (!isPlaying || revealStep >= 1) && balancePct >= 45
              ? "bg-amber-950/40 border-amber-400/70 shadow-[0_0_24px_rgba(245,158,11,0.18)] opacity-100"
              : !isPlaying || revealStep >= 1
                ? "bg-amber-950/20 border-amber-500/35"
                : "bg-slate-900/50 border-slate-800 opacity-55"
          }`}
        >
          <div className="flex items-center gap-2.5">
            <div className="p-1.5 rounded-lg bg-amber-500/20 text-amber-300">
              <ShieldAlert className="w-4 h-4" />
            </div>
            <div>
              <div className="text-[10px] font-mono-code text-amber-300 uppercase">Late (11 → Fin)</div>
              <div className="text-sm font-semibold text-white">Safety Guard</div>
            </div>
          </div>
          <span className="text-xs font-mono-code font-bold text-teal-300 tabular-nums">
            {defVal >= 0 ? "+" : ""}
            {defVal.toFixed(1)} cp
          </span>
        </div>
      </div>

      {/* Full-Height Animated 4-Concept Stockfish 8 X-Crossover SVG Chart */}
      <div className="lg:flex-1 lg:min-h-0 flex flex-col rounded-2xl border border-slate-800 bg-[#0D1320]/95 p-3.5 sm:p-4 shadow-xl gap-2.5">
        <div className="shrink-0 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs font-mono-code">
            <span className="text-sm font-semibold text-white inline-flex items-center gap-2 mr-2">
              <Lightbulb className="w-4 h-4 text-amber-300" />
              Late-Layer Safety Crossover
            </span>
            {(showAllFour ? seriesGeom : [heroGeom]).map((s) => (
              <span key={s.key} className="inline-flex items-center gap-1.5 text-slate-300 text-[11px]">
                <span className="w-3 h-1 rounded-full inline-block" style={{ backgroundColor: s.color }} />
                <span>{s.short}</span>
                <span className="text-slate-500 tabular-nums">
                  ({s.means[activeIdx] >= 0 ? "+" : ""}
                  {(s.means[activeIdx] ?? 0).toFixed(1)})
                </span>
              </span>
            ))}
          </div>

          <div className="text-xs font-mono-code px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-slate-200 tabular-nums">
            Layer <strong className="text-white">{activeLbl}</strong> · Opp. Threats:{" "}
            <span className={activeVal < -10 ? "text-teal-300 font-bold" : "text-amber-300 font-bold"}>
              {activeVal >= 0 ? "+" : ""}
              {activeVal.toFixed(1)} cp
            </span>
          </div>
        </div>

        <div className="overflow-x-auto lg:overflow-hidden lg:flex-1 lg:min-h-0 w-full flex items-center justify-start sm:justify-center py-1">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            preserveAspectRatio="xMidYMid meet"
            className="min-w-[560px] sm:min-w-0 w-full h-[150px] sm:h-[210px] lg:h-full overflow-visible select-none shrink-0"
          >
          {/* Early Bold vs Late Safety Spike background zones */}
          <rect x={xAt(0)} y={padT} width={xAt(6) - xAt(0)} height={plotH} fill="rgba(0,229,184,0.05)" rx="6" />
          <rect
            x={xAt(12)}
            y={padT}
            width={xAt(15) - xAt(12)}
            height={plotH}
            rx="6"
            fill={!isPlaying || revealStep >= 1 ? "rgba(245,158,11,0.14)" : "rgba(245,158,11,0.03)"}
            className={showClash ? "anim-alarm-pulse" : undefined}
          />

          <text x={(xAt(0) + xAt(6)) / 2} y={padT + 13} textAnchor="middle" fontSize="10" fill="#5EEAD4" fontWeight="600">
            Aggressive Early Layers
          </text>
          <text x={(xAt(12) + xAt(15)) / 2} y={padT + 13} textAnchor="middle" fontSize="10" fill="#FCD34D" fontWeight="700">
            Safety Crossover!
          </text>

          {/* Horizontal gridlines */}
          {[-20, -10, 0, 10].map((v) => (
            <g key={v}>
              <line
                x1={padL}
                x2={W - padR}
                y1={yAt(v)}
                y2={yAt(v)}
                stroke={v === 0 ? "#475569" : "#1E293B"}
                strokeDasharray={v === 0 ? "5 4" : undefined}
                strokeWidth={v === 0 ? 1.2 : 0.8}
              />
              <text
                x={padL - 8}
                y={yAt(v) + 3.5}
                textAnchor="end"
                fontSize="9.5"
                fill={v === 0 ? "#94A3B8" : "#64748B"}
                fontFamily="'Ubuntu Mono', monospace"
              >
                {v > 0 ? `+${v}` : v} cp
              </text>
            </g>
          ))}

          {/* Progressive stroke-drawn curves for all 4 concepts (or Hero only) */}
          {(showAllFour ? seriesGeom : [heroGeom]).map((s) => {
            const isHero = s.key === "threats_opponent_ph";
            return (
              <g key={s.key}>
                <path
                  d={s.path}
                  fill="none"
                  stroke={s.color}
                  strokeWidth={isHero ? 3.8 : 2.1}
                  strokeOpacity={isHero ? 1 : 0.82}
                  strokeDasharray={`${s.length} ${s.length}`}
                  strokeDashoffset={s.length * (1 - smoothReveal)}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </g>
            );
          })}

          {/* Animated glowing leading spark on Hero curve while drawing */}
          {smoothReveal < 0.99 && (
            <g>
              <circle cx={heroHead[0]} cy={heroHead[1]} r="9" fill="#00E5B8" opacity="0.28" />
              <circle cx={heroHead[0]} cy={heroHead[1]} r="4" fill="#FFFFFF" stroke="#00E5B8" strokeWidth="2" />
            </g>
          )}

          {/* Active layer vertical inspect line + interactive hit targets */}
          <line
            x1={xAt(activeIdx)}
            x2={xAt(activeIdx)}
            y1={padT}
            y2={H - padB}
            stroke="#FFFFFF"
            strokeOpacity="0.3"
            strokeDasharray="2 3"
          />

          {heroGeom.pts.map(([cx, cy], idx) => {
            const reached = idx / (n - 1) <= smoothReveal + 0.02;
            const isSel = idx === activeIdx;
            return (
              <g key={idx} onMouseEnter={() => setHoverIdx(idx)} onClick={() => setHoverIdx(idx)} className="cursor-pointer">
                <rect x={cx - plotW / 32} y={padT} width={plotW / 16} height={plotH + 22} fill="transparent" />
                {reached && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={isSel ? 6 : idx >= 12 ? 4.2 : 3.2}
                    fill={idx >= 12 ? "#F59E0B" : "#00E5B8"}
                    stroke={isSel ? "#FFFFFF" : "#0D1320"}
                    strokeWidth={isSel ? 2.2 : 1.3}
                  />
                )}
              </g>
            );
          })}

          {/* Clash Callout Badge during s4_clash (or paused inspection) */}
          {showClash && (
            <g className="animate-fade-in">
              <rect
                x={xAt(14) - 166}
                y={yAt(heroPrefs[14]) + 14}
                width="166"
                height="26"
                rx="8"
                fill="#451A03"
                stroke="#F59E0B"
                strokeWidth="1.2"
              />
              <text
                x={xAt(14) - 83}
                y={yAt(heroPrefs[14]) + 31}
                textAnchor="middle"
                fontSize="10.5"
                fontWeight="700"
                fill="#FDE68A"
              >
                Safety alarm overrides mate!
              </text>
            </g>
          )}

          {labels.map((lbl, idx) => (
            <text
              key={lbl}
              x={xAt(idx)}
              y={H - padB + 17}
              textAnchor="middle"
              fontSize="10"
              fontWeight={idx === activeIdx ? "700" : "400"}
              fill={idx === activeIdx ? "#FFFFFF" : idx >= 12 ? "#FCD34D" : "#64748B"}
              fontFamily="'Ubuntu Mono', monospace"
            >
              {lbl === "Input" ? "In" : lbl === "Final" ? "Fin" : lbl}
            </text>
          ))}
        </svg>
        </div>
      </div>
    </div>
  );
};
