import React, { useState } from "react";
import { Zap, PowerOff, Grid, Layers, BarChart3 } from "lucide-react";
import { clamp01, useAmbientPhase } from "../../utils/motion";

interface Props {
  cueProgress: number;
  isPlaying: boolean;
}

const STAGES = [
  {
    id: 0,
    title: "1. 64 Square Tokens",
    short: "Pieces + 7-move history",
    icon: Grid,
    accent: "text-sky-300 border-sky-400/50 bg-sky-500/12",
  },
  {
    id: 1,
    title: "2. Self-Attention Beams",
    short: "Distant squares coordinate",
    icon: Zap,
    accent: "text-cyan-300 border-cyan-400/50 bg-cyan-500/12",
  },
  {
    id: 2,
    title: "3. 15 Neural Layers",
    short: "15 steps on TODAY's board",
    icon: Layers,
    accent: "text-teal-300 border-teal-400/50 bg-teal-500/12",
  },
  {
    id: 3,
    title: "4. Policy & Value Heads",
    short: "Instant move + W/D/L",
    icon: BarChart3,
    accent: "text-emerald-300 border-emerald-400/50 bg-emerald-500/12",
  },
];

export const IntroPage2LeelaBrain: React.FC<Props> = ({ cueProgress, isPlaying }) => {
  const ambient = useAmbientPhase(3400, true);
  const [selectedStage, setSelectedStage] = useState<number | null>(null);

  const flow = isPlaying ? (cueProgress * 2.0) % 1 : ambient;
  const activeStage = selectedStage ?? Math.min(3, Math.floor(flow * 4));

  const photonX = 108 + clamp01(flow) * (755 - 108);
  const activeLayerFloat = ((photonX - 262) / (612 - 262)) * 14;
  const outputsLit = flow > 0.78 || activeStage === 3;

  return (
    <div className="w-full lg:h-full lg:flex-1 lg:min-h-0 flex flex-col gap-3 pb-3 lg:pb-0 animate-fade-in">
      {/* Slim Top-Level Scene Header */}
      <div className="shrink-0 flex flex-wrap items-end justify-between gap-2">
        <div>
          <span className="text-[11px] font-mono-code uppercase tracking-widest text-teal-400">
            Scene 2 of 10 · Leela Chess Zero · T82 Transformer (95M Weights)
          </span>
          <h2 className="text-xl sm:text-2xl xl:text-3xl font-editorial font-semibold text-[#FAF7F0] leading-tight">
            One Glance Through 15 Neural Layers — Zero Search Tree
          </h2>
        </div>

        <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-rose-500/12 border border-rose-400/45 text-rose-200 text-xs font-mono-code font-bold">
          <PowerOff className="w-3.5 h-3.5 text-rose-400" />
          <span>External Tree Search: OFF</span>
          <span className="text-slate-400 font-normal">· 0 future boards</span>
        </div>
      </div>

      {/* Full-Viewport Neural Forward Pass Pipeline */}
      <div className="lg:flex-1 lg:min-h-0 flex flex-col rounded-2xl border border-teal-400/40 bg-[#0B101C]/95 p-3 sm:p-4 shadow-[0_0_45px_rgba(0,229,184,0.14)] gap-3">
        <div className="lg:flex-1 lg:min-h-0 rounded-xl bg-[#060911] border border-slate-800/80 p-2.5 sm:p-3 overflow-x-auto lg:overflow-hidden flex items-center justify-start sm:justify-center">
          <svg
            viewBox="0 0 920 264"
            preserveAspectRatio="xMidYMid meet"
            className="min-w-[640px] sm:min-w-0 w-full h-[215px] sm:h-[265px] lg:h-full select-none shrink-0"
          >
            <defs>
              <linearGradient id="brain-conduit" x1="0" y1="0" x2="1" y2="0">
                <stop offset="0%" stopColor="#38BDF8" />
                <stop offset="65%" stopColor="#00E5B8" />
                <stop offset="100%" stopColor="#FBBF24" />
              </linearGradient>
              <radialGradient id="brain-photon" cx="50%" cy="50%" r="50%">
                <stop offset="0%" stopColor="#FFFFFF" />
                <stop offset="45%" stopColor="#00E5B8" stopOpacity="0.92" />
                <stop offset="100%" stopColor="#00E5B8" stopOpacity="0" />
              </radialGradient>
            </defs>

            {/* STAGE 1: 8x8 Board with Glowing Self-Attention Beams */}
            <g onClick={() => setSelectedStage(0)} className="cursor-pointer">
              <rect
                x="22"
                y="24"
                width="172"
                height="186"
                rx="14"
                fill="#0D1526"
                stroke={activeStage <= 1 ? "#38BDF8" : "#1E293B"}
                strokeWidth={activeStage <= 1 ? 2 : 1.2}
              />
              <text x="108" y="44" textAnchor="middle" fontSize="9.5" fontWeight="700" fill="#BAE6FD" fontFamily="'Ubuntu Mono', monospace">
                64 SQUARE TOKENS
              </text>

              <g transform="translate(46, 56)">
                {Array.from({ length: 64 }).map((_, idx) => {
                  const r = Math.floor(idx / 8);
                  const c = idx % 8;
                  return (
                    <rect
                      key={idx}
                      x={c * 15.5}
                      y={r * 15.5}
                      width="15.5"
                      height="15.5"
                      fill={(r + c) % 2 === 0 ? "#CBD5E1" : "#334155"}
                      opacity="0.72"
                    />
                  );
                })}
                <path d="M 116 85 Q 72 48 116 23" fill="none" stroke="#00E5B8" strokeWidth="2.4" className="anim-signal-flow" />
                <path d="M 85 85 Q 100 54 116 23" fill="none" stroke="#38BDF8" strokeWidth="2" className="anim-signal-flow" />
                <path d="M 54 38 Q 85 20 116 23" fill="none" stroke="#FBBF24" strokeWidth="1.8" className="anim-signal-flow-slow" />
                <circle cx="116" cy="85" r="5" fill="#00E5B8" stroke="#FFFFFF" strokeWidth="1.5" />
                <circle cx="85" cy="85" r="4.5" fill="#38BDF8" stroke="#FFFFFF" strokeWidth="1.3" />
                <circle cx="116" cy="23" r="5.5" fill="#FB7185" stroke="#FFFFFF" strokeWidth="1.5" />
                <circle cx="54" cy="38" r="4.2" fill="#FBBF24" stroke="#FFFFFF" strokeWidth="1.2" />
              </g>

              <text x="108" y="198" textAnchor="middle" fontSize="8.8" fill="#5EEAD4" fontFamily="'Ubuntu Mono', monospace">
                Attention links distant squares
              </text>
            </g>

            {/* Conduits */}
            <line x1="194" y1="117" x2="678" y2="117" stroke="url(#brain-conduit)" strokeWidth="2.5" opacity="0.28" />
            <line x1="194" y1="117" x2="238" y2="117" stroke="#38BDF8" strokeWidth="2.8" className="anim-signal-flow" />
            <line x1="636" y1="117" x2="684" y2="82" stroke="#00E5B8" strokeWidth="2.4" className="anim-signal-flow" />
            <line x1="636" y1="117" x2="684" y2="154" stroke="#38BDF8" strokeWidth="2.2" className="anim-signal-flow-slow" />

            {/* STAGE 2: 15-Layer Transformer Stack */}
            <g onClick={() => setSelectedStage(2)} className="cursor-pointer">
              <rect
                x="238"
                y="24"
                width="398"
                height="186"
                rx="14"
                fill="#0C1322"
                stroke={activeStage === 2 ? "#00E5B8" : "#1E293B"}
                strokeWidth={activeStage === 2 ? 2 : 1.2}
              />
              <rect x="252" y="48" width="142" height="126" rx="8" fill="rgba(148,163,184,0.06)" />
              <rect x="400" y="48" width="118" height="126" rx="8" fill="rgba(0,229,184,0.06)" />
              <rect x="524" y="48" width="98" height="126" rx="8" fill="rgba(245,158,11,0.09)" />

              <text x="323" y="40" textAnchor="middle" fontSize="8.5" fontWeight="700" fill="#94A3B8" fontFamily="'Ubuntu Mono', monospace">
                L0–L5 · EARLY HEURISTICS
              </text>
              <text x="459" y="40" textAnchor="middle" fontSize="8.5" fontWeight="700" fill="#5EEAD4" fontFamily="'Ubuntu Mono', monospace">
                L6–L10 · PATTERNS
              </text>
              <text x="573" y="40" textAnchor="middle" fontSize="8.5" fontWeight="700" fill="#FBBF24" fontFamily="'Ubuntu Mono', monospace">
                L11–L14 · VETO
              </text>

              {Array.from({ length: 15 }).map((_, i) => {
                const x = 262 + i * 24.4;
                const dist = Math.abs(activeLayerFloat - i);
                const lit = clamp01(1 - dist / 2.3);
                const baseColor = i >= 12 ? "#F59E0B" : i >= 6 ? "#00E5B8" : "#38BDF8";
                const barH = 76 + lit * 26;
                const y = 114 - barH / 2;
                return (
                  <g key={i}>
                    <rect x={x} y={y} width={13} height={barH} rx="4" fill={baseColor} opacity={0.3 + lit * 0.7} />
                    <text
                      x={x + 6.5}
                      y="167"
                      textAnchor="middle"
                      fontSize="7.8"
                      fontWeight={lit > 0.5 ? "700" : "400"}
                      fill={lit > 0.5 ? "#FFFFFF" : "#64748B"}
                      fontFamily="'Ubuntu Mono', monospace"
                    >
                      {i === 14 ? "F" : i}
                    </text>
                  </g>
                );
              })}

              <text x="437" y="198" textAnchor="middle" fontSize="9.4" fontWeight="700" fill="#E2E8F0" fontFamily="'Ubuntu Mono', monospace">
                15 Layers = 15 thinking steps on TODAY&rsquo;s board (NOT tree search!)
              </text>
            </g>

            {/* STAGE 3: Live Policy & Value Output Heads */}
            <g onClick={() => setSelectedStage(3)} className="cursor-pointer">
              <rect
                x="684"
                y="24"
                width="214"
                height="98"
                rx="13"
                fill={outputsLit ? "#062B24" : "#0D1526"}
                stroke={outputsLit ? "#00E5B8" : "#1E293B"}
                strokeWidth={outputsLit ? 2 : 1.3}
              />
              <text x="698" y="44" fontSize="9.5" fontWeight="700" fill="#5EEAD4" fontFamily="'Ubuntu Mono', monospace">
                POLICY HEAD · PICK MOVE
              </text>
              {[
                { mv: "Qxh7+", w: 122, pct: "84%", col: "#00E5B8", y: 58 },
                { mv: "Qh5", w: 48, pct: "11%", col: "#94A3B8", y: 79 },
                { mv: "Rd3", w: 22, pct: "5%", col: "#475569", y: 100 },
              ].map((r) => (
                <g key={r.mv}>
                  <text x="698" y={r.y + 8} fontSize="8.8" fill="#E2E8F0" fontFamily="'Ubuntu Mono', monospace">
                    {r.mv}
                  </text>
                  <rect x="742" y={r.y} width="122" height="9" rx="4" fill="#0F172A" />
                  <rect x="742" y={r.y} width={outputsLit ? r.w : r.w * 0.45} height="9" rx="4" fill={r.col} />
                  <text x="888" y={r.y + 8} textAnchor="end" fontSize="8.5" fill={r.col} fontFamily="'Ubuntu Mono', monospace">
                    {r.pct}
                  </text>
                </g>
              ))}

              <rect
                x="684"
                y="132"
                width="214"
                height="78"
                rx="13"
                fill="#0D1526"
                stroke={outputsLit ? "#38BDF8" : "#1E293B"}
                strokeWidth={outputsLit ? 1.8 : 1.2}
              />
              <text x="698" y="152" fontSize="9.5" fontWeight="700" fill="#7DD3FC" fontFamily="'Ubuntu Mono', monospace">
                VALUE HEAD · WIN / DRAW / LOSS
              </text>
              <rect x="698" y="164" width="186" height="14" rx="5" fill="#1E293B" />
              <rect x="698" y="164" width={outputsLit ? 128 : 72} height="14" rx="5" fill="#00E5B8" />
              <rect x={outputsLit ? 826 : 770} y="164" width="32" height="14" fill="#64748B" />
              <text x="698" y="196" fontSize="8.5" fill="#5EEAD4" fontFamily="'Ubuntu Mono', monospace">
                Win
              </text>
              <text x="790" y="196" textAnchor="middle" fontSize="8.5" fill="#94A3B8" fontFamily="'Ubuntu Mono', monospace">
                Draw
              </text>
              <text x="884" y="196" textAnchor="end" fontSize="8.5" fill="#FDA4AF" fontFamily="'Ubuntu Mono', monospace">
                Loss
              </text>
            </g>

            {/* Traveling Neural Photon */}
            <circle cx={photonX} cy="117" r="16" fill="url(#brain-photon)" pointerEvents="none" />
            <circle cx={photonX} cy="117" r="4" fill="#FFFFFF" pointerEvents="none" />

            <text x="460" y="244" textAnchor="middle" fontSize="10.5" fill="#5EEAD4" fontFamily="'Ubuntu Mono', monospace">
              1 single forward pass from board to move — pure learned intuition with zero external search
            </text>
          </svg>
        </div>
        <div className="sm:hidden text-center text-[10px] font-mono-code text-slate-500 -mt-1.5">
          ← Swipe diagram horizontally to trace all 15 layers →
        </div>

        {/* 4 Interactive Clickable Stage Selector Buttons */}
        <div className="shrink-0 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2 sm:gap-2.5">
          {STAGES.map((st) => {
            const Icon = st.icon;
            const isAct = st.id === activeStage;
            return (
              <button
                key={st.id}
                onClick={() => setSelectedStage(st.id)}
                className={`px-3.5 py-2.5 rounded-xl border text-left transition cursor-pointer flex items-center gap-2.5 ${
                  isAct
                    ? `${st.accent} shadow-md`
                    : "bg-[#0D1320]/90 border-slate-800 text-slate-400 hover:border-slate-600 hover:text-slate-200"
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <div className="min-w-0">
                  <div className="text-xs font-mono-code font-bold truncate">{st.title}</div>
                  <div className="text-[10.5px] opacity-75 truncate">{st.short}</div>
                </div>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};
