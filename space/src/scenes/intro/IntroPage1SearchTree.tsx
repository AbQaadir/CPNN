import React, { useState } from "react";
import { GitBranch } from "lucide-react";
import { easeOutCubic, useAmbientPhase } from "../../utils/motion";

interface Props {
  cueProgress: number;
  isPlaying: boolean;
}

const CANDIDATES = [
  {
    id: 0,
    x: 200,
    move: "Move A · Nf3",
    score: "+0.3",
    status: "ok" as const,
    leaves: [120, 200, 280],
    desc: "Quiet development — simulates replies and finds +0.3 advantage.",
  },
  {
    id: 1,
    x: 440,
    move: "Move B · Qxh7+",
    score: "+9.8 ★",
    status: "best" as const,
    leaves: [360, 440, 520],
    desc: "Deep brute-force search proves forced checkmate in 2!",
  },
  {
    id: 2,
    x: 680,
    move: "Move C · Qh5",
    score: "-1.4 ✕",
    status: "pruned" as const,
    leaves: [600, 680, 760],
    desc: "Alpha-Beta pruning detects the attack fails and cuts dead sub-branches.",
  },
];

/** Crisp stylized miniature 4x4 chessboard glyph inside SVG */
const MiniBoardGlyph: React.FC<{ cx: number; cy: number; size: number; accent: string; dim?: boolean }> = ({
  cx,
  cy,
  size,
  accent,
  dim = false,
}) => {
  const half = size / 2;
  const cell = size / 4;
  return (
    <g opacity={dim ? 0.45 : 1}>
      <rect x={cx - half - 2} y={cy - half - 2} width={size + 4} height={size + 4} rx="5" fill="#0B111E" stroke={accent} strokeWidth="1.8" />
      {Array.from({ length: 16 }).map((_, idx) => {
        const r = Math.floor(idx / 4);
        const c = idx % 4;
        return (
          <rect
            key={idx}
            x={cx - half + c * cell}
            y={cy - half + r * cell}
            width={cell}
            height={cell}
            fill={(r + c) % 2 === 0 ? "#CBD5E1" : "#334155"}
            opacity="0.88"
          />
        );
      })}
      <line
        x1={cx - cell * 0.8}
        y1={cy + cell * 0.9}
        x2={cx + cell * 0.7}
        y2={cy - cell * 0.7}
        stroke={accent}
        strokeWidth="2.2"
        strokeLinecap="round"
      />
      <circle cx={cx + cell * 0.7} cy={cy - cell * 0.7} r="2.6" fill={accent} />
    </g>
  );
};

export const IntroPage1SearchTree: React.FC<Props> = ({ cueProgress, isPlaying }) => {
  const ambient = useAmbientPhase(3600, true);
  const [selectedBranch, setSelectedBranch] = useState<number | null>(null);

  const sweep = isPlaying ? (cueProgress * 2.2) % 1 : ambient;
  const activeBranch = selectedBranch ?? Math.min(2, Math.floor(sweep * 3));
  const boardsCount = Math.round(
    120_000 + easeOutCubic(isPlaying ? cueProgress : ambient) * 4_880_000
  );
  const depthPly = Math.min(24, Math.max(1, Math.round(1 + easeOutCubic(isPlaying ? cueProgress : ambient) * 23)));
  const activeInfo = CANDIDATES[activeBranch] ?? CANDIDATES[1];

  return (
    <div className="w-full lg:h-full lg:flex-1 lg:min-h-0 flex flex-col gap-3 pb-3 lg:pb-0 animate-fade-in">
      {/* Slim Top-Level Scene Header */}
      <div className="shrink-0 flex flex-wrap items-end justify-between gap-2">
        <div>
          <span className="text-[11px] font-mono-code uppercase tracking-widest text-amber-400">
            Scene 1 of 10 · Classical Tree Search (Deep Blue · Stockfish)
          </span>
          <h2 className="text-xl sm:text-2xl xl:text-3xl font-editorial font-semibold text-[#FAF7F0] leading-tight">
            Traditional Chess AI Searches Millions of Future Boards
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono-code text-xs">
          <span className="px-3 py-1.5 rounded-xl bg-slate-900 border border-slate-800 text-slate-300 tabular-nums">
            Depth: <strong className="text-amber-300">Ply {depthPly}</strong>
          </span>
          <span className="px-3 py-1.5 rounded-xl bg-amber-500/12 border border-amber-400/35 text-amber-200 tabular-nums">
            <strong>{boardsCount.toLocaleString()}</strong> boards checked
          </span>
        </div>
      </div>

      {/* Full-Viewport Animated Brute-Force Search Tree Stage */}
      <div className="lg:flex-1 lg:min-h-0 flex flex-col rounded-2xl border border-amber-400/35 bg-[#0B101C]/95 p-3 sm:p-4 shadow-[0_0_45px_rgba(245,158,11,0.12)] gap-3">
        <div className="lg:flex-1 lg:min-h-0 rounded-xl bg-[#060911] border border-slate-800/80 p-2.5 sm:p-3 overflow-x-auto lg:overflow-hidden flex items-center justify-start sm:justify-center">
          <svg
            viewBox="0 0 880 282"
            preserveAspectRatio="xMidYMid meet"
            className="min-w-[600px] sm:min-w-0 w-full h-[225px] sm:h-[280px] lg:h-full select-none shrink-0"
          >
            <defs>
              <radialGradient id="search-spark" cx="50%" cy="50%" r="50%">
                <stop offset="0%" stopColor="#FFFBEB" />
                <stop offset="50%" stopColor="#F59E0B" />
                <stop offset="100%" stopColor="#F59E0B" stopOpacity="0" />
              </radialGradient>
            </defs>

            {/* Left Depth Labels */}
            <text x="16" y="46" fontSize="10" fill="#94A3B8" fontFamily="'Ubuntu Mono', monospace" fontWeight="700">
              NOW
            </text>
            <text x="16" y="136" fontSize="10" fill="#FBBF24" fontFamily="'Ubuntu Mono', monospace" fontWeight="700">
              MY MOVE
            </text>
            <text x="16" y="218" fontSize="10" fill="#64748B" fontFamily="'Ubuntu Mono', monospace" fontWeight="700">
              REPLIES
            </text>
            <text x="16" y="264" fontSize="9.5" fill="#475569" fontFamily="'Ubuntu Mono', monospace">
              PLY 3..20+
            </text>

            {/* Interactive Candidate Branches */}
            {CANDIDATES.map((cand) => {
              const isAct = cand.id === activeBranch;
              const isBest = cand.status === "best";
              const isPruned = cand.status === "pruned";
              const accent = isBest ? "#00E5B8" : isPruned ? "#FB7185" : "#F59E0B";

              return (
                <g
                  key={cand.id}
                  onMouseEnter={() => setSelectedBranch(cand.id)}
                  onClick={() => setSelectedBranch(cand.id)}
                  className="cursor-pointer"
                >
                  <line
                    x1="440"
                    y1="60"
                    x2={cand.x}
                    y2="112"
                    stroke={isAct ? accent : "#475569"}
                    strokeWidth={isAct ? 3.2 : 1.5}
                    opacity={isPruned && !isAct ? 0.35 : isAct ? 0.95 : 0.55}
                    className={isAct ? "anim-signal-flow" : undefined}
                  />

                  {cand.leaves.map((lx, lIdx) => {
                    const prunedLeaf = isPruned && lIdx >= 1;
                    return (
                      <g key={lx}>
                        <line
                          x1={cand.x}
                          y1="156"
                          x2={lx}
                          y2="206"
                          stroke={prunedLeaf ? "#64748B" : isAct ? accent : "#334155"}
                          strokeWidth={isAct && !prunedLeaf ? 2.2 : 1.2}
                          strokeDasharray={prunedLeaf ? "3 3" : undefined}
                          opacity={prunedLeaf ? 0.28 : isAct ? 0.9 : 0.45}
                        />
                        {[-22, 0, 22].map((dx) => (
                          <line
                            key={dx}
                            x1={lx}
                            y1="220"
                            x2={lx + dx}
                            y2="262"
                            stroke={prunedLeaf ? "#334155" : isBest && isAct ? "#00E5B8" : "#F59E0B"}
                            strokeWidth="1.1"
                            opacity={prunedLeaf ? 0.12 : isAct ? 0.48 : 0.16}
                          />
                        ))}
                        <circle
                          cx={lx}
                          cy="214"
                          r={isAct && !prunedLeaf ? 9.5 : 7.5}
                          fill={prunedLeaf ? "#1E293B" : isBest && isAct ? "#062B24" : "#271A07"}
                          stroke={prunedLeaf ? "#64748B" : accent}
                          strokeWidth={isAct ? 1.8 : 1.1}
                        />
                        <text
                          x={lx}
                          y="217.5"
                          textAnchor="middle"
                          fontSize="8"
                          fill={prunedLeaf ? "#94A3B8" : "#FEF3C7"}
                          fontFamily="'Ubuntu Mono', monospace"
                        >
                          {prunedLeaf ? "✕" : `R${lIdx + 1}`}
                        </text>
                      </g>
                    );
                  })}

                  <MiniBoardGlyph cx={cand.x} cy={132} size={38} accent={isAct ? accent : "#64748B"} dim={isPruned && !isAct} />

                  <rect
                    x={cand.x - 86}
                    y="158"
                    width="172"
                    height="24"
                    rx="7"
                    fill={isAct ? (isBest ? "#062B24" : isPruned ? "#3B0A18" : "#2B1B05") : "#0F172A"}
                    stroke={isAct ? accent : "#334155"}
                    strokeWidth="1.3"
                  />
                  <text
                    x={cand.x}
                    y="173.5"
                    textAnchor="middle"
                    fontSize="10"
                    fontWeight="700"
                    fill={isAct ? "#FFFFFF" : "#CBD5E1"}
                    fontFamily="'Ubuntu Mono', monospace"
                  >
                    {cand.move} ({cand.score})
                  </text>
                </g>
              );
            })}

            {/* Traveling Search Spark */}
            {(() => {
              const cand = CANDIDATES[activeBranch] ?? CANDIDATES[1];
              const localT = (sweep * 3) % 1;
              const px =
                localT < 0.5
                  ? 440 + (cand.x - 440) * (localT * 2)
                  : cand.x + (cand.leaves[1] - cand.x) * ((localT - 0.5) * 2);
              const py =
                localT < 0.5
                  ? 46 + (132 - 46) * (localT * 2)
                  : 132 + (214 - 132) * ((localT - 0.5) * 2);
              return (
                <g pointerEvents="none">
                  <circle cx={px} cy={py} r="14" fill="url(#search-spark)" />
                  <circle cx={px} cy={py} r="3.8" fill="#FFFFFF" />
                </g>
              );
            })()}

            {/* Root Current Board */}
            <MiniBoardGlyph cx={440} cy={38} size={42} accent="#FBBF24" />
            <rect x="470" y="25" width="118" height="26" rx="8" fill="#1E293B" stroke="#FBBF24" strokeWidth="1.4" />
            <text x="529" y="41.5" textAnchor="middle" fontSize="10" fontWeight="700" fill="#FEF3C7" fontFamily="'Ubuntu Mono', monospace">
              CURRENT BOARD
            </text>

            <text x="440" y="276" textAnchor="middle" fontSize="10" fill="#94A3B8" fontFamily="'Ubuntu Mono', monospace">
              Branches multiply exponentially — testing millions of future boards before picking Move 1
            </text>
          </svg>
        </div>
        <div className="sm:hidden text-center text-[10px] font-mono-code text-slate-500 -mt-1.5">
          ← Swipe diagram horizontally to inspect branches →
        </div>

        {/* Interactive Branch Selector & Live Readout Footer */}
        <div className="shrink-0 flex flex-wrap items-center justify-between gap-2 text-xs px-1">
          <div className="flex items-center gap-2 text-slate-300">
            <GitBranch className="w-4 h-4 text-amber-300 shrink-0" />
            <span>
              <strong className="font-mono-code text-amber-300">{activeInfo.move}:</strong> {activeInfo.desc}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {CANDIDATES.map((c) => (
              <button
                key={c.id}
                onClick={() => setSelectedBranch(c.id)}
                className={`px-2.5 py-1 rounded-lg text-[11px] font-mono-code font-semibold border transition cursor-pointer ${
                  activeBranch === c.id
                    ? "bg-amber-400/20 border-amber-400/60 text-amber-200"
                    : "bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200"
                }`}
              >
                {c.move}
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
