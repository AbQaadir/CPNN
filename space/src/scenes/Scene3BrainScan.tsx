import React, { useEffect, useMemo, useState } from "react";
import {
  Brain,
  AlertOctagon,
  CheckCircle2,
  Activity,
  Building2,
  Cpu,
} from "lucide-react";
import type { ReproBundle, ShowcasePuzzle } from "../types";
import { ResidualTower3D } from "../components/ResidualTower3D";
import { ChessStage } from "../components/ChessStage";
import { clamp01, computePolylineLength, toSvgPath } from "../utils/motion";

interface Props {
  bundle: ReproBundle;
  /** 3 diverse real examples so viewer can inspect real internal Post-LN traces for each */
  examples: ShowcasePuzzle[];
  activeVisual: string;
  cueProgress: number;
  isPlaying: boolean;
  onPauseMovie: () => void;
  onSeekVisual?: (visual: string) => void;
}

export const Scene3BrainScan: React.FC<Props> = ({
  bundle,
  examples,
  activeVisual,
  cueProgress,
  isPlaying,
  onPauseMovie,
}) => {
  const [simpleMode, setSimpleMode] = useState(true);
  const [exIdx, setExIdx] = useState(0);
  const [manualLayerIdx, setManualLayerIdx] = useState<number | null>(null);

  useEffect(() => {
    if (isPlaying) {
      setManualLayerIdx(null);
      setExIdx(0);
    }
  }, [isPlaying, activeVisual]);

  const puzzle = examples[exIdx] ?? examples[0];
  const trace = puzzle.layer_trace;
  const solvedMask = useMemo(
    () => trace.map((t) => Boolean(t.tuned_solved || t.post_ln_solved)),
    [trace]
  );
  const solvedCount = solvedMask.filter(Boolean).length;
  const firstSolvedIdx = solvedMask.findIndex(Boolean);
  const lastSolvedIdx = solvedMask.lastIndexOf(true);

  // Smooth continuous audio-clock floor index (0..15)
  const audioDrivenFloat =
    activeVisual === "s3_analogy"
      ? 0
      : activeVisual === "s3_early"
        ? clamp01(cueProgress) * 2.4
        : activeVisual === "s3_eureka"
          ? 2.4 + clamp01(cueProgress) * 10.6
          : 13.5 + clamp01(cueProgress) * 1.5;

  const audioDrivenIdx = Math.max(0, Math.min(15, Math.round(audioDrivenFloat)));
  const layerIdx = manualLayerIdx ?? audioDrivenIdx;
  const cur = trace[layerIdx] ?? trace[trace.length - 1];
  const isSolvedHere = Boolean(cur.tuned_solved || cur.post_ln_solved);
  const isOverride = layerIdx >= 14 || (lastSolvedIdx >= 0 && layerIdx > lastSolvedIdx);

  const handleManualLayer = (idx: number) => {
    onPauseMovie();
    setManualLayerIdx(idx);
  };

  const handleSwitchPuzzle = (idx: number) => {
    onPauseMovie();
    setExIdx(idx);
    const nextTrace = examples[idx]?.layer_trace ?? [];
    const midSolved = nextTrace.findIndex((t) => t.tuned_solved || t.post_ln_solved);
    setManualLayerIdx(midSolved >= 0 ? midSolved : 14);
  };

  const activeTone: "slate" |"teal" |"coral" = isOverride
    ? "coral"
    : isSolvedHere
      ? "teal"
      : "slate";

  const blunderUci = puzzle.by_alpha["0"].top_uci;
  const blunderSan = puzzle.by_alpha["0"].top_san;
  const blunderFinalPct = (puzzle.by_alpha["0"].top5[0]?.prob ?? 0.4) * 100;
  const solUci = puzzle.solution_uci[0];
  const solSan = puzzle.solution_san[0];

  const boardArrowUci = isSolvedHere ? solUci : layerIdx === 15 ? blunderUci : cur.top_uci;
  const boardArrowColor = isSolvedHere
    ? ("teal" as const)
    : isOverride
      ? ("coral" as const)
      : ("gold" as const);

  // Caution meter (0 = boldest at -23 cp, 100 = most cautious at +3 cp)
  const cpVal = bundle.figure6.preferences.threats_opponent_ph.means_cp[layerIdx] ?? 0;
  const cautionPct = Math.max(4, Math.min(96, ((cpVal + 23) / 26) * 100));

  // Real Post-LN Logit Lens SVG Trajectory (ZERO hardcoded values!)
  const W = 456;
  const H = 114;
  const padL = 28;
  const padR = 12;
  const padT = 18;
  const padB = 20;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const xAt = (i: number) => padL + (i / 15) * plotW;

  const { matePts, blunderPts, yMaxPct, mateLen, blunderLen, peakStep } = useMemo(() => {
    const rawSol = trace.map((s) => s.sol_prob_pct);
    const rawBlu = trace.map((s, i) =>
      typeof s.blunder_prob_pct === "number" ? s.blunder_prob_pct : i === 15 ? blunderFinalPct : 0
    );
    const peakVal = Math.max(50, ...rawSol, ...rawBlu);
    const ceilPct = Math.min(100, Math.ceil(peakVal / 10) * 10 + 5);
    const yAt = (pct: number) => padT + (1 - clamp01(pct / ceilPct)) * plotH;

    const mPts = rawSol.map((v, i): [number, number] => [xAt(i), yAt(v)]);
    const bPts = rawBlu.map((v, i): [number, number] => [xAt(i), yAt(v)]);
    const peak = trace.reduce((best, s) => (s.sol_prob_pct > best.sol_prob_pct ? s : best), trace[0]);
    return {
      matePts: mPts,
      blunderPts: bPts,
      yMaxPct: ceilPct,
      mateLen: computePolylineLength(mPts),
      blunderLen: computePolylineLength(bPts),
      peakStep: peak,
    };
  }, [trace, blunderFinalPct]);

  // Progressive stroke reveal up to active floor (manual click reveals full curve with active playhead!)
  const revealFrac = manualLayerIdx !== null ? 1 : clamp01(Math.max(0.06, audioDrivenFloat / 15));
  const matePartialLen = useMemo(
    () => computePolylineLength(matePts.slice(0, Math.max(2, layerIdx + 1))),
    [matePts, layerIdx]
  );
  const activeDrawFrac = manualLayerIdx !== null ? 1 : clamp01(matePartialLen / mateLen);

  // Shaded area under winning-move probability curve up to layerIdx
  const areaPts = matePts.slice(0, Math.max(1, layerIdx + 1));
  const areaPath =
    areaPts.length >= 2
      ? `${toSvgPath(areaPts)} L ${areaPts[areaPts.length - 1][0].toFixed(1)},${(H - padB).toFixed(1)} L ${areaPts[0][0].toFixed(1)},${(H - padB).toFixed(1)} Z`
      : "";

  const floorDisplay =
    cur.label === "Input"
      ? simpleMode
        ? "Ground Lobby"
        : "Input Embedding"
      : cur.label === "Final"
        ? simpleMode
          ? "Top Floor (Final Output)"
          : "Final Output (Layer 14 / Final FFN)"
        : simpleMode
          ? `Floor ${cur.label} of 15`
          : `Layer ${cur.label} (encoder${cur.label}/ln2)`;

  const curBlunderPct =
    typeof cur.blunder_prob_pct === "number" ? cur.blunder_prob_pct : layerIdx === 15 ? blunderFinalPct : 0;

  return (
    <div className="w-full lg:h-full lg:flex-1 lg:min-h-0 flex flex-col gap-3 pb-3 lg:pb-0 animate-fade-in">
      {/* Slim Header + 3-Puzzle Switcher + Simple/Technical Toggle */}
      <div className="shrink-0 flex flex-col lg:flex-row lg:items-center justify-between gap-2">
        <div>
          <span className="text-[11px] font-mono-code uppercase tracking-widest text-teal-400">
            Scene 5 of 10 · {simpleMode ? "Inside Leela's 15-Floor Brain" : "Real Post-LN Zero-Ablation Logit Lens"}
          </span>
          <h2 className="text-xl sm:text-2xl xl:text-3xl font-editorial font-semibold text-[#FAF7F0] leading-tight">
            {simpleMode
              ? "Think of Leela's Brain as a 15-Floor Thinking Building"
              : "Post-LN Logit Lens Readout Across All 16 Residual Cuts"}
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <div className="flex items-center gap-1 bg-slate-900/90 p-0.5 rounded-xl border border-slate-800">
            {examples.map((ex, i) => (
              <button
                key={ex.puzzle_id}
                onClick={() => handleSwitchPuzzle(i)}
                className={`px-2.5 py-1 rounded-lg text-[11px] font-mono-code font-semibold transition cursor-pointer ${
                  i === exIdx
                    ? "bg-teal-500/20 text-teal-200 border border-teal-400/50"
                    : "text-slate-400 hover:text-slate-200 border border-transparent"
                }`}
                title={`Inspect real Post-LN Logit Lens scan for ${ex.solution_san[0]}`}
              >
                {ex.solution_san[0]}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-0.5 bg-slate-900 p-0.5 rounded-xl border border-slate-700/80">
            <button
              onClick={() => setSimpleMode(true)}
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-semibold transition cursor-pointer ${
                simpleMode ? "bg-teal-400 text-slate-950" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Building2 className="w-3 h-3" />
              Simple
            </button>
            <button
              onClick={() => setSimpleMode(false)}
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-semibold transition cursor-pointer ${
                !simpleMode ? "bg-sky-400 text-slate-950" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Cpu className="w-3 h-3" />
              Technical
            </button>
          </div>
        </div>
      </div>

      {/* Main Equal-Height Full-Stage 2-Column Console (Exact Pixel Top & Bottom Alignment on lg+!) */}
      <div className="lg:flex-1 lg:min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-4 items-stretch">
        {/* LEFT (6 cols): Full-Height 3D 15-Floor Building (explicit height on mobile, ResizeObserver fills lg+!) */}
        <div className="lg:col-span-6 h-[310px] sm:h-[370px] lg:h-full lg:min-h-0">
          <ResidualTower3D
            key={`${puzzle.puzzle_id}-${simpleMode}`}
            bundle={bundle}
            selectedLayerIdx={layerIdx}
            onSelectLayer={handleManualLayer}
            alpha={0}
            movieMode
            activeTone={activeTone}
            solvedMask={solvedMask}
            simpleMode={simpleMode}
            heightClass=""
          />
        </div>

        {/* RIGHT (6 cols): Mind-Reader Board + Full-Flex Real Post-LN Probability Wave */}
        <div className="lg:col-span-6 lg:h-full lg:min-h-0 flex flex-col gap-3">
          {/* Top Half: Mind-Reader Board + Live Telemetry Card */}
          <div className="shrink-0 grid grid-cols-1 sm:grid-cols-12 gap-4 items-center rounded-2xl border border-slate-800/90 bg-[#0D1320]/95 p-4 shadow-xl">
            <div className="sm:col-span-5 max-w-[215px] w-full mx-auto">
              <ChessStage
                baseFen={puzzle.fen}
                flipped={puzzle.turn === "b"}
                compact
                arrows={[
                  { uci: boardArrowUci, color: boardArrowColor },
                  ...(isOverride ? [{ uci: solUci, color: "gold" as const, dashed: true }] : []),
                ]}
                pulseSquare={
                  isSolvedHere
                    ? { sq: solUci.slice(2, 4), color: "teal" }
                    : isOverride
                      ? { sq: blunderUci.slice(2, 4), color: "coral" }
                      : null
                }
              />
            </div>

            <div className="sm:col-span-7 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <div className="inline-flex items-center gap-1.5 min-w-0">
                  {isOverride ? (
                    <AlertOctagon className="w-4 h-4 text-rose-400 shrink-0" />
                  ) : isSolvedHere ? (
                    <CheckCircle2 className="w-4 h-4 text-teal-300 shrink-0" />
                  ) : (
                    <Brain className="w-4 h-4 text-slate-400 shrink-0" />
                  )}
                  <span className="font-mono-code text-[11px] font-bold text-white truncate">
                    {floorDisplay}
                  </span>
                </div>
                <span
                  className={`px-2 py-0.5 rounded-full text-[10px] font-mono-code font-bold shrink-0 ${
                    isOverride
                      ? "bg-rose-500/20 text-rose-200 border border-rose-500/40 anim-alarm-pulse"
                      : isSolvedHere
                        ? "bg-teal-500/20 text-teal-200 border border-teal-400/40"
                        : "bg-slate-800 text-slate-300 border border-slate-700"
                  }`}
                >
                  {isOverride
                    ? simpleMode
                      ? "FFN VETO!"
                      : "OVERRIDE"
                    : isSolvedHere
                      ? simpleMode
                        ? "FOUND MATE!"
                        : "SOLVED #1"
                      : simpleMode
                        ? "READING"
                        : "PARSING"}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-2 font-mono-code">
                <div className="rounded-xl bg-slate-900/90 border border-slate-800 p-2">
                  <div className="text-[10px] text-slate-400 uppercase">
                    {simpleMode ? `${solSan} Confidence` : `P(${solSan})`}
                  </div>
                  <div className="text-lg font-bold text-teal-300 mt-0.5 tabular-nums">
                    {cur.sol_prob_pct.toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-xl bg-slate-900/90 border border-slate-800 p-2">
                  <div className="text-[10px] text-slate-400 uppercase">
                    {simpleMode ? `${blunderSan} Blunder` : `P(${blunderSan})`}
                  </div>
                  <div
                    className={`text-lg font-bold mt-0.5 tabular-nums ${
                      curBlunderPct >= cur.sol_prob_pct ? "text-rose-300" : "text-slate-400"
                    }`}
                  >
                    {curBlunderPct.toFixed(1)}%
                  </div>
                </div>
              </div>

              {/* Plain-English Bold <-> Play-Safe Caution Meter */}
              <div className="space-y-1">
                <div className="flex justify-between text-[10px] font-mono-code">
                  <span className="text-teal-300">Bold Tactician</span>
                  <span className="text-slate-400">
                    {simpleMode ? "Floor Safety Mood" : `Δc = ${cpVal >= 0 ? "+" : ""}${cpVal.toFixed(1)} cp`}
                  </span>
                  <span className="text-amber-300">Play Safe</span>
                </div>
                <div className="h-2 rounded-full bg-gradient-to-r from-teal-500/45 via-slate-700 to-amber-500/55 relative">
                  <div
                    className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3.5 h-3.5 rounded-full bg-white border-2 border-slate-950 shadow-md transition-all duration-300"
                    style={{ left: `${cautionPct}%` }}
                  />
                </div>
              </div>
            </div>
          </div>

          {/* Bottom Half: REAL Animated Post-LN Logit Lens Probability Curve (Stretches to Align With 3D Tower!) */}
          <div className="lg:flex-1 lg:min-h-0 flex flex-col rounded-2xl border border-slate-800/90 bg-[#0D1320]/95 p-3.5 sm:p-4 shadow-xl gap-2">
            <div className="shrink-0 flex flex-wrap items-center justify-between text-xs gap-2">
              <span className="inline-flex items-center gap-1.5 font-semibold text-white min-w-0">
                <Activity className="w-3.5 h-3.5 text-teal-400 shrink-0" />
                <span className="truncate">
                  {simpleMode
                    ? `Thought Scan: ${solSan} peaks ${peakStep.sol_prob_pct.toFixed(0)}% (${solvedCount} floors)`
                    : `Post-LN Logit Lens P(move) · ${puzzle.puzzle_id}`}
                </span>
              </span>
              <div className="flex items-center gap-2.5 text-[10.5px] font-mono-code shrink-0">
                <span className="text-teal-300">— {solSan}</span>
                <span className="text-rose-300">- - {blunderSan}</span>
              </div>
            </div>

            <div className="h-[195px] sm:h-[225px] lg:h-auto lg:flex-1 lg:min-h-0 w-full flex items-center">
              <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="xMidYMid meet" className="w-full h-full overflow-visible select-none">
              <defs>
                <linearGradient id="mate-area-fill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#00E5B8" stopOpacity="0.28" />
                  <stop offset="100%" stopColor="#00E5B8" stopOpacity="0.01" />
                </linearGradient>
              </defs>

              {/* 3 Computational Phases background bands */}
              <rect x={xAt(0)} y={padT} width={xAt(6) - xAt(0)} height={plotH} fill="rgba(148,163,184,0.05)" rx="3" />
              <rect x={xAt(6)} y={padT} width={xAt(11) - xAt(6)} height={plotH} fill="rgba(0,229,184,0.05)" rx="3" />
              <rect
                x={xAt(13.5)}
                y={padT}
                width={xAt(15) - xAt(13.5)}
                height={plotH}
                rx="4"
                fill={isOverride ? "rgba(244,63,94,0.22)" : "rgba(244,63,94,0.11)"}
                className={isOverride ? "anim-alarm-pulse" : undefined}
              />

              {/* Phase micro-headers */}
              <text x={(xAt(0) + xAt(6)) / 2} y={padT - 5} textAnchor="middle" fontSize="8" fill="#64748B" fontFamily="'Ubuntu Mono', monospace">
                Phase 1: Early
              </text>
              <text x={(xAt(6) + xAt(11)) / 2} y={padT - 5} textAnchor="middle" fontSize="8" fill="#5EEAD4" fontFamily="'Ubuntu Mono', monospace">
                Phase 2: Plateau
              </text>
              <text x={(xAt(12) + xAt(15)) / 2} y={padT - 5} textAnchor="middle" fontSize="8" fill="#FDA4AF" fontFamily="'Ubuntu Mono', monospace">
                Phase 3: FFN Veto
              </text>

              {/* Y-axis reference ticks */}
              {[0, Math.round(yMaxPct / 2), yMaxPct].map((pct) => {
                const y = padT + (1 - pct / yMaxPct) * plotH;
                return (
                  <g key={pct}>
                    <line x1={padL} x2={W - padR} y1={y} y2={y} stroke="#1E293B" strokeWidth="0.7" />
                    <text x={padL - 4} y={y + 3} textAnchor="end" fontSize="7.5" fill="#64748B" fontFamily="'Ubuntu Mono', monospace">
                      {pct}%
                    </text>
                  </g>
                );
              })}

              {/* Subtle ghost reference paths (full shape) */}
              <path d={toSvgPath(matePts)} fill="none" stroke="#00E5B8" strokeWidth="1.2" opacity="0.2" />
              <path d={toSvgPath(blunderPts)} fill="none" stroke="#FB7185" strokeWidth="1.2" opacity="0.2" />

              {/* Animated teal area fill under real winning move curve */}
              {areaPath && <path d={areaPath} fill="url(#mate-area-fill)" />}

              {/* Animated progressive stroke-drawn Blunder & Winning curves */}
              <path
                d={toSvgPath(blunderPts)}
                fill="none"
                stroke="#FB7185"
                strokeWidth="2.3"
                strokeDasharray={`${blunderLen} ${blunderLen}`}
                strokeDashoffset={blunderLen * (1 - revealFrac)}
                strokeLinecap="round"
              />
              <path
                d={toSvgPath(matePts)}
                fill="none"
                stroke="#00E5B8"
                strokeWidth="2.8"
                strokeDasharray={`${mateLen} ${mateLen}`}
                strokeDashoffset={mateLen * (1 - activeDrawFrac)}
                strokeLinecap="round"
              />

              {/* Live vertical elevator playhead */}
              <line
                x1={xAt(layerIdx)}
                x2={xAt(layerIdx)}
                y1={padT}
                y2={H - padB}
                stroke={isOverride ? "#FB7185" : "#FFFFFF"}
                strokeWidth="1.4"
                strokeDasharray="2 2"
              />

              {/* Glowing active markers on BOTH real curves */}
              <circle
                cx={matePts[layerIdx][0]}
                cy={matePts[layerIdx][1]}
                r="8"
                fill="#00E5B8"
                opacity="0.22"
              />
              <circle
                cx={matePts[layerIdx][0]}
                cy={matePts[layerIdx][1]}
                r="4.2"
                fill="#00E5B8"
                stroke="#FFFFFF"
                strokeWidth="1.6"
              />
              <circle
                cx={blunderPts[layerIdx][0]}
                cy={blunderPts[layerIdx][1]}
                r="3.8"
                fill="#FB7185"
                stroke="#FFFFFF"
                strokeWidth="1.4"
              />

              {/* Clickable layer labels */}
              {trace.map((step, i) => (
                <g key={step.layer} onClick={() => handleManualLayer(i)} className="cursor-pointer">
                  <rect x={xAt(i) - plotW / 32} y={padT} width={plotW / 16} height={plotH + 18} fill="transparent" />
                  <text
                    x={xAt(i)}
                    y={H - 4}
                    textAnchor="middle"
                    fontSize="8.5"
                    fontWeight={i === layerIdx ? "700" : "400"}
                    fill={i === layerIdx ? "#FFFFFF" : i >= 14 ? "#FDA4AF" : solvedMask[i] ? "#5EEAD4" : "#64748B"}
                    fontFamily="'Ubuntu Mono', monospace"
                  >
                    {step.label === "Input" ? "In" : step.label === "Final" ? "Fin" : step.label}
                  </text>
                </g>
              ))}
            </svg>
            </div>
          </div>
        </div>
      </div>

      {/* Bottom Interactive 16-Floor Filmstrip */}
      <div className="shrink-0 rounded-2xl border border-slate-800 bg-[#0D1320]/90 p-2.5">
        <div className="flex items-center justify-between text-[11px] font-mono-code text-slate-400 mb-1.5">
          <span>
            {simpleMode
              ? "Click any floor to pause & peek inside Leela's mind:"
              : "Click any layer cut (Input, encoder0..13, Final) to inspect:"}
          </span>
          {firstSolvedIdx >= 0 && (
            <span className="text-teal-300/90">
              Active: {cur.label}
            </span>
          )}
        </div>

        <div className="grid grid-cols-8 sm:grid-cols-16 gap-1.5">
          {trace.map((step, idx) => {
            const active = idx === layerIdx;
            const override = idx >= 14;
            const solved = solvedMask[idx];
            return (
              <button
                key={step.layer}
                onClick={() => handleManualLayer(idx)}
                className={`py-1 rounded-lg text-[11px] font-mono-code font-semibold border transition cursor-pointer ${
                  active
                    ? override
                      ? "bg-rose-500 text-white border-white scale-105 shadow-lg shadow-rose-500/40"
                      : solved
                        ? "bg-teal-400 text-slate-950 border-white scale-105 shadow-lg shadow-teal-400/40"
                        : "bg-slate-200 text-slate-950 border-white scale-105"
                    : override
                      ? "bg-rose-500/15 border-rose-500/40 text-rose-300 hover:bg-rose-500/25"
                      : solved
                        ? "bg-teal-500/15 border-teal-500/40 text-teal-300 hover:bg-teal-500/25"
                        : "bg-slate-900 border-slate-800 text-slate-500 hover:text-slate-300"
                }`}
              >
                {step.label === "Input" ? "In" : step.label === "Final" ? "Fin" : step.label}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};
