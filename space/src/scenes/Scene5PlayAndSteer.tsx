import React, { useEffect, useState } from "react";
import {
  Sliders,
  Gamepad2,
  RotateCcw,
  CheckCircle2,
  XCircle,
  ArrowRight,
  Lightbulb,
  Trophy,
  Zap,
} from "lucide-react";
import type { ShowcasePuzzle } from "../types";
import { ChessStage } from "../components/ChessStage";
import { useInteractivePuzzle } from "../utils/InteractivePuzzleEngine";

interface Props {
  puzzles: ShowcasePuzzle[];
  alpha: number;
  strengths: number[];
  activeVisual: string;
  cueProgress: number;
  isPlaying: boolean;
  initialTab?:"steer" |"play";
  solvedPuzzleIds: string[];
  onPuzzleSolved: (puzzleId: string) => void;
  onAlphaChange: (a: number) => void;
  onPauseMovie: () => void;
}

export const Scene5PlayAndSteer: React.FC<Props> = ({
  puzzles,
  alpha,
  strengths,
  activeVisual,
  cueProgress,
  isPlaying,
  initialTab = "steer",
  solvedPuzzleIds,
  onPuzzleSolved,
  onAlphaChange,
  onPauseMovie,
}) => {
  const [tab, setTab] = useState<"steer" |"play">(initialTab);
  const [puzzleIdx, setPuzzleIdx] = useState(0);
  const [manualSteer, setManualSteer] = useState(false);
  const [manualPvStep, setManualPvStep] = useState(0);
  const [replayNonce, setReplayNonce] = useState(0);

  useEffect(() => {
    setTab(initialTab);
  }, [initialTab]);

  useEffect(() => {
    if (isPlaying) {
      setTab("steer");
      setManualSteer(false);
      setPuzzleIdx(0);
    }
  }, [isPlaying]);

  useEffect(() => {
    if (manualSteer || tab !== "steer") return;
    if (activeVisual === "s5_dial") {
      onAlphaChange(0.0);
    } else if (
      activeVisual === "s5_flip" ||
      activeVisual === "s5_m1" ||
      activeVisual === "s5_m2" ||
      activeVisual === "s5_m3"
    ) {
      onAlphaChange(-0.5);
    }
  }, [activeVisual, manualSteer, tab, onAlphaChange]);

  const playableList = puzzles.slice(0, 8);
  const puzzle = playableList[puzzleIdx] ?? playableList[0];

  // Smooth step through -0.25 -> -0.5 during early s5_flip so viewers see the dial physically sweep!
  const effectiveAlpha =
    tab === "steer" && !manualSteer
      ? activeVisual === "s5_dial"
        ? 0.0
        : activeVisual === "s5_flip" && isPlaying && cueProgress < 0.28
          ? -0.25
          : -0.5
      : alpha;

  const evalCur = puzzle.by_alpha[`${effectiveAlpha}`] ?? puzzle.by_alpha["0"];
  const evalZero = puzzle.by_alpha["0"];
  const isSteerSolved = evalCur.pv_solved;

  const play = useInteractivePuzzle(puzzle, tab === "play", onPuzzleSolved);

  useEffect(() => {
    if (tab !== "steer" || !manualSteer) return;
    setManualPvStep(0);
    if (!isSteerSolved) return;
    const timers: number[] = [];
    for (let s = 1; s <= puzzle.solution_uci.length; s++) {
      timers.push(window.setTimeout(() => setManualPvStep(s), 1450 * s));
    }
    return () => timers.forEach((id) => window.clearTimeout(id));
  }, [tab, manualSteer, isSteerSolved, puzzleIdx, effectiveAlpha, replayNonce, puzzle.solution_uci.length]);

  const isAudioBlunderDemo = tab === "steer" && !manualSteer && activeVisual === "s5_dial";
  const audioBlunderMoved = isAudioBlunderDemo && cueProgress >= 0.58;

  const audioWinStep =
    activeVisual === "s5_m1"
      ? 1
      : activeVisual === "s5_m2"
        ? 2
        : activeVisual === "s5_m3"
          ? 3
          : 0;

  const boardMovesUci = isAudioBlunderDemo ? [evalZero.top_uci] : puzzle.solution_uci;
  const boardStep =
    tab === "play"
      ? play.ply
      : manualSteer
        ? manualPvStep
        : isAudioBlunderDemo
          ? audioBlunderMoved
            ? 1
            : 0
          : audioWinStep;
  const boardMoveTone: "teal" |"coral" |"gold" = isAudioBlunderDemo ? "coral" : "teal";

  const handleUserAlpha = (val: number) => {
    onPauseMovie();
    setTab("steer");
    setManualSteer(true);
    onAlphaChange(val);
  };

  const handleUserPuzzle = (idx: number) => {
    onPauseMovie();
    setManualSteer(true);
    setPuzzleIdx(idx);
    setManualPvStep(0);
  };

  const sliderIdx = Math.max(0, strengths.indexOf(effectiveAlpha));
  const solSan = puzzle.solution_san[0];
  const blunderSan = evalZero.top_san;

  const boardArrows =
    tab === "play"
      ? play.hintArrowUci
        ? [{ uci: play.hintArrowUci, color: "gold" as const, dashed: true }]
        : []
      : boardStep === 0
        ? [
            ...(!isSteerSolved ? [{ uci: puzzle.solution_uci[0], color: "gold" as const, dashed: true }] : []),
            { uci: evalCur.top_uci, color: isSteerSolved ? ("teal" as const) : ("coral" as const) },
          ]
        : [];

  const boardCallout =
    tab === "play"
      ? play.isSolved
        ? { text: `Checkmate! You Solved ${solSan}!!`, tone: "teal" as const }
        : {
            text: `Your Turn (${puzzle.turn === "w" ? "White" : "Black"}) — Click piece to move`,
            tone: "gold" as const,
          }
      : isSteerSolved
        ? {
            text:
              boardStep === puzzle.solution_uci.length
                ? `Checkmate Recovered! ${puzzle.solution_san.join(" ")}`
                : `Solved! Playing ${solSan}!!`,
            tone: "teal" as const,
          }
        : {
            text: `Blocked by Safety Habit → ${evalCur.top_san}`,
            tone: "coral" as const,
          };

  const solvedInArcade = playableList.filter((p) => solvedPuzzleIds.includes(p.puzzle_id)).length;

  // Circuit schematic visual tone reacting dynamically to alpha
  const injectColor =
    effectiveAlpha < 0 ? "#00E5B8" : effectiveAlpha > 0 ? "#FB7185" : "#94A3B8";
  const ffnColor = isSteerSolved ? "#00E5B8" : effectiveAlpha > 0 ? "#F43F5E" : "#F59E0B";

  return (
    <div className="w-full lg:h-full lg:flex-1 lg:min-h-0 flex flex-col gap-3 pb-3 lg:pb-0 animate-fade-in">
      {/* Header + 8 Playable Puzzle Chips */}
      <div className="shrink-0 flex flex-col lg:flex-row lg:items-center justify-between gap-2">
        <div>
          <span className="text-[11px] font-mono-code uppercase tracking-widest text-teal-400">
            Scene 7 of 10 · Interactive Puzzle Lab &amp; Layer 13 Dial
          </span>
          <h2 className="text-xl sm:text-2xl xl:text-3xl font-editorial font-semibold text-[#FAF7F0] leading-tight">
            {tab === "play"
              ? "Can You Solve What Unsteered Leela Missed?"
              : "One Surgical Vector at Layer 13 Restores the Checkmate"}
          </h2>
        </div>

        <div className="flex flex-nowrap overflow-x-auto sm:flex-wrap items-center gap-1.5 pb-0.5 sm:pb-0">
          {playableList.map((p, idx) => {
            const done = solvedPuzzleIds.includes(p.puzzle_id);
            return (
              <button
                key={p.puzzle_id}
                onClick={() => handleUserPuzzle(idx)}
                className={`shrink-0 inline-flex items-center gap-1 px-2.5 py-1.5 sm:py-1 rounded-lg text-xs font-mono-code border transition cursor-pointer ${
                  idx === puzzleIdx
                    ? "bg-teal-500/20 border-teal-400 text-teal-200"
                    : done
                      ? "bg-emerald-950/50 border-emerald-500/40 text-emerald-300"
                      : "bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200"
                }`}
                title={`Puzzle ${p.puzzle_id} · Rating ${p.rating} · ${p.turn === "w" ? "White" : "Black"}`}
              >
                {p.solution_san[0]}
                {done && <CheckCircle2 className="w-3 h-3 text-emerald-400" />}
              </button>
            );
          })}
        </div>
      </div>

      {/* Main Full-Height Equal-Column Split Grid */}
      <div className="lg:flex-1 lg:min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-4 lg:gap-5 items-stretch">
        <div className="lg:col-span-5 lg:h-full lg:min-h-0 rounded-2xl border border-slate-800/80 bg-[#0A0F1A]/80 p-3 sm:p-4 flex flex-col justify-between items-center gap-2.5">
          <div className="lg:flex-1 lg:min-h-0 w-full flex items-center justify-center">
            <div className="w-full max-w-[330px] sm:max-w-[420px] lg:max-w-[min(470px,58vh)]">
              <ChessStage
                baseFen={puzzle.fen}
                movesUci={boardMovesUci}
                moveStep={boardStep}
                flipped={puzzle.turn === "b"}
                moveTone={boardMoveTone}
                arrows={boardArrows}
                pulseSquare={
                  (tab === "play" && play.isSolved) ||
                  (tab === "steer" && isSteerSolved && boardStep === puzzle.solution_uci.length)
                    ? { sq: puzzle.solution_uci[puzzle.solution_uci.length - 1].slice(2, 4), color: "teal" }
                    : null
                }
                callout={boardCallout}
                interactive={tab === "play"}
                selectedSquare={play.selectedSquare}
                legalTargetSquares={play.legalTargetSquares}
                hintSquare={play.hintSquare}
                wrongMoveSquare={play.wrongMoveSquare}
                onSquareClick={play.handleSquareClick}
              />
            </div>
          </div>

          <div className="shrink-0 flex items-center justify-between w-full text-xs font-mono-code text-slate-400 px-1 pt-1 border-t border-slate-800/60">
            <span>
              Puzzle <strong className="text-slate-200">{puzzle.puzzle_id}</strong> · Elo{" "}
              <strong className="text-slate-200">{puzzle.rating}</strong> ·{" "}
              {puzzle.turn === "w" ? "White" : "Black"} to move
            </span>
            {tab === "steer" && isSteerSolved && (
              <button
                onClick={() => {
                  onPauseMovie();
                  setManualSteer(true);
                  setReplayNonce((n) => n + 1);
                }}
                className="inline-flex items-center gap-1 text-teal-300 hover:text-teal-200 cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" /> Replay Mate
              </button>
            )}
          </div>
        </div>

        {/* RIGHT: Mode Switcher + Full-Height Layer 13 Dial OR Playable Arcade */}
        <div className="lg:col-span-7 lg:h-full lg:min-h-0 flex flex-col gap-3">
          <div className="shrink-0 grid grid-cols-2 gap-2 bg-slate-900/90 p-1 rounded-xl border border-slate-800">
            <button
              onClick={() => setTab("steer")}
              className={`inline-flex items-center justify-center gap-1.5 sm:gap-2 px-2 py-2 sm:py-1.5 rounded-lg text-xs sm:text-sm font-bold transition cursor-pointer ${
                tab === "steer"
                  ? "bg-teal-400 text-slate-950 shadow-md"
                  : "text-slate-300 hover:text-white hover:bg-slate-800/70"
              }`}
            >
              <Sliders className="w-4 h-4 shrink-0" />
              <span className="sm:hidden">Steer L13 Dial</span>
              <span className="hidden sm:inline">Steer Layer 13 Dial</span>
            </button>
            <button
              onClick={() => {
                onPauseMovie();
                setTab("play");
              }}
              className={`inline-flex items-center justify-center gap-1.5 sm:gap-2 px-2 py-2 sm:py-1.5 rounded-lg text-xs sm:text-sm font-bold transition cursor-pointer ${
                tab === "play"
                  ? "bg-teal-400 text-slate-950 shadow-md"
                  : "text-teal-300 hover:bg-teal-500/15"
              }`}
            >
              <Gamepad2 className="w-4 h-4 shrink-0" />
              <span className="sm:hidden">Play ({solvedInArcade}/8)</span>
              <span className="hidden sm:inline">Play Puzzles Yourself ({solvedInArcade}/8)</span>
            </button>
          </div>

          {tab === "play" ? (
            <div className="lg:flex-1 lg:min-h-0 flex flex-col justify-between rounded-2xl border border-teal-500/35 bg-[#0D1320]/95 p-4 sm:p-5 gap-4 shadow-2xl">
              <div className="grid grid-cols-3 gap-2.5 text-center font-mono-code">
                <div className="rounded-xl bg-teal-500/10 border border-teal-400/35 p-2.5">
                  <div className="text-[10px] text-teal-300 uppercase flex items-center justify-center gap-1">
                    <Trophy className="w-3 h-3" /> You
                  </div>
                  <div className="text-xl font-bold text-white mt-0.5">{solvedInArcade} / 8</div>
                </div>
                <div className="rounded-xl bg-rose-500/10 border border-rose-500/30 p-2.5">
                  <div className="text-[10px] text-rose-300 uppercase">Normal Leela</div>
                  <div className="text-xl font-bold text-rose-300 mt-0.5">0 / 8</div>
                </div>
                <div className="rounded-xl bg-emerald-500/10 border border-emerald-500/30 p-2.5">
                  <div className="text-[10px] text-emerald-300">STEERED (α = -0.5)</div>
                  <div className="text-xl font-bold text-emerald-300 mt-0.5">8 / 8</div>
                </div>
              </div>

              <div
                className={`rounded-xl border p-4 text-sm leading-relaxed transition-all ${
                  play.feedbackTone === "solved"
                    ? "bg-emerald-950/55 border-emerald-400/60 text-emerald-100"
                    : play.feedbackTone === "leela_trap"
                      ? "bg-amber-950/55 border-amber-400/60 text-amber-100"
                      : play.feedbackTone === "wrong"
                        ? "bg-rose-950/45 border-rose-400/55 text-rose-100"
                        : play.feedbackTone === "correct"
                          ? "bg-teal-950/45 border-teal-400/55 text-teal-100"
                          : "bg-slate-900/80 border-slate-800 text-slate-200"
                }`}
              >
                {play.feedbackText}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    onClick={play.triggerHint}
                    disabled={play.isSolved}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-amber-500/15 hover:bg-amber-500/25 border border-amber-400/40 text-amber-200 text-xs font-semibold disabled:opacity-35 transition cursor-pointer"
                  >
                    <Lightbulb className="w-3.5 h-3.5" />
                    {play.hintLevel === 0 ? "Hint: Show Piece" : "Hint: Show Move"}
                  </button>
                  <button
                    onClick={play.resetPuzzle}
                    className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700 text-slate-300 text-xs font-medium transition cursor-pointer"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    Reset
                  </button>
                  <button
                    onClick={() => setTab("steer")}
                    className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700 text-teal-300 text-xs font-medium transition cursor-pointer"
                  >
                    Compare vs. Steered Leela
                  </button>
                </div>

                <button
                  onClick={() => handleUserPuzzle((puzzleIdx + 1) % playableList.length)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-teal-500 hover:bg-teal-400 text-slate-950 font-bold text-xs transition cursor-pointer"
                >
                  Next Puzzle
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          ) : (
            <div className="lg:flex-1 lg:min-h-0 flex flex-col justify-between rounded-2xl border border-slate-800 bg-[#0D1320]/95 p-3.5 sm:p-4 gap-3 shadow-2xl">
              {/* Animated Layer-13 Activation Steering Circuit Schematic */}
              <div className="rounded-xl border border-slate-800/90 bg-[#070B12] px-2.5 py-1.5">
                <svg viewBox="0 0 540 54" className="w-full h-auto select-none">
                  {/* Flowing conduit from L13 -> Inject -> Final FFN -> Policy */}
                  <line x1="94" y1="27" x2="210" y2="27" stroke="#38BDF8" strokeWidth="2.4" className="anim-signal-flow" />
                  <line x1="238" y1="27" x2="318" y2="27" stroke={injectColor} strokeWidth="2.8" className="anim-signal-flow" />
                  <line x1="422" y1="27" x2="458" y2="27" stroke={ffnColor} strokeWidth="2.8" className="anim-signal-flow" />

                  {/* Layer 13 Box */}
                  <rect x="6" y="9" width="88" height="36" rx="9" fill="#0F172A" stroke="#38BDF8" strokeWidth="1.5" />
                  <text x="50" y="25" textAnchor="middle" fontSize="9.5" fontWeight="700" fill="#BAE6FD" fontFamily="'Ubuntu Mono', monospace">
                    LAYER 13
                  </text>
                  <text x="50" y="38" textAnchor="middle" fontSize="8" fill="#64748B" fontFamily="'Ubuntu Mono', monospace">
                    h₁₃ (768-d)
                  </text>

                  {/* Injection Node (+ α · v̂) */}
                  <circle
                    cx="224"
                    cy="27"
                    r={effectiveAlpha !== 0 ? 14 : 12}
                    fill={effectiveAlpha < 0 ? "#062B24" : effectiveAlpha > 0 ? "#3B0A18" : "#1E293B"}
                    stroke={injectColor}
                    strokeWidth="2"
                  />
                  <text x="224" y="30.5" textAnchor="middle" fontSize="11" fontWeight="700" fill="#FFFFFF" fontFamily="'Ubuntu Mono', monospace">
                    +
                  </text>
                  <text x="155" y="13" textAnchor="middle" fontSize="8.5" fontWeight="700" fill={injectColor} fontFamily="'Ubuntu Mono', monospace">
                    α = {effectiveAlpha > 0 ? `+${effectiveAlpha}` : effectiveAlpha} · ‖h₁₃‖ · v̂
                  </text>
                  <text x="155" y="48" textAnchor="middle" fontSize="7.5" fill="#64748B" fontFamily="'Ubuntu Mono', monospace">
                    0 weights changed
                  </text>

                  {/* Final FFN Box */}
                  <rect
                    x="318"
                    y="7"
                    width="104"
                    height="40"
                    rx="9"
                    fill={isSteerSolved ? "#062B24" : "#2D1219"}
                    stroke={ffnColor}
                    strokeWidth="1.8"
                    className={!isSteerSolved ? "anim-alarm-pulse" : undefined}
                  />
                  <text x="370" y="24" textAnchor="middle" fontSize="9.5" fontWeight="700" fill="#FFFFFF" fontFamily="'Ubuntu Mono', monospace">
                    FINAL FFN
                  </text>
                  <text x="370" y="38" textAnchor="middle" fontSize="8" fill={ffnColor} fontFamily="'Ubuntu Mono', monospace">
                    {isSteerSolved ? "Alarm Quieted ✓" : effectiveAlpha > 0 ? "Max Paranoia!" : "Safety Veto!"}
                  </text>

                  {/* Output Policy Box */}
                  <rect
                    x="458"
                    y="9"
                    width="76"
                    height="36"
                    rx="9"
                    fill={isSteerSolved ? "#052E26" : "#2D1119"}
                    stroke={ffnColor}
                    strokeWidth="1.8"
                  />
                  <text x="496" y="25" textAnchor="middle" fontSize="9.5" fontWeight="700" fill={ffnColor} fontFamily="'Ubuntu Mono', monospace">
                    {evalCur.top_san}
                  </text>
                  <text x="496" y="38" textAnchor="middle" fontSize="8" fill="#CBD5E1" fontFamily="'Ubuntu Mono', monospace">
                    {((evalCur.top5[0]?.prob ?? 0) * 100).toFixed(1)}%
                  </text>
                </svg>
              </div>

              {/* Dial Header & Presets */}
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Sliders className="w-4 h-4 text-teal-400" />
                  <span className="text-sm font-semibold text-white">
                    Floor 13 Safety Alarm Volume (α)
                  </span>
                </div>
                <span
                  className={`px-3 py-0.5 rounded-full text-xs font-mono-code font-bold border ${
                    effectiveAlpha < 0
                      ? "bg-teal-500/15 border-teal-400/50 text-teal-300"
                      : effectiveAlpha > 0
                        ? "bg-rose-500/15 border-rose-400/50 text-rose-300"
                        : "bg-slate-800 border-slate-700 text-slate-300"
                  }`}
                >
                  α = {effectiveAlpha > 0 ? `+${effectiveAlpha}` : effectiveAlpha}
                </span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                {[
                  {
                    val: -0.5,
                    title: "Quiet Alarm (-0.5)",
                    sub: "Plays winning mate!",
                    activeCls: "bg-teal-500/20 border-teal-400 text-teal-200 shadow-lg shadow-teal-500/15",
                  },
                  {
                    val: 0.0,
                    title: "Normal Brain (0.0)",
                    sub: "Unsteered blunder",
                    activeCls: "bg-slate-800 border-slate-500 text-white",
                  },
                  {
                    val: 0.75,
                    title: "Max Paranoia (+0.75)",
                    sub: "Accuracy collapses",
                    activeCls: "bg-rose-500/20 border-rose-400 text-rose-200",
                  },
                ].map((btn) => (
                  <button
                    key={btn.val}
                    onClick={() => handleUserAlpha(btn.val)}
                    className={`p-2 rounded-xl border text-left transition cursor-pointer ${
                      effectiveAlpha === btn.val
                        ? btn.activeCls
                        : "bg-slate-900/80 border-slate-800 text-slate-400 hover:border-slate-600 hover:text-slate-200"
                    }`}
                  >
                    <div className="text-[11px] font-mono-code font-bold">{btn.title}</div>
                    <div className="text-[10px] opacity-80 mt-0.5">{btn.sub}</div>
                  </button>
                ))}
              </div>

              <div>
                <input
                  type="range"
                  min={0}
                  max={strengths.length - 1}
                  step={1}
                  value={sliderIdx}
                  onChange={(e) => handleUserAlpha(strengths[Number(e.target.value)])}
                  className="alpha-slider w-full bg-gradient-to-r from-teal-400/75 via-slate-700 to-rose-500/80"
                />
                <div className="flex justify-between text-[10px] font-mono-code text-slate-500 mt-1">
                  <span>-1.5 (Less Fear)</span>
                  <span className="text-teal-300 font-semibold">-0.5 Sweet Spot</span>
                  <span>0.0 Normal</span>
                  <span className="text-rose-300">+1.5 (More Fear)</span>
                </div>
              </div>

              {/* Live Morphing Top-4 Move Probability Race */}
              <div className="pt-2 border-t border-slate-800 space-y-1.5">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    {isSteerSolved ? (
                      <CheckCircle2 className="w-4 h-4 text-teal-400" />
                    ) : (
                      <XCircle className="w-4 h-4 text-rose-400" />
                    )}
                    <span className="text-xs sm:text-sm font-semibold text-white">
                      Live Top-4 Move Race · Leela Picks{" "}
                      <span className="font-mono-code text-teal-200">{evalCur.top_san}</span>
                    </span>
                  </div>
                  <span
                    className={`text-[10px] font-mono-code font-bold px-2.5 py-0.5 rounded-full ${
                      isSteerSolved ? "bg-teal-500/20 text-teal-300" : "bg-rose-500/20 text-rose-300"
                    }`}
                  >
                    {isSteerSolved ? "CHECKMATE RECOVERED" : "STILL BLOCKED"}
                  </span>
                </div>

                <div className="space-y-1">
                  {evalCur.top5.slice(0, 4).map((mv, rIdx) => {
                    const pct = mv.prob * 100;
                    const isWin = mv.is_solution;
                    const isBlunder = !isWin && mv.san === blunderSan;
                    return (
                      <div key={mv.uci} className="space-y-0.5">
                        <div className="flex items-center justify-between text-[11px] font-mono-code">
                          <span className="inline-flex items-center gap-1.5">
                            <span className="text-slate-500 w-4">#{rIdx + 1}</span>
                            <span
                              className={
                                isWin
                                  ? "text-teal-300 font-bold"
                                  : isBlunder
                                    ? "text-rose-300 font-semibold"
                                    : "text-slate-300"
                              }
                            >
                              {mv.san}
                            </span>
                            {isWin && (
                              <span className="inline-flex items-center gap-0.5 px-1.5 rounded bg-teal-500/15 text-teal-300 text-[9px]">
                                <Zap className="w-2.5 h-2.5" /> WINNING MATE
                              </span>
                            )}
                            {isBlunder && (
                              <span className="px-1.5 rounded bg-rose-500/15 text-rose-300 text-[9px]">
                                SAFE BLUNDER
                              </span>
                            )}
                          </span>
                          <span
                            className={`font-bold tabular-nums ${
                              isWin ? "text-teal-300" : isBlunder ? "text-rose-300" : "text-slate-400"
                            }`}
                          >
                            {pct.toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-2 rounded-full bg-slate-900 overflow-hidden border border-slate-800/80">
                          <div
                            className={`h-full rounded-full transition-all duration-500 ease-out ${
                              isWin
                                ? "bg-gradient-to-r from-teal-500 to-emerald-300 shadow-[0_0_12px_rgba(0,229,184,0.45)]"
                                : isBlunder
                                  ? "bg-gradient-to-r from-rose-600 to-rose-400"
                                  : "bg-slate-600/80"
                            }`}
                            style={{ width: `${Math.max(2, pct)}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
