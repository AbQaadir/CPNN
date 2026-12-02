import React, { useEffect, useState } from "react";
import {
  ArrowRight,
  Gamepad2,
  Eye,
  Lightbulb,
  RotateCcw,
  AlertTriangle,
  CheckCircle2,
  Trophy,
} from "lucide-react";
import type { ShowcasePuzzle } from "../types";
import { type BoardArrow } from "../components/CinemaBoard";
import { ChessStage } from "../components/ChessStage";
import { useInteractivePuzzle } from "../utils/InteractivePuzzleEngine";

interface Props {
  /** 3 diverse real examples: [Queen Sac 17b4x, Rook Sac 6qcvN, Back-Rank 12Vtt] */
  examples: ShowcasePuzzle[];
  activeVisual: string;
  cueProgress: number;
  isPlaying: boolean;
  solvedPuzzleIds: string[];
  onPuzzleSolved: (puzzleId: string) => void;
  onPauseMovie: () => void;
  onSeekVisual: (visual: string) => void;
  onNextScene: () => void;
}

const EXAMPLE_LABELS = [
  { short: "1. Queen Sacrifice", motif: "Mate in 2 · White", badge: "Qxh7+!!", introCue: "s2_e1_intro" },
  { short: "2. Rook Sacrifice", motif: "Mate in 2 · Black", badge: "Rh2+!!", introCue: "s2_e2_intro" },
  { short: "3. Back-Rank Mate", motif: "Mate in 3 · White", badge: "Qxf8+!!", introCue: "s2_e3_intro" },
];

interface CueChoreography {
  exIdx: number;
  mode: "intro" |"win" |"blunder" |"try";
  winStep: number;
  pulseSq?: string;
}

const CUE_MAP: Record<string, CueChoreography> = {
  // Example 1: 17b4x — Qxh7+!! Kxh7 Rh3# vs blunder Qh5
  s2_e1_intro: { exIdx: 0, mode: "intro", winStep: 0, pulseSq: "h3" },
  s2_e1_m1: { exIdx: 0, mode: "win", winStep: 1 },
  s2_e1_m2: { exIdx: 0, mode: "win", winStep: 2 },
  s2_e1_m3: { exIdx: 0, mode: "win", winStep: 3, pulseSq: "h7" },
  s2_e1_blunder: { exIdx: 0, mode: "blunder", winStep: 0 },

  // Example 2: 6qcvN — Rh2+!! Kxh2 Qg2# vs blunder Qg3
  s2_e2_intro: { exIdx: 1, mode: "intro", winStep: 0, pulseSq: "g2" },
  s2_e2_m1: { exIdx: 1, mode: "win", winStep: 1 },
  s2_e2_m2: { exIdx: 1, mode: "win", winStep: 2 },
  s2_e2_m3: { exIdx: 1, mode: "win", winStep: 3, pulseSq: "h2" },
  s2_e2_blunder: { exIdx: 1, mode: "blunder", winStep: 0 },

  // Example 3: 12Vtt — Qxf8+!! Kxf8 Rd8+ Ne8 Rexe8# vs blunder Re3
  s2_e3_intro: { exIdx: 2, mode: "intro", winStep: 0, pulseSq: "d6" },
  s2_e3_m1: { exIdx: 2, mode: "win", winStep: 1 },
  s2_e3_m2: { exIdx: 2, mode: "win", winStep: 2 },
  s2_e3_m3: { exIdx: 2, mode: "win", winStep: 3 },
  s2_e3_m4: { exIdx: 2, mode: "win", winStep: 4 },
  s2_e3_m5: { exIdx: 2, mode: "win", winStep: 5, pulseSq: "f8" },
  s2_e3_blunder: { exIdx: 2, mode: "blunder", winStep: 0 },

  // Play invitation
  s2_try: { exIdx: 0, mode: "try", winStep: 0 },
};

const MOVE_CUES_BY_EX: string[][] = [
  ["s2_e1_m1","s2_e1_m2","s2_e1_m3"],
  ["s2_e2_m1","s2_e2_m2","s2_e2_m3"],
  ["s2_e3_m1","s2_e3_m2","s2_e3_m3","s2_e3_m4","s2_e3_m5"],
];

const BLUNDER_CUE_BY_EX = ["s2_e1_blunder","s2_e2_blunder","s2_e3_blunder"];

export const Scene2ThreeMysteries: React.FC<Props> = ({
  examples,
  activeVisual,
  cueProgress,
  isPlaying,
  solvedPuzzleIds,
  onPuzzleSolved,
  onPauseMovie,
  onSeekVisual,
  onNextScene,
}) => {
  const [playMode, setPlayMode] = useState(false);
  const [manualExIdx, setManualExIdx] = useState<number | null>(null);

  useEffect(() => {
    if (isPlaying) {
      setPlayMode(false);
      setManualExIdx(null);
    }
  }, [isPlaying]);

  const choreo: CueChoreography = CUE_MAP[activeVisual] ?? CUE_MAP.s2_e1_intro;
  const exIdx = playMode && manualExIdx !== null ? manualExIdx : choreo.exIdx;
  const puzzle = examples[exIdx] ?? examples[0];
  const evalZero = puzzle.by_alpha["0"];
  const blunderSan = evalZero.top_san;
  const blunderUci = evalZero.top_uci;
  const blunderProb = (evalZero.top5[0]?.prob ?? 0.35) * 100;
  const solSan = puzzle.solution_san[0];
  const solProb = evalZero.solution_prob * 100;

  const play = useInteractivePuzzle(puzzle, playMode, onPuzzleSolved);

  // During blunder cues: first 32% shows rewound board ("Now rewind..."), then slowly glides Leela's blunder!
  const isBlunderCue = !playMode && choreo.mode === "blunder";
  const blunderPieceMoved = isBlunderCue && (!isPlaying || cueProgress >= 0.32);

  // Exact movesUci + moveStep handed to ChessStage so EVERY move & blunder glides slowly!
  const activeMovesUci = playMode
    ? puzzle.solution_uci
    : isBlunderCue
      ? [blunderUci]
      : puzzle.solution_uci;

  const activeMoveStep = playMode
    ? play.ply
    : isBlunderCue
      ? blunderPieceMoved
        ? 1
        : 0
      : choreo.winStep;

  const activeMoveTone: "teal" |"coral" |"gold" = isBlunderCue ? "coral" : "teal";

  // Subtle arrows: only show ghost gold hint during blunder / intro (never clutter moving pieces!)
  const arrows: BoardArrow[] = playMode
    ? play.hintArrowUci
      ? [{ uci: play.hintArrowUci, color: "gold", dashed: true }]
      : []
    : isBlunderCue
      ? [{ uci: puzzle.solution_uci[0], color: "gold", dashed: true }]
      : choreo.mode === "intro"
        ? [{ uci: puzzle.solution_uci[0], color: "gold", dashed: true }]
        : [];

  const isCompleteCheckmate =
    !playMode && choreo.mode === "win" && choreo.winStep === puzzle.solution_uci.length;

  const callout = playMode
    ? play.isSolved
      ? { text: `Checkmate! You beat Leela (${puzzle.solution_san.join(" ")})`, tone: "teal" as const }
      : {
          text: `Your Turn (${puzzle.turn === "w" ? "White" : "Black"}) — Click a piece to move`,
          tone: "gold" as const,
        }
    : isBlunderCue
      ? {
          text: blunderPieceMoved
            ? `Leela plays ${blunderSan} — Blunder! (Misses ${solSan})`
            : `Rewinding board — Asking Leela to move...`,
          tone: "coral" as const,
        }
      : isCompleteCheckmate
        ? { text: `Checkmate! ${puzzle.solution_san.join(" ")}`, tone: "teal" as const }
        : choreo.mode === "win" && choreo.winStep > 0
          ? {
              text: `Move ${choreo.winStep}: ${puzzle.solution_san[choreo.winStep - 1]}${choreo.winStep === 1 ? "!!" : ""}`,
              tone: choreo.winStep === 1 ? ("gold" as const) : ("teal" as const),
            }
          : {
              text: `Example ${exIdx + 1}: ${puzzle.turn === "w" ? "White" : "Black"} to move`,
              tone: "slate" as const,
            };

  const enterPlayMode = () => {
    onPauseMovie();
    setManualExIdx(exIdx);
    setPlayMode(true);
  };

  const selectExample = (idx: number) => {
    setManualExIdx(idx);
    if (!playMode) {
      onSeekVisual(EXAMPLE_LABELS[idx].introCue);
    }
  };

  return (
    <div className="w-full lg:h-full lg:flex-1 lg:min-h-0 flex flex-col gap-3 pb-3 lg:pb-0 animate-fade-in">
      {/* Header + Watch/Play Mode Toggle */}
      <div className="shrink-0 flex flex-col lg:flex-row lg:items-center justify-between gap-2.5">
        <div>
          <span className="text-[11px] font-mono-code uppercase tracking-widest text-teal-400">
            Scene 4 of 10 · Three Real Examples (Move by Move)
          </span>
          <h2 className="text-xl sm:text-2xl xl:text-3xl font-editorial font-semibold text-[#FAF7F0] leading-tight">
            Not a Fluke: Three Sacrifices Leela Chickened Out On
          </h2>
        </div>

        <div className="flex items-center gap-1.5 bg-slate-900/90 p-1 rounded-xl border border-slate-800 shrink-0 self-start lg:self-auto">
          <button
            onClick={() => setPlayMode(false)}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
              !playMode ? "bg-slate-700 text-white" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Eye className="w-3.5 h-3.5" />
            Watch Story
          </button>
          <button
            onClick={enterPlayMode}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
              playMode ? "bg-teal-400 text-slate-950 shadow-sm" : "text-teal-300 hover:bg-teal-500/15"
            }`}
          >
            <Gamepad2 className="w-3.5 h-3.5" />
            Play It Yourself!
          </button>
        </div>
      </div>

      {/* Main Full-Height Equal-Column Stage */}
      <div className="lg:flex-1 lg:min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-4 lg:gap-6 items-stretch">
        {/* LEFT: Full-Height Chessboard Container */}
        <div className="lg:col-span-6 lg:h-full lg:min-h-0 flex flex-col items-center justify-center rounded-2xl border border-slate-800/80 bg-[#0A0F1A]/80 p-3 sm:p-4">
          <div className="w-full max-w-[340px] sm:max-w-[440px] lg:max-w-[min(520px,62vh)]">
            <ChessStage
              baseFen={puzzle.fen}
              movesUci={activeMovesUci}
              moveStep={activeMoveStep}
              flipped={puzzle.turn === "b"}
              moveTone={activeMoveTone}
              arrows={arrows}
              pulseSquare={
                playMode && play.isSolved
                  ? { sq: puzzle.solution_uci[puzzle.solution_uci.length - 1].slice(2, 4), color: "teal" }
                  : !playMode && choreo.pulseSq
                    ? { sq: choreo.pulseSq, color: isCompleteCheckmate ? "teal" : "gold" }
                    : null
              }
              callout={callout}
              interactive={playMode}
              selectedSquare={play.selectedSquare}
              legalTargetSquares={play.legalTargetSquares}
              hintSquare={play.hintSquare}
              wrongMoveSquare={play.wrongMoveSquare}
              rewindFlash={isBlunderCue && !blunderPieceMoved}
              onSquareClick={play.handleSquareClick}
            />
          </div>
        </div>

        {/* RIGHT: 3 Example Tabs + Full-Height Interactive Watch/Play Panel */}
        <div className="lg:col-span-6 lg:h-full lg:min-h-0 flex flex-col gap-3">
          {/* 3 Real Diverse Example Selector Cards */}
          <div className="shrink-0 grid grid-cols-3 gap-2.5">
            {examples.map((ex, idx) => {
              const meta = EXAMPLE_LABELS[idx];
              const active = idx === exIdx;
              const userSolved = solvedPuzzleIds.includes(ex.puzzle_id);
              return (
                <button
                  key={ex.puzzle_id}
                  onClick={() => selectExample(idx)}
                  className={`p-2.5 rounded-xl border text-left transition cursor-pointer ${
                    active
                      ? "bg-teal-500/15 border-teal-400/75 text-white shadow-md"
                      : "bg-[#0D1320]/90 border-slate-800 text-slate-400 hover:border-slate-600 hover:text-slate-200"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-mono-code text-xs font-bold text-teal-300">{meta.badge}</span>
                    {userSolved && <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />}
                  </div>
                  <div className="text-[11px] font-semibold mt-0.5 truncate">{meta.short}</div>
                  <div className="text-[10px] font-mono-code text-slate-400">{meta.motif}</div>
                </button>
              );
            })}
          </div>

          {playMode ? (
            <div className="flex-1 min-h-0 flex flex-col justify-between rounded-2xl border border-teal-500/35 bg-[#0D1320]/95 p-5 gap-4 shadow-xl">
              <div className="flex items-center justify-between gap-2">
                <div className="inline-flex items-center gap-2 text-xs font-mono-code font-bold text-teal-300">
                  <Gamepad2 className="w-4 h-4" />
                  INTERACTIVE CHALLENGE · PUZZLE {puzzle.puzzle_id} (ELO {puzzle.rating})
                </div>
                <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-slate-900 border border-slate-700 text-[11px] font-mono-code text-amber-300">
                  <Trophy className="w-3 h-3" /> Solved: {solvedPuzzleIds.length}
                </span>
              </div>

              <div
                className={`rounded-xl border p-3.5 text-sm leading-relaxed transition-all ${
                  play.feedbackTone === "solved"
                    ? "bg-emerald-950/50 border-emerald-400/60 text-emerald-100"
                    : play.feedbackTone === "leela_trap"
                      ? "bg-amber-950/50 border-amber-400/60 text-amber-100"
                      : play.feedbackTone === "wrong"
                        ? "bg-rose-950/45 border-rose-400/55 text-rose-100"
                        : play.feedbackTone === "correct"
                          ? "bg-teal-950/45 border-teal-400/55 text-teal-100"
                          : "bg-slate-900/80 border-slate-800 text-slate-200"
                }`}
              >
                {play.feedbackText}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <button
                    onClick={play.triggerHint}
                    disabled={play.isSolved}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-amber-500/15 hover:bg-amber-500/25 border border-amber-400/40 text-amber-200 text-xs font-semibold disabled:opacity-35 transition cursor-pointer"
                  >
                    <Lightbulb className="w-3.5 h-3.5" />
                    {play.hintLevel === 0 ? "Hint (Show Piece)" : "Hint (Show Move)"}
                  </button>
                  <button
                    onClick={play.resetPuzzle}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700 text-slate-300 text-xs font-medium transition cursor-pointer"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    Reset
                  </button>
                </div>

                {exIdx < examples.length - 1 ? (
                  <button
                    onClick={() => selectExample(exIdx + 1)}
                    className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-teal-500 hover:bg-teal-400 text-slate-950 font-bold text-xs transition cursor-pointer"
                  >
                    Try Example {exIdx + 2}
                    <ArrowRight className="w-3.5 h-3.5" />
                  </button>
                ) : (
                  <button
                    onClick={onNextScene}
                    className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-teal-500 hover:bg-teal-400 text-slate-950 font-bold text-xs transition cursor-pointer"
                  >
                    Look Inside Leela&rsquo;s Brain
                    <ArrowRight className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            </div>
          ) : (
            <div className="flex-1 min-h-0 flex flex-col justify-between rounded-2xl border border-slate-800/90 bg-[#0D1320]/95 p-5 gap-4 shadow-xl">
              {/* Clickable Move-by-Move Breadcrumb synced to voice! */}
              <div className="space-y-2">
                <div className="flex items-center justify-between text-[11px] font-mono-code text-slate-400">
                  <span>STEP-BY-STEP MOVES (CLICK ANY MOVE TO JUMP):</span>
                  <span className="text-slate-500">Elo {puzzle.rating}</span>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  {puzzle.solution_san.map((mv, i) => {
                    const cueId = MOVE_CUES_BY_EX[exIdx]?.[i];
                    const isActiveStep = !isBlunderCue && choreo.mode === "win" && choreo.winStep === i + 1;
                    const isPastStep = !isBlunderCue && choreo.mode === "win" && choreo.winStep > i + 1;
                    return (
                      <button
                        key={`${exIdx}-${mv}-${i}`}
                        onClick={() => cueId && onSeekVisual(cueId)}
                        className={`px-2.5 py-1.5 rounded-lg text-xs font-mono-code font-semibold border transition cursor-pointer ${
                          isActiveStep
                            ? "bg-teal-400 text-slate-950 border-white scale-105 shadow-md shadow-teal-400/30"
                            : isPastStep
                              ? "bg-teal-500/20 border-teal-500/40 text-teal-200"
                              : "bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200"
                        }`}
                      >
                        {i + 1}. {mv}
                      </button>
                    );
                  })}

                  <button
                    onClick={() => onSeekVisual(BLUNDER_CUE_BY_EX[exIdx])}
                    className={`px-2.5 py-1.5 rounded-lg text-xs font-mono-code font-semibold border transition cursor-pointer ${
                      isBlunderCue
                        ? "bg-rose-500 text-white border-white scale-105 shadow-md shadow-rose-500/30"
                        : "bg-rose-950/40 border-rose-500/35 text-rose-300 hover:bg-rose-500/20"
                    }`}
                  >
                    Leela: {blunderSan}
                  </button>
                </div>
              </div>

              {/* Blunder vs Winning Sacrifice Probability Bars */}
              <div className="space-y-2.5 pt-2 border-t border-slate-800/80">
                <div className="flex items-center gap-1.5 text-[11px] font-mono-code text-rose-300 font-semibold">
                  <AlertTriangle className="w-3.5 h-3.5" />
                  UNSTEERED LEELA POLICY ON EXAMPLE {exIdx + 1}
                </div>

                <div className="space-y-1">
                  <div className="flex justify-between text-xs font-mono-code">
                    <span className="text-rose-300 font-semibold">
                      {blunderSan} — Leela&rsquo;s Safe Blunder
                    </span>
                    <span className="text-rose-300 font-bold">{blunderProb.toFixed(1)}%</span>
                  </div>
                  <div className="h-3 rounded-full bg-slate-900 overflow-hidden border border-slate-800">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-rose-600 to-rose-400 transition-all duration-500"
                      style={{ width: `${blunderProb}%` }}
                    />
                  </div>
                </div>

                <div className="space-y-1">
                  <div className="flex justify-between text-xs font-mono-code">
                    <span className="text-amber-300">
                      {solSan} — Winning Sacrifice (Refused!)
                    </span>
                    <span className="text-amber-300 font-bold">{solProb.toFixed(1)}%</span>
                  </div>
                  <div className="h-3 rounded-full bg-slate-900 overflow-hidden border border-slate-800">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-amber-500 to-amber-300 transition-all duration-500"
                      style={{ width: `${Math.max(4, solProb)}%` }}
                    />
                  </div>
                </div>
              </div>

              {/* Real Value Head Contradiction Meter (from lc0-original.onnx WDL head!) */}
              {puzzle.value_head && (
                <div className="rounded-xl border border-slate-800/90 bg-slate-950/70 p-3 space-y-2">
                  <div className="flex items-center justify-between text-[10px] font-mono-code">
                    <span className="text-sky-300 font-semibold uppercase tracking-wider">
                      Plot Twist · Leela&rsquo;s Own Value Head (1 Move Later)
                    </span>
                    <span className="text-slate-500">Real WDL Head</span>
                  </div>
                  <div className="grid grid-cols-2 gap-2.5">
                    <div className="space-y-1">
                      <div className="flex justify-between text-[11px] font-mono-code">
                        <span className="text-emerald-300">After {solSan}</span>
                        <span className="text-emerald-300 font-bold">
                          {puzzle.value_head.after_solution.win_pct.toFixed(1)}% Win
                        </span>
                      </div>
                      <div className="h-2 rounded-full bg-slate-900 overflow-hidden">
                        <div
                          className="h-full rounded-full bg-gradient-to-r from-teal-400 to-emerald-300 transition-all duration-700"
                          style={{ width: `${puzzle.value_head.after_solution.win_pct}%` }}
                        />
                      </div>
                    </div>
                    <div className="space-y-1">
                      <div className="flex justify-between text-[11px] font-mono-code">
                        <span className="text-rose-300">After {blunderSan}</span>
                        <span className="text-rose-300 font-bold">
                          {puzzle.value_head.after_blunder.win_pct.toFixed(1)}% Win
                        </span>
                      </div>
                      <div className="h-2 rounded-full bg-slate-900 overflow-hidden">
                        <div
                          className="h-full rounded-full bg-gradient-to-r from-rose-600 to-amber-400 transition-all duration-700"
                          style={{ width: `${Math.max(3, puzzle.value_head.after_blunder.win_pct)}%` }}
                        />
                      </div>
                    </div>
                  </div>
                </div>
              )}

              <div className="pt-2 border-t border-slate-800/80 flex items-center justify-between gap-2">
                <button
                  onClick={enterPlayMode}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-teal-500 hover:bg-teal-400 text-slate-950 font-bold text-xs transition cursor-pointer"
                >
                  <Gamepad2 className="w-3.5 h-3.5" />
                  Try Solving {solSan} Yourself
                </button>
                <span className="text-[11px] font-mono-code text-slate-500">
                  Click any move above to jump
                </span>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
