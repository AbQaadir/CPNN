import React from "react";
import { AlertTriangle, Award } from "lucide-react";
import type { ReproBundle, ShowcasePuzzle } from "../../types";
import { ChessStage } from "../../components/ChessStage";
import { clamp01, useAnimatedNumber } from "../../utils/motion";

interface Props {
  bundle: ReproBundle;
  teaserPuzzle: ShowcasePuzzle;
  cueProgress: number;
  isPlaying: boolean;
}

const ELO_LADDER = [
  { label: "Beginner", elo: 600, pct: 25, color: "bg-slate-600", text: "text-slate-400" },
  { label: "Club Player", elo: 1400, pct: 58, color: "bg-sky-500/75", text: "text-sky-300" },
  {
    label: "Leela Raw Brain (0 Search!)",
    elo: 2237,
    pct: 94,
    color: "bg-gradient-to-r from-teal-400 to-emerald-300 shadow-[0_0_20px_rgba(0,229,184,0.45)]",
    text: "text-teal-300 font-bold",
  },
];

export const IntroPage3Paradox: React.FC<Props> = ({
  bundle,
  teaserPuzzle,
  cueProgress,
  isPlaying,
}) => {
  const baseline = bundle.headline.baseline_pct;
  const solvedCount = bundle.headline.baseline_solved;
  const forgottenClean = bundle.headline.forgotten_transfer.n_heldout_clean;

  const animPct = useAnimatedNumber(baseline, 950);
  const animSolved = Math.round(useAnimatedNumber(solvedCount, 950));
  const animForgotten = Math.round(useAnimatedNumber(forgottenClean, 1050));

  const ringR = 56;
  const ringC = 2 * Math.PI * ringR;
  const ringFill = clamp01(animPct / 100);

  const solUci = teaserPuzzle.solution_uci[0];
  const solSan = teaserPuzzle.solution_san[0];
  const blunderUci = teaserPuzzle.by_alpha["0"].top_uci;
  const blunderSan = teaserPuzzle.by_alpha["0"].top_san;

  const emphasizeCrack = !isPlaying || cueProgress > 0.32;

  return (
    <div className="w-full lg:h-full lg:flex-1 lg:min-h-0 flex flex-col gap-3 pb-3 lg:pb-0 animate-fade-in">
      {/* Slim Top-Level Scene Header */}
      <div className="shrink-0 flex flex-wrap items-end justify-between gap-2">
        <div>
          <span className="text-[11px] font-mono-code uppercase tracking-widest text-rose-400">
            Scene 3 of 10 · The Core Paradox
          </span>
          <h2 className="text-xl sm:text-2xl xl:text-3xl font-editorial font-semibold text-[#FAF7F0] leading-tight">
            Grandmaster Accuracy in One Glance — Yet It Blows Checkmates
          </h2>
        </div>

        <span className="px-3 py-1 rounded-full text-xs font-mono-code font-bold bg-rose-500/15 border border-rose-500/40 text-rose-200 tabular-nums">
          {animForgotten.toLocaleString()} forgotten puzzles
        </span>
      </div>

      {/* Equal-Height Full-Viewport 2-Column Visual Split */}
      <div className="lg:flex-1 lg:min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-4 lg:gap-5 items-stretch">
        {/* LEFT (6 cols): Hero 88.56% Radial Gauge + Full-Height Elo Ladder */}
        <div className="lg:col-span-6 lg:h-full rounded-2xl border border-teal-400/45 bg-[#0B101C]/95 p-4 sm:p-6 flex flex-col justify-between gap-4 sm:gap-5 shadow-[0_0_38px_rgba(0,229,184,0.14)]">
          <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-xs font-mono-code uppercase tracking-wider text-teal-300">
            <span className="inline-flex items-center gap-2 font-bold">
              <Award className="w-4 h-4 shrink-0" />
              Zero-Search Competence
            </span>
            <span className="text-slate-400 tabular-nums">
              {animSolved.toLocaleString()} / 10,000 solved
            </span>
          </div>

          <div className="flex flex-col sm:flex-row items-center justify-center gap-7 my-auto">
            <div className="relative w-44 h-44 sm:w-48 sm:h-48 shrink-0 flex items-center justify-center">
              <svg viewBox="0 0 132 132" className="w-full h-full -rotate-90">
                <circle cx="66" cy="66" r={ringR} fill="none" stroke="#1E293B" strokeWidth="10" />
                <circle
                  cx="66"
                  cy="66"
                  r={ringR}
                  fill="none"
                  stroke="#00E5B8"
                  strokeWidth="10"
                  strokeLinecap="round"
                  strokeDasharray={ringC}
                  strokeDashoffset={ringC * (1 - ringFill)}
                />
              </svg>
              <div className="absolute text-center font-mono-code">
                <div className="text-3xl sm:text-4xl font-bold text-teal-300 tabular-nums leading-none">
                  {animPct.toFixed(2)}%
                </div>
                <div className="text-xs text-slate-400 mt-1.5">1-glance solve</div>
              </div>
            </div>

            <div className="space-y-2 text-center sm:text-left">
              <h3 className="text-2xl sm:text-3xl font-editorial font-semibold text-white leading-tight">
                Nearly 9 / 10 Hard Puzzles Solved Instantly
              </h3>
              <div className="text-sm font-mono-code text-teal-300 font-bold">
                0 Future Boards Searched
              </div>
            </div>
          </div>

          <div className="rounded-xl bg-slate-950/75 border border-slate-800/90 p-4 space-y-3.5">
            <div className="flex items-center justify-between text-[11px] font-mono-code text-slate-400 uppercase">
              <span>Zero-Search Strength (Chess Elo)</span>
              <span className="text-teal-300 font-bold">Master Tier</span>
            </div>
            {ELO_LADDER.map((r) => (
              <div key={r.label} className="space-y-1.5">
                <div className="flex justify-between text-xs font-mono-code">
                  <span className={r.text}>{r.label}</span>
                  <span className={`${r.text} tabular-nums`}>~{r.elo} Elo</span>
                </div>
                <div className="h-3 rounded-full bg-slate-900 overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-700 ${r.color}`}
                    style={{ width: `${r.pct}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* RIGHT (6 cols): Large Live Teaser Chessboard Showcasing the Refused Sacrifice */}
        <div
          className={`lg:col-span-6 lg:h-full rounded-2xl border p-4 sm:p-6 flex flex-col justify-between gap-4 transition-all duration-500 ${
            emphasizeCrack
              ? "border-rose-400/60 bg-gradient-to-br from-rose-950/35 via-[#0B101C] to-amber-950/25 shadow-[0_0_40px_rgba(244,63,94,0.18)]"
              : "border-slate-800 bg-[#0B101C]/90 opacity-85"
          }`}
        >
          <div className="shrink-0 flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
            <span className="inline-flex items-center gap-1.5 text-xs font-mono-code uppercase tracking-wider text-rose-300 font-bold">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              Yet It Refuses Forced Checkmate
            </span>
            <span className="text-xs font-mono-code text-slate-400">
              Puzzle {teaserPuzzle.puzzle_id} · Elo {teaserPuzzle.rating}
            </span>
          </div>

          {/* Large Centered Square Chessboard Scaling Cleanly on Mobile AND Desktop */}
          <div className="lg:flex-1 lg:min-h-0 w-full flex items-center justify-center">
            <div className="w-full max-w-[330px] sm:max-w-[390px] lg:h-full lg:w-auto lg:max-h-[430px] aspect-square max-w-full">
              <ChessStage
                baseFen={teaserPuzzle.fen}
                flipped={teaserPuzzle.turn === "b"}
                arrows={[
                  { uci: solUci, color: "gold", dashed: true },
                  { uci: blunderUci, color: "coral" },
                ]}
                pulseSquare={{ sq: solUci.slice(2, 4), color: "gold" }}
              />
            </div>
          </div>

          <div className="shrink-0 grid grid-cols-2 gap-3 text-xs font-mono-code">
            <div className="rounded-xl bg-amber-500/10 border border-amber-400/35 px-3.5 py-2.5 flex items-center justify-between">
              <span className="text-amber-300 font-bold">- - Forced Mate</span>
              <span className="text-white font-bold">{solSan}!!</span>
            </div>
            <div className="rounded-xl bg-rose-500/10 border border-rose-400/40 px-3.5 py-2.5 flex items-center justify-between">
              <span className="text-rose-300 font-bold">— Leela Plays</span>
              <span className="text-white font-bold">{blunderSan}</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
