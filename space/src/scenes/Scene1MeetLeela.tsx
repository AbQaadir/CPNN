import React from "react";
import { Play, Gamepad2, Volume2 } from "lucide-react";

interface Props {
  onStartMovie: () => void;
  onTryPuzzleFirst: () => void;
}

export const Scene1MeetLeela: React.FC<Props> = ({
  onStartMovie,
  onTryPuzzleFirst,
}) => {
  return (
    <div className="w-full h-full flex-1 grid grid-cols-1 lg:grid-cols-12 gap-6 lg:gap-10 items-center py-2 sm:py-6">
      <div className="lg:col-span-7 space-y-3.5 sm:space-y-5">
        <div className="cinema-stagger-1 inline-flex items-center gap-1.5 sm:gap-2 px-3 sm:px-3.5 py-1 sm:py-1.5 rounded-full bg-[#070C16]/75 backdrop-blur-md border border-teal-400/35 text-teal-300 text-[10px] sm:text-xs font-mono-code shadow-lg">
          <Volume2 className="w-3.5 h-3.5 shrink-0" />
          <span className="sm:hidden">NARRATED FILM · 7 MIN · PLAYABLE</span>
          <span className="hidden sm:inline">NARRATED INTERACTIVE FILM · 7 MIN · PLAYABLE PUZZLES</span>
        </div>

        <h1 className="cinema-stagger-2 text-[2rem] sm:text-5xl lg:text-[3.45rem] font-editorial font-semibold text-[#FAF7F0] leading-[1.06] tracking-tight drop-shadow-[0_4px_28px_rgba(0,0,0,0.85)]">
          Why Does a Grandmaster Chess AI{" "}
          <span className="text-transparent bg-clip-text bg-gradient-to-r from-teal-300 via-emerald-300 to-amber-300">
            Chicken Out
          </span>{" "}
          on Checkmate?
        </h1>

        <p className="cinema-stagger-3 text-[15px] sm:text-lg text-slate-200/95 leading-relaxed max-w-xl drop-shadow-[0_2px_16px_rgba(0,0,0,0.9)]">
          Meet <strong className="text-white">Leela Chess Zero</strong> — a neural network that plays
          grandmaster chess in a single glance. Play real puzzles yourself, fly inside its{" "}
          <strong className="text-teal-300">15-floor brain</strong>, and watch one simple safety dial
          unlock thousands of checkmates it already knew.
        </p>

        <div className="cinema-stagger-4 flex flex-wrap items-center gap-2.5 sm:gap-3 pt-1">
          <button
            onClick={onStartMovie}
            className="inline-flex items-center gap-2 sm:gap-2.5 px-5 sm:px-6 py-3 sm:py-3.5 rounded-2xl bg-gradient-to-r from-teal-400 to-emerald-400 hover:from-teal-300 hover:to-emerald-300 text-slate-950 font-bold text-sm sm:text-base shadow-[0_12px_40px_rgba(0,229,184,0.38)] transition transform hover:scale-[1.02] cursor-pointer"
          >
            <Play className="w-4 h-4 fill-current" />
            Play Narrated Interactive Film
          </button>

          <button
            onClick={onTryPuzzleFirst}
            className="inline-flex items-center gap-2 px-4 py-3 sm:py-3.5 rounded-2xl bg-[#0A101D]/80 hover:bg-slate-800/90 backdrop-blur-md border border-slate-600/70 text-slate-100 text-sm font-semibold shadow-lg transition cursor-pointer"
          >
            <Gamepad2 className="w-4 h-4 text-teal-300" />
            Try Playing a Puzzle
          </button>
        </div>

        <p className="cinema-stagger-4 text-[11px] sm:text-xs text-slate-400 font-mono-code pt-0.5 sm:pt-1 drop-shadow-[0_1px_10px_rgba(0,0,0,0.9)]">
          NeurIPS 2026 Oral (arXiv:2508.21380v5) · 100% Verified Strict-FP32 Reproduction
        </p>
      </div>
    </div>
  );
};
