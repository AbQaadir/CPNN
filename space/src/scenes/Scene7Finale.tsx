import React from "react";
import {
  CheckCircle2,
  RotateCcw,
  Github,
  BookOpen,
  Database,
  Cpu,
  ShieldCheck,
  Gamepad2,
  Trophy,
} from "lucide-react";
import type { ReproBundle } from "../types";
import { useAnimatedNumber } from "../utils/motion";

interface Props {
  bundle: ReproBundle;
  solvedCount: number;
  cueProgress: number;
  onReplay: () => void;
  onPlayMorePuzzles: () => void;
}

const PIPELINE_NODES = [
  { x: 64, title: "Raw ONNX", sub: "lc0-original" },
  { x: 206, title: "Stockfish 8", sub: "3.55e-15 cp" },
  { x: 350, title: "10k CCRL", sub: "0.9972 cos" },
  { x: 494, title: "8× L40S FP32", sub: "103.68M evals" },
  { x: 636, title: "VERIFIED", sub: "0 shortcuts" },
];

export const Scene7Finale: React.FC<Props> = ({
  bundle,
  solvedCount,
  onReplay,
  onPlayMorePuzzles,
}) => {
  const { headline, meta, audits } = bundle;

  const animBase = useAnimatedNumber(headline.baseline_pct, 800);
  const animL13 = useAnimatedNumber(headline.layer13_threats_opp_mccv_mean_pct, 900);
  const animTransfer = useAnimatedNumber(headline.forgotten_transfer.recovery_pct_n10000, 1000);
  const animRandom = useAnimatedNumber(headline.random_controls_50.layer13_mean_pct, 850);

  const rows = [
    {
      title: "Unsteered 10k Baseline",
      paper: "88.6%",
      ours: `${animBase.toFixed(2)}%`,
      note: "100.00% CPU ↔ L40S exact match",
      stampCls: "anim-stamp-1",
    },
    {
      title: "Layer 13 Safety Steering",
      paper: "92.43 ± 0.25%",
      ours: `${animL13.toFixed(2)} ± ${headline.layer13_threats_opp_mccv_sd_pct.toFixed(2)}%`,
      note: "Wins 200 / 200 random splits",
      stampCls: "anim-stamp-2",
    },
    {
      title: "8,595 Forgotten Rescue",
      paper: "71.7%",
      ours: `${animTransfer.toFixed(2)}%`,
      note: "6,162 rescued (71.39% w/ n=100 norm)",
      stampCls: "anim-stamp-3",
    },
    {
      title: "50 Random Controls (16L)",
      paper: "~89.0%",
      ours: `${animRandom.toFixed(2)}%`,
      note: "+3.42 pp gap · z = 5.84 · p = 0.0196",
      stampCls: "anim-stamp-4",
    },
  ];

  return (
    <div className="w-full lg:h-full lg:flex-1 lg:min-h-0 flex flex-col justify-start lg:justify-center py-2 pb-4 lg:pb-2 animate-fade-in">
      <div className="w-full max-w-5xl mx-auto flex flex-col gap-3.5 sm:gap-4 text-center">
        {/* Top Verdict Badge + Headline */}
        <div className="shrink-0 space-y-2">
          <div className="flex flex-wrap items-center justify-center gap-2">
            <div className="inline-flex items-center gap-1.5 sm:gap-2 px-3 sm:px-4 py-1 rounded-full bg-emerald-500/15 border border-emerald-400/50 text-emerald-300 text-[10.5px] sm:text-xs font-mono-code font-bold shadow-[0_0_30px_rgba(16,185,129,0.24)]">
              <CheckCircle2 className="w-3.5 h-3.5 sm:w-4 sm:h-4 shrink-0" />
              <span>SCENE 10/10 · VERDICT: {meta.verdict} · ZERO SHORTCUTS</span>
            </div>
            {solvedCount > 0 && (
              <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-amber-500/15 border border-amber-400/45 text-amber-200 text-xs font-mono-code font-bold">
                <Trophy className="w-3.5 h-3.5" />
                You solved {solvedCount} forgotten {solvedCount === 1 ? "puzzle" : "puzzles"} yourself!
              </div>
            )}
          </div>

          <h2 className="text-xl sm:text-3xl xl:text-4xl font-editorial font-semibold text-[#FAF7F0] leading-tight">
            The Algorithm Is Not the Behavior —{" "}
            <span className="text-transparent bg-clip-text bg-gradient-to-r from-teal-300 to-emerald-300">
              Independently Verified
            </span>
          </h2>
        </div>

        {/* Compact Mobile Verification Pipeline Grid (< sm) + Horizontal SVG Pipeline (sm+) */}
        <div className="shrink-0 rounded-2xl border border-slate-800/90 bg-[#0B101B]/95 px-3.5 sm:px-5 py-2.5 shadow-xl">
          <div className="grid grid-cols-2 gap-2 sm:hidden text-left font-mono-code">
            {PIPELINE_NODES.map((node, idx) => {
              const isLast = idx === PIPELINE_NODES.length - 1;
              return (
                <div
                  key={node.title}
                  className={`rounded-xl border px-2.5 py-2 flex items-center gap-2 ${
                    isLast
                      ? "col-span-2 bg-emerald-950/45 border-emerald-400/50 justify-center"
                      : "bg-slate-900/80 border-slate-800"
                  }`}
                >
                  <CheckCircle2
                    className={`w-3.5 h-3.5 shrink-0 ${isLast ? "text-emerald-300" : "text-teal-300"}`}
                  />
                  <div className="min-w-0">
                    <div className={`text-[11px] font-bold leading-tight ${isLast ? "text-emerald-200" : "text-white"}`}>
                      {node.title}
                    </div>
                    <div className="text-[10px] text-slate-400 leading-tight">{node.sub}</div>
                  </div>
                </div>
              );
            })}
          </div>
          <svg viewBox="0 0 700 58" className="hidden sm:block w-full h-auto max-h-[72px] select-none">
            <defs>
              <linearGradient id="pipe-grad" x1="0" y1="0" x2="1" y2="0">
                <stop offset="0%" stopColor="#38BDF8" />
                <stop offset="65%" stopColor="#00E5B8" />
                <stop offset="100%" stopColor="#34D399" />
              </linearGradient>
            </defs>
            <line x1="64" y1="20" x2="636" y2="20" stroke="#1E293B" strokeWidth="3" />
            <line x1="64" y1="20" x2="636" y2="20" stroke="url(#pipe-grad)" strokeWidth="2.8" className="anim-signal-flow" />

            {PIPELINE_NODES.map((node, idx) => {
              const isLast = idx === PIPELINE_NODES.length - 1;
              return (
                <g key={node.title}>
                  <circle
                    cx={node.x}
                    cy="20"
                    r={isLast ? 11.5 : 9.5}
                    fill={isLast ? "#064E3B" : "#0F172A"}
                    stroke={isLast ? "#34D399" : "#00E5B8"}
                    strokeWidth={isLast ? 2.2 : 1.6}
                  />
                  <text
                    x={node.x}
                    y="23.5"
                    textAnchor="middle"
                    fontSize="9.5"
                    fontWeight="700"
                    fill={isLast ? "#6EE7B7" : "#5EEAD4"}
                    fontFamily="'Ubuntu Mono', monospace"
                  >
                    ✓
                  </text>
                  <text
                    x={node.x}
                    y="42"
                    textAnchor="middle"
                    fontSize="9.5"
                    fontWeight="700"
                    fill={isLast ? "#6EE7B7" : "#F8FAFC"}
                    fontFamily="'Ubuntu Mono', monospace"
                  >
                    {node.title}
                  </text>
                  <text
                    x={node.x}
                    y="54"
                    textAnchor="middle"
                    fontSize="8.2"
                    fill="#94A3B8"
                    fontFamily="'Ubuntu Mono', monospace"
                  >
                    {node.sub}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        {/* Compact Equal-Height Verified Scorecard */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-left items-stretch">
          {rows.map((r) => (
            <div
              key={r.title}
              className={`rounded-2xl border border-slate-800 bg-[#0D1320]/95 px-4 py-3.5 flex flex-col justify-between gap-2.5 shadow-lg ${r.stampCls}`}
            >
              <div className="flex items-center justify-between gap-2 text-[11px] font-mono-code text-slate-400">
                <span>{r.title}</span>
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
              </div>
              <div className="text-2xl sm:text-[1.65rem] font-mono-code font-bold text-teal-300 tabular-nums leading-tight">
                {r.ours}
              </div>
              <div className="space-y-0.5 pt-2 border-t border-slate-800/70">
                <div className="text-[11px] font-mono-code text-slate-300">
                  Paper: <strong className="text-white">{r.paper}</strong>
                </div>
                <div className="text-[11px] text-slate-400 leading-snug">{r.note}</div>
              </div>
            </div>
          ))}
        </div>

        {/* Compact Compute Receipt Strip + Interactive Action Row */}
        <div className="shrink-0 space-y-2.5 pt-0.5">
          <div className="inline-flex flex-wrap items-center justify-center gap-x-4 gap-y-1 rounded-xl border border-slate-800/90 bg-[#0B101C]/90 px-4 py-2 text-xs font-mono-code text-slate-300">
            <span className="inline-flex items-center gap-1.5">
              <Cpu className="w-3.5 h-3.5 text-teal-400 shrink-0" />
              8× L40S · Strict FP32 · {audits.modal_total_gpu_hours.toFixed(1)} GPU-hr
            </span>
            <span className="text-slate-600">·</span>
            <span className="text-emerald-300">
              ${Number(audits.modal_billing_summary.metered_cost).toFixed(2)} metered / $
              {Number(audits.modal_billing_summary.billed_cost).toFixed(2)} billed
            </span>
            <span className="text-slate-600">·</span>
            <span className="inline-flex items-center gap-1">
              <ShieldCheck className="w-3.5 h-3.5 text-sky-400 shrink-0" />
              SF8 {audits.stockfish8.max_abs_diff_safety_concepts_cp.toExponential(2)} cp · {audits.tests_passed}/{audits.tests_total} tests
            </span>
          </div>

          <div className="flex flex-wrap items-center justify-center gap-2.5">
            <button
              onClick={onReplay}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-2xl bg-gradient-to-r from-teal-400 to-emerald-400 hover:from-teal-300 hover:to-emerald-300 text-slate-950 font-bold text-xs sm:text-sm shadow-[0_10px_35px_rgba(0,229,184,0.3)] transition cursor-pointer"
            >
              <RotateCcw className="w-4 h-4" />
              Replay Film
            </button>

            <button
              onClick={onPlayMorePuzzles}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-2xl bg-slate-900 hover:bg-slate-800 border border-teal-500/40 text-teal-200 font-semibold text-xs sm:text-sm transition cursor-pointer"
            >
              <Gamepad2 className="w-4 h-4 text-teal-300" />
              Play 8 Puzzles
            </button>

            <a
              href="https://huggingface.co/Qaadir/CPNN-steering-vectors"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-2xl bg-slate-900/75 hover:bg-slate-800 border border-indigo-400/45 text-indigo-200 font-semibold text-xs sm:text-sm transition"
              title="Load all 64 FP32 Leela T82 concept steering vectors, 50 random controls, norms & steering_config.json (model.safetensors)"
            >
              <Cpu className="w-4 h-4 text-indigo-300" />
              Model (HF)
            </a>

            <a
              href="https://huggingface.co/datasets/Qaadir/CPNN-repro-artifacts"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-2xl bg-slate-900/75 hover:bg-slate-800 border border-sky-500/40 text-sky-200 font-semibold text-xs sm:text-sm transition"
              title="Download all 103.69M Strict-FP32 Modal sweep outcomes, 10k Stockfish 8 deltas & audits (Zero-Pickle Parquet/Safetensors)"
            >
              <Database className="w-4 h-4 text-sky-300" />
              Dataset (HF)
            </a>

            <a
              href="https://arxiv.org/abs/2508.21380"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-2xl bg-slate-900/75 hover:bg-slate-800 border border-slate-700 text-slate-200 font-semibold text-xs sm:text-sm transition"
            >
              <BookOpen className="w-4 h-4 text-teal-300" />
              Read Paper (arXiv)
            </a>

            <a
              href={meta.github_url}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-2xl bg-slate-900/75 hover:bg-slate-800 border border-slate-700 text-slate-200 font-semibold text-xs sm:text-sm transition"
            >
              <Github className="w-4 h-4" />
              GitHub ({meta.release_tag})
            </a>
          </div>
        </div>
      </div>
    </div>
  );
};
