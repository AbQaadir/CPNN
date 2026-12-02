import React, { useMemo, useState } from "react";
import { Layers } from "lucide-react";
import type { ReproBundle } from "../types";
import { clamp01, computePolylineLength, easeOutCubic, samplePolylineAt, toSvgPath, useAnimatedNumber } from "../utils/motion";

interface Props {
  bundle: ReproBundle;
  activeVisual: string;
  cueProgress: number;
  isPlaying: boolean;
}

const OTHER_SAFETY = [
  { key: "king_safety_opponent_ph", label: "King safety (opp.)", color: "#FBBF24" },
  { key: "threats_mine_ph", label: "Threats (mine)", color: "#F472B6" },
  { key: "king_safety_mine_ph", label: "King safety (mine)", color: "#38BDF8" },
] as const;

export const Scene6NotLuck: React.FC<Props> = ({
  bundle,
  activeVisual,
  cueProgress,
  isPlaying,
}) => {
  const [showAllSafety, setShowAllSafety] = useState(false);

  const { headline, figure6, meta } = bundle;
  const baseline = headline.baseline_pct; // 88.56
  const rndMean = headline.random_controls_50.layer13_mean_pct; // 88.96
  const l13Peak = headline.layer13_threats_opp_mccv_mean_pct; // 92.38

  const showRandom = !isPlaying || activeVisual === "s7_random" || activeVisual === "s7_peak";
  const showPeak = !isPlaying || activeVisual === "s7_peak";

  // Smooth stroke-draw progress locked to cueProgress
  const rndDraw = !showRandom
    ? 0
    : activeVisual === "s7_random" && isPlaying
      ? easeOutCubic(cueProgress)
      : 1;
  const peakDraw = !showPeak
    ? 0
    : activeVisual === "s7_peak" && isPlaying
      ? easeOutCubic(clamp01(cueProgress * 1.35))
      : 1;

  const animBaseline = useAnimatedNumber(baseline, 700);
  const animRnd = useAnimatedNumber(showRandom ? rndMean : 87.2, 800);
  const animPeak = useAnimatedNumber(showPeak ? l13Peak : 87.2, 900);
  const animEvalsM = useAnimatedNumber(showRandom ? 103.68 : 0, 1000);

  const W = 508;
  const H = 232;
  const padL = 46;
  const padR = 16;
  const padT = 22;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const n = meta.layer_labels.length;

  const xAt = (i: number) => padL + (i / (n - 1)) * plotW;
  const yAt = (v: number) => padT + ((93.2 - v) / (93.2 - 87.8)) * plotH;

  const { threatPts, threatLen, rndPts, rndLen, rndBandPath, otherCurves } = useMemo(() => {
    const tPts = figure6.steering.threats_opponent_ph.layers.map(
      (p, i): [number, number] => [xAt(i), yAt(p.mean_pct)]
    );
    const rPts = figure6.random50.layers.map(
      (p, i): [number, number] => [xAt(i), yAt(p.mean_pct)]
    );
    const topBand = figure6.random50.layers.map(
      (p, i): [number, number] => [xAt(i), yAt(p.ci95_hi_pct)]
    );
    const botBand = [...figure6.random50.layers]
      .reverse()
      .map((p, ri): [number, number] => [xAt(n - 1 - ri), yAt(p.ci95_lo_pct)]);
    const band = `${toSvgPath(topBand)} ${botBand.map(([x, y]) => `L ${x.toFixed(1)},${y.toFixed(1)}`).join(" ")} Z`;

    const others = OTHER_SAFETY.map((metaItem) => {
      const pts = (figure6.steering[metaItem.key]?.layers ?? []).map(
        (p, i): [number, number] => [xAt(i), yAt(p.mean_pct)]
      );
      return {
        ...metaItem,
        pts,
        path: toSvgPath(pts),
        len: computePolylineLength(pts),
      };
    });

    return {
      threatPts: tPts,
      threatLen: computePolylineLength(tPts),
      rndPts: rPts,
      rndLen: computePolylineLength(rPts),
      rndBandPath: band,
      otherCurves: others,
    };
  }, [figure6, n]);

  const threatHead = samplePolylineAt(threatPts, peakDraw);
  const barWidth = (v: number) => Math.max(8, ((v - 87.0) / (93.2 - 87.0)) * 100);

  return (
    <div className="w-full lg:h-full lg:flex-1 lg:min-h-0 flex flex-col gap-3 pb-3 lg:pb-0 animate-fade-in">
      <div className="shrink-0 flex flex-col sm:flex-row sm:items-end justify-between gap-2">
        <div className="space-y-0.5">
          <span className="text-[11px] font-mono-code uppercase tracking-widest text-sky-400">
            Scene 9 of 10 · Proof It&rsquo;s Not Luck
          </span>
          <h2 className="text-xl sm:text-2xl xl:text-3xl font-editorial font-semibold text-[#FAF7F0] leading-tight">
            10,000 General Puzzles: Crushing 50 Random Neural Dials
          </h2>
        </div>

        <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-xl bg-slate-900/90 border border-slate-800 text-xs font-mono-code text-sky-300 self-start sm:self-auto tabular-nums">
          <span>Strict FP32 Sweep:</span>
          <strong className="text-white">{animEvalsM.toFixed(2)}M</strong>
          <span className="text-slate-400">evals</span>
        </div>
      </div>

      <div className="lg:flex-1 lg:min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-4 lg:gap-5 items-stretch">
        {/* LEFT: Full-Height Animated Horizontal Bar Race */}
        <div className="lg:col-span-6 lg:h-full rounded-2xl border border-slate-800 bg-[#0D1320]/95 p-4 sm:p-6 flex flex-col justify-between gap-4 sm:gap-5 shadow-xl">
          <div className="space-y-0.5">
            <div className="text-sm font-semibold text-white">
              Held-Out Solve Rate on 10,000 General Chess Puzzles (200 MCCV Splits)
            </div>
            <div className="text-xs text-slate-400">
              Axis starts at 87% to highlight accuracy separation cleanly
            </div>
          </div>

          <div className="space-y-6 my-auto">
            {[
              {
                label: "Normal Unsteered Leela",
                sub: "8,856 / 10,000 solved (Paper: 88.6%)",
                val: animBaseline,
                target: baseline,
                visible: true,
                bar: "bg-slate-600",
                txt: "text-slate-200",
              },
              {
                label: "Average of 50 Random Dials (Layer 13)",
                sub: "95% CI [88.79%, 89.13%] — noise barely moves (+0.40 pp)",
                val: animRnd,
                target: rndMean,
                visible: showRandom,
                bar: "bg-slate-500/80",
                txt: "text-slate-300",
              },
              {
                label: "Opponent-Threat Dial (Layer 13)",
                sub: "Rank #1 of 51 · Wins 200 / 200 splits (Paper: 92.43%)",
                val: animPeak,
                target: l13Peak,
                visible: showPeak,
                bar: "bg-gradient-to-r from-teal-500 to-emerald-300 shadow-[0_0_24px_rgba(0,229,184,0.45)]",
                txt: "text-teal-300",
              },
            ].map((row) => (
              <div
                key={row.label}
                className={`space-y-1.5 transition-opacity duration-500 ${row.visible ? "opacity-100" : "opacity-30"}`}
              >
                <div className="flex items-baseline justify-between gap-2">
                  <span className="text-sm font-medium text-white">{row.label}</span>
                  <span className={`text-xl font-mono-code font-bold tabular-nums ${row.txt}`}>
                    {(row.visible ? row.val : row.target).toFixed(2)}%
                  </span>
                </div>
                <div className="h-5 rounded-full bg-slate-900 border border-slate-800 overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-700 ease-out ${row.bar}`}
                    style={{ width: row.visible ? `${barWidth(row.target)}%` : "4%" }}
                  />
                </div>
                <div className="text-[11px] font-mono-code text-slate-400">{row.sub}</div>
              </div>
            ))}
          </div>

          <div
            className={`grid grid-cols-2 sm:grid-cols-4 gap-2 text-center font-mono-code transition-opacity duration-500 ${
              showPeak ? "opacity-100" : "opacity-35"
            }`}
          >
            <div className="rounded-xl bg-teal-500/10 border border-teal-500/30 p-2.5">
              <div className="text-[10px] text-slate-400 uppercase">Gap</div>
              <div className="text-sm font-bold text-teal-300">+3.42 pp</div>
            </div>
            <div className="rounded-xl bg-slate-900/90 border border-slate-800 p-2.5">
              <div className="text-[10px] text-slate-400 uppercase">z-Score</div>
              <div className="text-sm font-bold text-white">5.84</div>
            </div>
            <div className="rounded-xl bg-slate-900/90 border border-slate-800 p-2.5">
              <div className="text-[10px] text-slate-400 uppercase">p-Value</div>
              <div className="text-sm font-bold text-white">0.0196</div>
            </div>
            <div className="rounded-xl bg-slate-900/90 border border-slate-800 p-2.5">
              <div className="text-[10px] text-slate-400 uppercase">Rank</div>
              <div className="text-sm font-bold text-teal-300">1 / 51</div>
            </div>
          </div>
        </div>

        {/* RIGHT: Full-Height Animated Stroke-Drawn Figure 6 Steering Chart */}
        <div className="lg:col-span-6 lg:h-full rounded-2xl border border-slate-800 bg-[#0D1320]/95 p-4 sm:p-5 flex flex-col gap-3 shadow-xl">
          <div className="shrink-0 flex flex-wrap items-start justify-between gap-2">
            <div>
              <div className="text-sm font-semibold text-white">
                Every Layer Tested: Safety Concepts vs. 50 Random Dials
              </div>
              <div className="text-xs text-slate-400">
                Teal = Opponent-Threat Dial · Shaded band = 50 Random 95% CI
              </div>
            </div>

            <button
              onClick={() => setShowAllSafety((v) => !v)}
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[10.5px] font-mono-code font-semibold border transition cursor-pointer ${
                showAllSafety
                  ? "bg-teal-500/15 border-teal-400/50 text-teal-200"
                  : "bg-slate-900 border-slate-700 text-slate-300 hover:text-white"
              }`}
            >
              <Layers className="w-3 h-3" />
              {showAllSafety ? "All 4 Safety On" : "+ Other 3 Concepts"}
            </button>
          </div>

          <div className="h-[235px] sm:h-[275px] lg:h-auto lg:flex-1 lg:min-h-0 w-full flex items-center">
            <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="xMidYMid meet" className="w-full h-full overflow-visible select-none">
            <defs>
              <clipPath id="rnd-band-clip">
                <rect x={padL} y={padT} width={plotW * rndDraw} height={plotH} />
              </clipPath>
            </defs>

            {/* Layer 13 highlight vertical spotlight */}
            <rect
              x={xAt(14) - 12}
              y={padT}
              width={24}
              height={plotH}
              rx="4"
              fill={showPeak ? "rgba(0,229,184,0.09)" : "transparent"}
            />

            {[88, 89, 90, 91, 92, 93].map((v) => (
              <g key={v}>
                <line x1={padL} x2={W - padR} y1={yAt(v)} y2={yAt(v)} stroke="#1E293B" strokeWidth="0.9" />
                <text
                  x={padL - 8}
                  y={yAt(v) + 3.5}
                  textAnchor="end"
                  fontSize="10"
                  fill="#64748B"
                  fontFamily="'Ubuntu Mono', monospace"
                >
                  {v}%
                </text>
              </g>
            ))}

            {/* Unsteered baseline dashed guide */}
            <line
              x1={padL}
              x2={W - padR}
              y1={yAt(baseline)}
              y2={yAt(baseline)}
              stroke="#475569"
              strokeWidth="1.1"
              strokeDasharray="3 3"
            />
            <text
              x={W - padR - 4}
              y={yAt(baseline) - 5}
              textAnchor="end"
              fontSize="8.5"
              fill="#64748B"
              fontFamily="'Ubuntu Mono', monospace"
            >
              Baseline 88.56%
            </text>

            {/* 50 Random Controls 95% CI Ribbon + Stroke-Drawn Mean Line */}
            {showRandom && (
              <g>
                <path
                  d={rndBandPath}
                  fill="rgba(148, 163, 184, 0.22)"
                  clipPath="url(#rnd-band-clip)"
                />
                <path
                  d={toSvgPath(rndPts)}
                  fill="none"
                  stroke="#94A3B8"
                  strokeWidth="2.1"
                  strokeDasharray={`${rndLen} ${rndLen}`}
                  strokeDashoffset={rndLen * (1 - rndDraw)}
                />
                {rndDraw > 0.55 && (
                  <g>
                    <rect
                      x={xAt(7.5) - 98}
                      y={yAt(88.24) - 10}
                      width="196"
                      height="15"
                      rx="4"
                      fill="#0D1320"
                      fillOpacity="0.92"
                    />
                    <text
                      x={xAt(7.5)}
                      y={yAt(88.24) + 1}
                      textAnchor="middle"
                      fontSize="9"
                      fill="#94A3B8"
                      fontFamily="'Ubuntu Mono', monospace"
                    >
                      50 Random Dials + 95% CI (~88.9%)
                    </text>
                  </g>
                )}
              </g>
            )}

            {/* Optional Other 3 Safety Concept Curves */}
            {showAllSafety &&
              showPeak &&
              otherCurves.map((c) => (
                <path
                  key={c.key}
                  d={c.path}
                  fill="none"
                  stroke={c.color}
                  strokeWidth="1.8"
                  strokeOpacity="0.72"
                  strokeDasharray={`${c.len} ${c.len}`}
                  strokeDashoffset={c.len * (1 - peakDraw)}
                />
              ))}

            {/* Hero Opponent-Threat Steering Curve + Leading Spark + Causal Gap Caliper */}
            {showPeak && (
              <g>
                <path
                  d={toSvgPath(threatPts)}
                  fill="none"
                  stroke="#00E5B8"
                  strokeWidth="3.3"
                  strokeLinecap="round"
                  strokeDasharray={`${threatLen} ${threatLen}`}
                  strokeDashoffset={threatLen * (1 - peakDraw)}
                />

                {peakDraw < 0.96 ? (
                  <g>
                    <circle cx={threatHead[0]} cy={threatHead[1]} r="9" fill="#00E5B8" opacity="0.28" />
                    <circle cx={threatHead[0]} cy={threatHead[1]} r="4" fill="#FFFFFF" stroke="#00E5B8" strokeWidth="2" />
                  </g>
                ) : (
                  <g className="animate-fade-in">
                    {/* Vertical +3.42 pp Causal Separation Caliper at Layer 13 */}
                    <line
                      x1={xAt(14)}
                      x2={xAt(14)}
                      y1={yAt(l13Peak) + 7}
                      y2={yAt(rndMean) - 4}
                      stroke="#5EEAD4"
                      strokeWidth="1.8"
                      strokeDasharray="3 2"
                    />
                    <rect
                      x={xAt(14) - 102}
                      y={(yAt(l13Peak) + yAt(rndMean)) / 2 - 11}
                      width="94"
                      height="21"
                      rx="6"
                      fill="#062B24"
                      stroke="#00E5B8"
                      strokeWidth="1"
                    />
                    <text
                      x={xAt(14) - 55}
                      y={(yAt(l13Peak) + yAt(rndMean)) / 2 + 3}
                      textAnchor="middle"
                      fontSize="9.5"
                      fontWeight="700"
                      fill="#5EEAD4"
                      fontFamily="'Ubuntu Mono', monospace"
                    >
                      +3.42 pp · z=5.84
                    </text>

                    <circle cx={xAt(14)} cy={yAt(l13Peak)} r="12" fill="#00E5B8" opacity="0.24" className="anim-alarm-pulse" />
                    <circle cx={xAt(14)} cy={yAt(l13Peak)} r="5" fill="#00E5B8" stroke="#FFFFFF" strokeWidth="2" />
                    <text
                      x={xAt(14) - 10}
                      y={yAt(l13Peak) - 11}
                      textAnchor="end"
                      fontSize="11"
                      fontWeight="700"
                      fill="#5EEAD4"
                      fontFamily="'Ubuntu Mono', monospace"
                    >
                      Peak at Layer 13: 92.38%
                    </text>
                  </g>
                )}
              </g>
            )}

            {meta.layer_labels.map((lbl, i) => (
              <text
                key={lbl}
                x={xAt(i)}
                y={H - padB + 16}
                textAnchor="middle"
                fontSize="9.5"
                fontWeight={i === 14 ? "700" : "400"}
                fill={i === 14 ? "#5EEAD4" : "#64748B"}
                fontFamily="'Ubuntu Mono', monospace"
              >
                {lbl === "Input" ? "In" : lbl === "Final" ? "Fin" : lbl}
              </text>
            ))}
            </svg>
          </div>

          {showAllSafety && (
            <div className="shrink-0 flex flex-wrap items-center gap-3 text-[10.5px] font-mono-code text-slate-300">
              <span className="inline-flex items-center gap-1">
                <span className="w-2.5 h-1 rounded-full bg-[#00E5B8]" /> Threats (opp.)
              </span>
              {OTHER_SAFETY.map((o) => (
                <span key={o.key} className="inline-flex items-center gap-1">
                  <span className="w-2.5 h-1 rounded-full" style={{ backgroundColor: o.color }} /> {o.label}
                </span>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
