import React, { useMemo } from "react";
import { ChessPieceSVG } from "./ChessPiecesSVG";

export interface BoardArrow {
  uci: string;
  color: "teal" |"coral" |"gold";
  dashed?: boolean;
  label?: string;
}

interface CinemaBoardProps {
  /** Starting FEN (step 0) */
  baseFen: string;
  /** Ordered UCI moves from baseFen to animate smoothly along */
  movesUci?: string[];
  /** Number of moves applied (0 = baseFen, 1 = after movesUci[0], etc.) */
  moveStep?: number;
  /** Flip perspective for Black */
  flipped?: boolean;
  /** Optional glowing arrows overlaid on the board */
  arrows?: BoardArrow[];
  /** Optional square highlight (e.g. 'h7' or 'h8') with glow pulse */
  pulseSquare?: { sq: string; color: "teal" |"coral" |"gold" } | null;
  /** Highlight tone for the most recently animated move */
  moveTone?:"teal" |"coral" |"gold";
  /** Optional floating cinematic callout banner anchored near top of board */
  callout?: { text: string; tone: "teal" |"coral" |"gold" |"slate" } | null;
  /** Interactive play mode props */
  interactive?: boolean;
  selectedSquare?: string | null;
  legalTargetSquares?: string[];
  hintSquare?: string | null;
  wrongMoveSquare?: string | null;
  rewindFlash?: boolean;
  onSquareClick?: (sq: string) => void;
  className?: string;
}

interface TrackedPiece {
  id: string;
  piece: string;
  row: number; // 0 = rank 8, 7 = rank 1
  col: number; // 0 = file a, 7 = file h
}

function sqToRC(sq: string): { row: number; col: number } | null {
  if (!sq || sq.length < 2) return null;
  const col = sq.charCodeAt(0) - 97;
  const row = 8 - Number(sq[1]);
  if (col < 0 || col > 7 || row < 0 || row > 7) return null;
  return { row, col };
}

function uciToBoardCoords(uci: string, flipped: boolean) {
  if (!uci || uci.length < 4) return null;
  const from = sqToRC(uci.slice(0, 2));
  const to = sqToRC(uci.slice(2, 4));
  if (!from || !to) return null;
  const c1 = flipped ? 7 - from.col : from.col;
  const r1 = flipped ? 7 - from.row : from.row;
  const c2 = flipped ? 7 - to.col : to.col;
  const r2 = flipped ? 7 - to.row : to.row;
  return {
    x1: c1 * 64 + 32,
    y1: r1 * 64 + 32,
    x2: c2 * 64 + 32,
    y2: r2 * 64 + 32,
    fromRow: r1,
    fromCol: c1,
    toRow: r2,
    toCol: c2,
  };
}

/**
 * Builds stable piece IDs from baseFen and applies movesUci[0..moveStep-1]
 * so moving pieces keep the exact same React key and glide smoothly via CSS transform!
 */
function computeTrackedPieces(baseFen: string, movesUci: string[], moveStep: number): TrackedPiece[] {
  const rows = baseFen.split(" ")[0].split("/");
  let pieces: TrackedPiece[] = [];
  let seq = 0;

  rows.forEach((rowStr, r) => {
    let c = 0;
    for (const ch of rowStr) {
      if (ch >="1" && ch <="8") {
        c += Number(ch);
      } else {
        pieces.push({ id: `p-${seq++}-${ch}`, piece: ch, row: r, col: c });
        c += 1;
      }
    }
  });

  const steps = Math.min(moveStep, movesUci.length);
  for (let i = 0; i < steps; i++) {
    const uci = movesUci[i];
    if (!uci || uci.length < 4) continue;
    const from = sqToRC(uci.slice(0, 2));
    const to = sqToRC(uci.slice(2, 4));
    if (!from || !to) continue;

    // Remove any captured piece on destination square
    pieces = pieces.filter((p) => !(p.row === to.row && p.col === to.col));

    // Move piece (handle promotion char if present)
    const mover = pieces.find((p) => p.row === from.row && p.col === from.col);
    if (mover) {
      mover.row = to.row;
      mover.col = to.col;
      if (uci.length === 5) {
        const promo = uci[4];
        mover.piece = mover.piece === mover.piece.toUpperCase() ? promo.toUpperCase() : promo.toLowerCase();
      }
      // Handle castling rook glide
      if (mover.piece.toLowerCase() === "k" && Math.abs(to.col - from.col) === 2) {
        const rookFromCol = to.col > from.col ? 7 : 0;
        const rookToCol = to.col > from.col ? 5 : 3;
        const rook = pieces.find((p) => p.row === from.row && p.col === rookFromCol);
        if (rook) rook.col = rookToCol;
      }
    }
  }

  return pieces;
}

const ARROW_HEX = {
  teal: "#00E5B8",
  coral: "#FB7185",
  gold: "#FBBF24",
};

const CALLOUT_STYLES = {
  teal: "bg-teal-950/90 border-teal-400/70 text-teal-100 shadow-teal-500/20",
  coral: "bg-rose-950/90 border-rose-400/70 text-rose-100 shadow-rose-500/20",
  gold: "bg-amber-950/90 border-amber-400/70 text-amber-100 shadow-amber-500/20",
  slate: "bg-slate-900/90 border-slate-600/70 text-slate-100 shadow-black/40",
};

export const CinemaBoard: React.FC<CinemaBoardProps> = ({
  baseFen,
  movesUci = [],
  moveStep = 0,
  flipped = false,
  arrows = [],
  pulseSquare = null,
  moveTone = "teal",
  callout = null,
  interactive = false,
  selectedSquare = null,
  legalTargetSquares = [],
  hintSquare = null,
  wrongMoveSquare = null,
  rewindFlash = false,
  onSquareClick,
  className = "",
}) => {
  const pieces = useMemo(
    () => computeTrackedPieces(baseFen, movesUci, moveStep),
    [baseFen, movesUci, moveStep]
  );

  const pieceBySq = useMemo(() => {
    const map = new Set<string>();
    for (const p of pieces) {
      const f = String.fromCharCode(97 + p.col);
      const rk = String(8 - p.row);
      map.add(`${f}${rk}`);
    }
    return map;
  }, [pieces]);

  const legalSet = useMemo(() => new Set(legalTargetSquares), [legalTargetSquares]);

  const lastMoveCoords = useMemo(() => {
    if (moveStep <= 0 || !movesUci[moveStep - 1]) return null;
    return uciToBoardCoords(movesUci[moveStep - 1], flipped);
  }, [movesUci, moveStep, flipped]);

  const pulseRC = useMemo(() => {
    if (!pulseSquare) return null;
    const rc = sqToRC(pulseSquare.sq);
    if (!rc) return null;
    return {
      row: flipped ? 7 - rc.row : rc.row,
      col: flipped ? 7 - rc.col : rc.col,
      color: pulseSquare.color,
    };
  }, [pulseSquare, flipped]);

  const files = flipped ? ["h","g","f","e","d","c","b","a"] : ["a","b","c","d","e","f","g","h"];
  const ranks = flipped ? ["1","2","3","4","5","6","7","8"] : ["8","7","6","5","4","3","2","1"];

  return (
    <div
      className={`relative w-full aspect-square rounded-xl p-1.5 bg-[#0F172A] border border-slate-700/75 shadow-[0_24px_64px_rgba(0,0,0,0.65)] select-none ${className}`}
    >
      <div className="relative w-full h-full rounded-md overflow-hidden ring-1 ring-slate-600/45 bg-[#1B2434]">
        {/* 1. 8x8 Board Squares Grid */}
        <div className="absolute inset-0 grid grid-cols-8 grid-rows-8">
          {Array.from({ length: 64 }).map((_, idx) => {
            const r = Math.floor(idx / 8);
            const c = idx % 8;
            const isLight = (r + c) % 2 === 0;
            const isLastFrom = lastMoveCoords && lastMoveCoords.fromRow === r && lastMoveCoords.fromCol === c;
            const isLastTo = lastMoveCoords && lastMoveCoords.toRow === r && lastMoveCoords.toCol === c;

            const origR = flipped ? 7 - r : r;
            const origC = flipped ? 7 - c : c;
            const sqName = `${String.fromCharCode(97 + origC)}${8 - origR}`;
            const isSelected = interactive && selectedSquare === sqName;
            const isLegalTarget = interactive && legalSet.has(sqName);
            const isHintSq = interactive && hintSquare === sqName;
            const isWrongSq = interactive && wrongMoveSquare === sqName;
            const hasPiece = pieceBySq.has(sqName);

            return (
              <div
                key={idx}
                data-square={sqName}
                onClick={interactive && onSquareClick ? () => onSquareClick(sqName) : undefined}
                className={`relative ${interactive ? "cursor-pointer" : ""}`}
                style={{
                  backgroundColor: isLight ? "#E2DAC9" : "#334B62",
                }}
              >
                {(isLastFrom || isLastTo) && (
                  <div
                    className="absolute inset-0 transition-opacity duration-500 pointer-events-none"
                    style={{
                      backgroundColor:
                        moveTone === "coral"
                          ? isLastTo
                            ? "rgba(251, 113, 133, 0.48)"
                            : "rgba(251, 113, 133, 0.24)"
                          : isLastTo
                            ? "rgba(0, 229, 184, 0.44)"
                            : "rgba(0, 229, 184, 0.22)",
                    }}
                  />
                )}
                {isSelected && (
                  <div
                    className="absolute inset-0 pointer-events-none ring-2 ring-inset ring-teal-300"
                    style={{ backgroundColor: "rgba(0, 229, 184, 0.42)" }}
                  />
                )}
                {isHintSq && !isSelected && (
                  <div
                    className="absolute inset-0 pointer-events-none animate-pulse ring-2 ring-inset ring-amber-300"
                    style={{ backgroundColor: "rgba(251, 191, 36, 0.36)" }}
                  />
                )}
                {isWrongSq && (
                  <div
                    className="absolute inset-0 pointer-events-none animate-pulse"
                    style={{ backgroundColor: "rgba(244, 63, 94, 0.55)" }}
                  />
                )}
                {isLegalTarget && (
                  <div className="absolute inset-0 pointer-events-none z-30 flex items-center justify-center">
                    {hasPiece ? (
                      <div className="w-[86%] h-[86%] rounded-full border-[4px] border-teal-300/90 shadow-[0_0_12px_rgba(0,229,184,0.7)]" />
                    ) : (
                      <div className="w-[30%] h-[30%] rounded-full bg-teal-300/90 shadow-[0_0_10px_rgba(0,229,184,0.8)]" />
                    )}
                  </div>
                )}
                {c === 0 && (
                  <span
                    className="absolute top-0.5 left-1 text-[10px] font-mono-code font-bold leading-none opacity-80"
                    style={{ color: isLight ? "#334B62" : "#E2DAC9" }}
                  >
                    {ranks[r]}
                  </span>
                )}
                {r === 7 && (
                  <span
                    className="absolute bottom-0.5 right-1 text-[10px] font-mono-code font-bold leading-none opacity-80"
                    style={{ color: isLight ? "#334B62" : "#E2DAC9" }}
                  >
                    {files[c]}
                  </span>
                )}
              </div>
            );
          })}
        </div>

        {/* Subtle radial studio spotlight sheen */}
        <div
          className="absolute inset-0 pointer-events-none z-10"
          style={{
            background: "radial-gradient(circle at 30% 20%, rgba(255,250,240,0.08), transparent 65%)",
          }}
        />

      {/* 2. Optional Pulsing Target Square + Expanding Shockwave Ring */}
      {pulseRC && (
        <div
          className="absolute w-[12.5%] h-[12.5%] pointer-events-none z-10 flex items-center justify-center"
          style={{
            left: `${pulseRC.col * 12.5}%`,
            top: `${pulseRC.row * 12.5}%`,
          }}
        >
          <div
            className="absolute w-[82%] h-[82%] rounded-full border-2 anim-shockwave"
            style={{
              borderColor: ARROW_HEX[pulseRC.color],
              boxShadow: `0 0 18px ${ARROW_HEX[pulseRC.color]}aa`,
            }}
          />
          <div
            className="w-[88%] h-[88%] rounded-lg border-[3px] animate-pulse"
            style={{
              borderColor: ARROW_HEX[pulseRC.color],
              boxShadow: `0 0 18px ${ARROW_HEX[pulseRC.color]}88, inset 0 0 12px ${ARROW_HEX[pulseRC.color]}55`,
            }}
          />
        </div>
      )}

      {/* 2b. Subtle Landing Ripple on Latest Animated Move */}
      {lastMoveCoords && !interactive && (
        <div
          key={`${baseFen}-ripple-${moveStep}-${moveTone}`}
          className="absolute w-[12.5%] h-[12.5%] pointer-events-none z-10 flex items-center justify-center"
          style={{
            left: `${lastMoveCoords.toCol * 12.5}%`,
            top: `${lastMoveCoords.toRow * 12.5}%`,
          }}
        >
          <div
            className="w-[74%] h-[74%] rounded-full border-2 anim-shockwave"
            style={{
              borderColor: ARROW_HEX[moveTone],
            }}
          />
        </div>
      )}

      {/* 2c. Rewind Shimmer Sweep (before blunder replay) */}
      {rewindFlash && (
        <div className="absolute inset-0 pointer-events-none z-30 overflow-hidden">
          <div
            className="w-1/2 h-full anim-rewind-sweep"
            style={{
              background:
                "linear-gradient(90deg, transparent, rgba(251, 191, 36, 0.28), rgba(251, 113, 133, 0.2), transparent)",
            }}
          />
        </div>
      )}

      {/* 3. Smoothly Gliding Vector Staunton Pieces (keyed by baseFen so puzzle switches snap cleanly!) */}
      <div key={baseFen} className="absolute inset-0 pointer-events-none z-20">
        {pieces.map((p) => {
          const dispRow = flipped ? 7 - p.row : p.row;
          const dispCol = flipped ? 7 - p.col : p.col;
          return (
            <div
              key={p.id}
              className={`absolute w-[12.5%] h-[12.5%] p-[3%] transition-transform ease-[cubic-bezier(0.42,0,0.2,1)] ${
                interactive ? "duration-[380ms]" : "duration-[1100ms]"
              }`}
              style={{
                transform: `translate(${dispCol * 100}%, ${dispRow * 100}%)`,
              }}
            >
              <ChessPieceSVG piece={p.piece} />
            </div>
          );
        })}
      </div>

      {/* 4. Glowing Move Arrows SVG Overlay */}
      {arrows.length > 0 && (
        <svg viewBox="0 0 512 512" className="absolute inset-0 w-full h-full pointer-events-none z-30">
          <defs>
            {(["teal","coral","gold"] as const).map((c) => (
              <marker
                key={c}
                id={`cinema-arrow-${c}`}
                markerWidth="5.5"
                markerHeight="5.5"
                refX="3.8"
                refY="2.75"
                orient="auto"
              >
                <path d="M0,0.4 L5.2,2.75 L0,5.1 Z" fill={ARROW_HEX[c]} />
              </marker>
            ))}
          </defs>
          {arrows.map((ar, idx) => {
            const coords = uciToBoardCoords(ar.uci, flipped);
            if (!coords) return null;
            // Shorten tip slightly so arrowhead lands crisply on center of target square
            const dx = coords.x2 - coords.x1;
            const dy = coords.y2 - coords.y1;
            const len = Math.hypot(dx, dy) || 1;
            const trim = 14;
            const x2 = coords.x2 - (dx / len) * trim;
            const y2 = coords.y2 - (dy / len) * trim;
            const hex = ARROW_HEX[ar.color];

            return (
              <g key={`${ar.uci}-${ar.color}-${idx}`}>
                {/* Soft outer glow */}
                <line
                  x1={coords.x1}
                  y1={coords.y1}
                  x2={x2}
                  y2={y2}
                  stroke={hex}
                  strokeWidth={ar.dashed ? "11" : "15"}
                  strokeOpacity="0.22"
                  strokeLinecap="round"
                />
                <line
                  x1={coords.x1}
                  y1={coords.y1}
                  x2={x2}
                  y2={y2}
                  stroke={hex}
                  strokeWidth={ar.dashed ? "7.5" : "9.5"}
                  strokeDasharray={ar.dashed ? "11 8" : undefined}
                  className={ar.dashed ? "anim-signal-flow" : undefined}
                  strokeLinecap="round"
                  strokeOpacity="0.94"
                  markerEnd={`url(#cinema-arrow-${ar.color})`}
                />
              </g>
            );
          })}
        </svg>
      )}

      {/* 5. Optional Cinematic Callout Pill */}
      {callout && (
        <div className="absolute top-3 left-1/2 -translate-x-1/2 z-40 pointer-events-none">
          <div
            className={`px-3.5 py-1.5 rounded-full border backdrop-blur-md text-xs font-semibold tracking-wide shadow-xl whitespace-nowrap animate-fade-in ${CALLOUT_STYLES[callout.tone]}`}
          >
            {callout.text}
          </div>
        </div>
      )}
      </div>
    </div>
  );
};
