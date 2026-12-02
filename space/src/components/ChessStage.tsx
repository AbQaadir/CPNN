import React from "react";
import { CinemaBoard, type BoardArrow } from "./CinemaBoard";

export interface ChessStageProps {
  baseFen: string;
  movesUci?: string[];
  moveStep?: number;
  flipped?: boolean;
  arrows?: BoardArrow[];
  pulseSquare?: { sq: string; color: "teal" |"coral" |"gold" } | null;
  moveTone?:"teal" |"coral" |"gold";
  callout?: { text: string; tone: "teal" |"coral" |"gold" |"slate" } | null;
  compact?: boolean;
  /** Interactive click-to-move props */
  interactive?: boolean;
  selectedSquare?: string | null;
  legalTargetSquares?: string[];
  hintSquare?: string | null;
  wrongMoveSquare?: string | null;
  rewindFlash?: boolean;
  onSquareClick?: (sq: string) => void;
  className?: string;
}

const CALLOUT_BADGE = {
  teal: "bg-teal-500/15 border-teal-400/50 text-teal-200",
  coral: "bg-rose-500/15 border-rose-400/50 text-rose-200",
  gold: "bg-amber-500/15 border-amber-400/50 text-amber-200",
  slate: "bg-slate-800/90 border-slate-700 text-slate-200",
};

/**
 * Pure 2D Cinematic Chessboard Stage:
 * Crisp square 2D Staunton board with slow voice-synced move glides and live click-to-move play.
 */
export const ChessStage: React.FC<ChessStageProps> = ({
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
  return (
    <div className={`w-full space-y-2 ${className}`}>
      {callout && (
        <div className="flex items-center justify-between gap-2 px-0.5">
          <div className="min-w-0 flex-1">
            <span
              className={`inline-block max-w-full truncate px-2.5 py-1 rounded-full border text-[11px] font-semibold tracking-wide ${CALLOUT_BADGE[callout.tone]}`}
              title={callout.text}
            >
              {callout.text}
            </span>
          </div>
        </div>
      )}

      <CinemaBoard
        baseFen={baseFen}
        movesUci={movesUci}
        moveStep={moveStep}
        flipped={flipped}
        arrows={arrows}
        pulseSquare={pulseSquare}
        moveTone={moveTone}
        callout={null}
        interactive={interactive}
        selectedSquare={selectedSquare}
        legalTargetSquares={legalTargetSquares}
        hintSquare={hintSquare}
        wrongMoveSquare={wrongMoveSquare}
        rewindFlash={rewindFlash}
        onSquareClick={onSquareClick}
      />
    </div>
  );
};
