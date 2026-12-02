import { useCallback, useEffect, useState } from "react";
import { Chess, type Square } from "chess.js";
import type { ShowcasePuzzle } from "../types";

export type PlayFeedbackTone = "idle" | "correct" | "leela_trap" | "wrong" | "solved";

export interface InteractivePuzzleState {
  ply: number;
  selectedSquare: string | null;
  legalTargetSquares: string[];
  hintLevel: 0 | 1 | 2;
  hintSquare: string | null;
  hintArrowUci: string | null;
  wrongMoveSquare: string | null;
  feedbackTone: PlayFeedbackTone;
  feedbackText: string;
  isSolved: boolean;
  attempts: number;
  handleSquareClick: (sq: string) => void;
  triggerHint: () => void;
  resetPuzzle: () => void;
}

export function getLegalTargetsForSquare(fen: string, fromSq: string): string[] {
  try {
    const game = new Chess(fen);
    const moves = game.moves({ square: fromSq as Square, verbose: true });
    return Array.from(new Set(moves.map((m) => m.to)));
  } catch {
    return [];
  }
}

export function isOwnPieceAtSquare(fen: string, sq: string): boolean {
  try {
    const game = new Chess(fen);
    const piece = game.get(sq as Square);
    return Boolean(piece && piece.color === game.turn());
  } catch {
    return false;
  }
}

/**
 * Reusable interactive puzzle hook powered by chess.js:
 * - Click a piece -> shows legal moves
 * - Click a legal target -> validates against puzzle solution (or alternate checkmate)
 * - Detects when the player falls for Leela's exact unsteered blunder!
 * - Auto-plays opponent reply after 520ms until checkmate is complete.
 */
export function useInteractivePuzzle(
  puzzle: ShowcasePuzzle,
  enabled: boolean,
  onSolved?: (puzzleId: string) => void
): InteractivePuzzleState {
  const [ply, setPly] = useState(0);
  const [selectedSquare, setSelectedSquare] = useState<string | null>(null);
  const [legalTargetSquares, setLegalTargetSquares] = useState<string[]>([]);
  const [hintLevel, setHintLevel] = useState<0 | 1 | 2>(0);
  const [wrongMoveSquare, setWrongMoveSquare] = useState<string | null>(null);
  const [feedbackTone, setFeedbackTone] = useState<PlayFeedbackTone>("idle");
  const [feedbackText, setFeedbackText] = useState("");
  const [isSolved, setIsSolved] = useState(false);
  const [waitingReply, setWaitingReply] = useState(false);
  const [attempts, setAttempts] = useState(0);

  const resetPuzzle = useCallback(() => {
    setPly(0);
    setSelectedSquare(null);
    setLegalTargetSquares([]);
    setHintLevel(0);
    setWrongMoveSquare(null);
    setFeedbackTone("idle");
    setFeedbackText(
      `Your turn (${puzzle.turn === "w" ? "White" : "Black"}): click a piece on the board to find the winning move!`
    );
    setIsSolved(false);
    setWaitingReply(false);
    setAttempts(0);
  }, [puzzle.turn]);

  // Reset cleanly whenever puzzle changes or mode turns on
  useEffect(() => {
    resetPuzzle();
  }, [puzzle.puzzle_id, enabled, resetPuzzle]);

  // Clear wrong-move flash after 900ms
  useEffect(() => {
    if (!wrongMoveSquare) return;
    const id = window.setTimeout(() => setWrongMoveSquare(null), 900);
    return () => window.clearTimeout(id);
  }, [wrongMoveSquare]);

  // Auto-play opponent forced reply when ply is odd (1, 3, ...) and not yet finished
  useEffect(() => {
    if (!waitingReply || isSolved) return;
    if (ply >= puzzle.solution_uci.length) {
      setWaitingReply(false);
      setIsSolved(true);
      return;
    }
    const id = window.setTimeout(() => {
      const oppSan = puzzle.solution_san[ply] ?? "";
      const nextPly = ply + 1;
      setPly(nextPly);
      setWaitingReply(false);
      if (nextPly >= puzzle.solution_uci.length) {
        setIsSolved(true);
        setFeedbackTone("solved");
        setFeedbackText(`Checkmate! You beat unsteered Leela (${puzzle.solution_san.join(" ")})!`);
        onSolved?.(puzzle.puzzle_id);
      } else {
        setFeedbackTone("correct");
        setFeedbackText(`Opponent replied ${oppSan} — now finish the attack!`);
      }
    }, 640);
    return () => window.clearTimeout(id);
  }, [waitingReply, ply, isSolved, puzzle, onSolved]);

  const expectedUci = puzzle.solution_uci[ply] ?? "";
  const hintSquare = hintLevel >= 1 && expectedUci.length >= 2 && !isSolved ? expectedUci.slice(0, 2) : null;
  const hintArrowUci = hintLevel >= 2 && expectedUci.length >= 4 && !isSolved ? expectedUci : null;

  const handleSquareClick = useCallback(
    (sq: string) => {
      if (!enabled || isSolved || waitingReply) return;

      const currentFen = puzzle.pv_fens[ply] ?? puzzle.fen;

      // Clicking already selected square -> deselect
      if (selectedSquare === sq) {
        setSelectedSquare(null);
        setLegalTargetSquares([]);
        return;
      }

      // If a source piece is already selected and clicked square is a legal target -> play move!
      if (selectedSquare && legalTargetSquares.includes(sq)) {
        const expected = puzzle.solution_uci[ply] ?? "";
        const expectedFrom = expected.slice(0, 2);
        const expectedTo = expected.slice(2, 4);
        const promo = expected.length === 5 ? expected[4] : "q";

        let playedSan = `${selectedSquare}${sq}`;
        let isAltMate = false;
        try {
          const g = new Chess(currentFen);
          const mv = g.move({ from: selectedSquare as Square, to: sq as Square, promotion: promo });
          if (mv) {
            playedSan = mv.san;
            isAltMate = g.isCheckmate();
          }
        } catch {
          // ignore
        }

        const isExactSolution = selectedSquare === expectedFrom && sq === expectedTo;
        setSelectedSquare(null);
        setLegalTargetSquares([]);

        if (isExactSolution || isAltMate) {
          const nextPly = ply + 1;
          setHintLevel(0);
          setWrongMoveSquare(null);

          if (isAltMate || nextPly >= puzzle.solution_uci.length) {
            setPly(puzzle.solution_uci.length);
            setIsSolved(true);
            setFeedbackTone("solved");
            setFeedbackText(`Checkmate! ${playedSan} — You solved what unsteered Leela missed!`);
            onSolved?.(puzzle.puzzle_id);
          } else {
            setPly(nextPly);
            setWaitingReply(true);
            setFeedbackTone("correct");
            setFeedbackText(`Brilliant! ${playedSan}!! Waiting for opponent's forced reply...`);
          }
        } else {
          setAttempts((a) => a + 1);
          setWrongMoveSquare(sq);
          const leelaBlunder = puzzle.by_alpha["0"];
          const isLeelaBlunder =
            ply === 0 &&
            selectedSquare === leelaBlunder.top_uci.slice(0, 2) &&
            sq === leelaBlunder.top_uci.slice(2, 4);

          if (isLeelaBlunder) {
            setFeedbackTone("leela_trap");
            setFeedbackText(
              `Whoa! ${playedSan} is the EXACT safe blunder Leela fell for! Try a bolder sacrifice instead.`
            );
          } else {
            setFeedbackTone("wrong");
            setFeedbackText(
              `${playedSan} lets the opponent escape! Look for a forcing sacrifice (or tap Hint).`
            );
          }
        }
        return;
      }

      // Otherwise, if user clicked one of their own pieces -> select & show legal targets
      if (isOwnPieceAtSquare(currentFen, sq)) {
        const targets = getLegalTargetsForSquare(currentFen, sq);
        setSelectedSquare(sq);
        setLegalTargetSquares(targets);
      } else {
        setSelectedSquare(null);
        setLegalTargetSquares([]);
      }
    },
    [enabled, isSolved, waitingReply, puzzle, ply, selectedSquare, legalTargetSquares, onSolved]
  );

  const triggerHint = useCallback(() => {
    if (isSolved) return;
    setHintLevel((lvl) => (lvl < 2 ? ((lvl + 1) as 1 | 2) : 2));
  }, [isSolved]);

  return {
    ply,
    selectedSquare,
    legalTargetSquares,
    hintLevel,
    hintSquare,
    hintArrowUci,
    wrongMoveSquare,
    feedbackTone,
    feedbackText,
    isSolved,
    attempts,
    handleSquareClick,
    triggerHint,
    resetPuzzle,
  };
}
