import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { BookOpen, CheckCircle2, Github } from "lucide-react";
import type { FilmCue, ReproBundle } from "./types";
import rawTimings from "./film/timings.json";
import { MovieTransportBar, type SceneChapter } from "./components/MovieTransportBar";
import { Scene1MeetLeela } from "./scenes/Scene1MeetLeela";
import { IntroPage1SearchTree } from "./scenes/intro/IntroPage1SearchTree";
import { IntroPage2LeelaBrain } from "./scenes/intro/IntroPage2LeelaBrain";
import { IntroPage3Paradox } from "./scenes/intro/IntroPage3Paradox";
import { Scene2ThreeMysteries } from "./scenes/Scene2ThreeMysteries";
import { Scene3BrainScan } from "./scenes/Scene3BrainScan";
import { Scene3Culprit } from "./scenes/Scene3Culprit";
import { Scene5PlayAndSteer } from "./scenes/Scene5PlayAndSteer";
import { Scene5RescueMosaic } from "./scenes/Scene5RescueMosaic";
import { Scene6NotLuck } from "./scenes/Scene6NotLuck";
import { Scene7Finale } from "./scenes/Scene7Finale";

// Code-split lazy-loaded 3D obsidian & metallic silver background (active ONLY on landing Title Card)
const LandingChessBackground = lazy(() => import("./components/LandingChessBackground"));

const CUES = rawTimings as FilmCue[];
const FILM_DURATION_SEC = CUES.length > 0 ? CUES[CUES.length - 1].end : 433.875;

const CHAPTER_META = [
  { id: 0, shortTitle: "Search Tree", fullTitle: "Classical Tree Search" },
  { id: 1, shortTitle: "Leela Brain", fullTitle: "Leela's Zero-Search Brain" },
  { id: 2, shortTitle: "Paradox", fullTitle: "The 88.56% Paradox" },
  { id: 3, shortTitle: "3 Blunders", fullTitle: "Three Real Puzzles Leela Missed" },
  { id: 4, shortTitle: "Brain Scan", fullTitle: "Inside Leela's 15-Floor Brain" },
  { id: 5, shortTitle: "Culprit", fullTitle: "Bold Tactician vs. Safety Habit" },
  { id: 6, shortTitle: "Play & Dial", fullTitle: "Play Puzzles & Steer Layer 13" },
  { id: 7, shortTitle: "8,595 Rescue", fullTitle: "0% → 71.69% Forgotten Puzzle Rescue" },
  { id: 8, shortTitle: "Not Luck", fullTitle: "10,000 Puzzles vs. 50 Random Dials" },
  { id: 9, shortTitle: "Verified", fullTitle: "Final Verdict & Reproduction" },
];

export default function App() {
  const [bundle, setBundle] = useState<ReproBundle | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Master Audio-Clock Cinema State
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const mainRef = useRef<HTMLElement | null>(null);
  const [showTitleCard, setShowTitleCard] = useState(true);
  const [currentTimeSec, setCurrentTimeSec] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [muted, setMuted] = useState(false);
  const [showCaptions, setShowCaptions] = useState(false);
  const [audioNotice, setAudioNotice] = useState<string | null>(null);

  // Shared Interactive State (synced across Movie & Playable Puzzles)
  const [alpha, setAlpha] = useState(-0.5);
  const [labInitialTab, setLabInitialTab] = useState<"steer" |"play">("steer");
  const [solvedPuzzleIds, setSolvedPuzzleIds] = useState<string[]>([]);

  const chapters: SceneChapter[] = useMemo(() => {
    return CHAPTER_META.map((m) => {
      const sceneCues = CUES.filter((c) => c.scene === m.id);
      return {
        ...m,
        startSec: sceneCues[0]?.start ?? 0,
        endSec: sceneCues[sceneCues.length - 1]?.end ?? FILM_DURATION_SEC,
      };
    });
  }, []);

  useEffect(() => {
    fetch("./data/repro_bundle.json")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status} loading repro_bundle.json`);
        return res.json();
      })
      .then((data: ReproBundle) => setBundle(data))
      .catch((err) => setError(String(err)));
  }, []);

  const handlePuzzleSolved = useCallback((puzzleId: string) => {
    setSolvedPuzzleIds((prev) => (prev.includes(puzzleId) ? prev : [...prev, puzzleId]));
  }, []);

  // Derive exact active cue, scene index, and intra-cue progress from master audio clock
  const activeCue: FilmCue = useMemo(() => {
    const t = Math.max(0, currentTimeSec);
    return CUES.find((c) => t >= c.start && t < c.end) ?? CUES[CUES.length - 1];
  }, [currentTimeSec]);

  const currentScene = activeCue.scene;
  const cueProgress = useMemo(() => {
    const span = Math.max(0.05, activeCue.end - activeCue.start);
    return Math.max(0, Math.min(1, (currentTimeSec - activeCue.start) / span));
  }, [activeCue, currentTimeSec]);

  // 60fps audio clock poller while playing
  useEffect(() => {
    if (!isPlaying) return;
    let raf = 0;
    const tick = () => {
      const el = audioRef.current;
      if (el) setCurrentTimeSec(el.currentTime);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [isPlaying]);

  useEffect(() => {
    if (audioRef.current) audioRef.current.muted = muted;
  }, [muted]);

  // Reset mobile scroll position to top whenever scene or title card changes
  useEffect(() => {
    mainRef.current?.scrollTo({ top: 0 });
  }, [currentScene, showTitleCard]);

  /** Always unmutes & starts Kokoro-82M voice synchronously inside user click gesture */
  const playAudioWithVoice = useCallback((targetSec?: number) => {
    const el = audioRef.current;
    if (!el) return;
    el.muted = false;
    el.volume = 1.0;
    setMuted(false);
    setAudioNotice(null);

    if (typeof targetSec === "number") {
      const clamped = Math.max(0, Math.min(FILM_DURATION_SEC - 0.05, targetSec));
      setCurrentTimeSec(clamped);
      if (el.readyState >= 1) {
        el.currentTime = clamped;
      } else if (clamped > 0) {
        const onMeta = () => {
          el.currentTime = clamped;
          el.removeEventListener("loadedmetadata", onMeta);
        };
        el.addEventListener("loadedmetadata", onMeta);
      }
    }

    const promise = el.play();
    if (promise) {
      promise
        .then(() => {
          setIsPlaying(true);
          setAudioNotice(null);
        })
        .catch(() => {
          setIsPlaying(false);
          setAudioNotice("Tap Play once more to enable browser audio.");
        });
    } else {
      setIsPlaying(true);
    }
  }, []);

  const pauseAudio = useCallback(() => {
    const el = audioRef.current;
    if (el && !el.paused) el.pause();
    setIsPlaying(false);
  }, []);

  const seekSec = useCallback(
    (sec: number, autoPlay?: boolean) => {
      const clamped = Math.max(0, Math.min(FILM_DURATION_SEC - 0.05, sec));
      if (autoPlay) {
        playAudioWithVoice(clamped);
        return;
      }
      setCurrentTimeSec(clamped);
      const el = audioRef.current;
      if (el) {
        if (el.readyState >= 1) {
          el.currentTime = clamped;
        } else if (clamped > 0) {
          const onMeta = () => {
            el.currentTime = clamped;
            el.removeEventListener("loadedmetadata", onMeta);
          };
          el.addEventListener("loadedmetadata", onMeta);
        }
      }
    },
    [playAudioWithVoice]
  );

  const seekToVisual = useCallback(
    (visual: string, autoPlay = false) => {
      const cue = CUES.find((c) => c.visual === visual);
      if (!cue) return;
      setShowTitleCard(false);
      seekSec(cue.start + 0.02, autoPlay);
    },
    [seekSec]
  );

  const handleStartMovie = useCallback(() => {
    setShowTitleCard(false);
    setLabInitialTab("steer");
    playAudioWithVoice(0);
  }, [playAudioWithVoice]);

  const handleJumpToPlayLab = useCallback(() => {
    setShowTitleCard(false);
    setLabInitialTab("play");
    pauseAudio();
    const ch = chapters[6]; // Scene 7: Play & Dial
    seekSec(ch ? ch.startSec + 0.02 : 0, false);
  }, [chapters, pauseAudio, seekSec]);

  const handleSelectScene = useCallback(
    (sceneIdx: number) => {
      const clamped = Math.max(0, Math.min(chapters.length - 1, sceneIdx));
      setShowTitleCard(false);
      const ch = chapters[clamped];
      if (ch) seekSec(ch.startSec + 0.02, isPlaying);
    },
    [chapters, isPlaying, seekSec]
  );

  const handleNextScene = useCallback(() => {
    handleSelectScene(Math.min(chapters.length - 1, currentScene + 1));
  }, [chapters.length, currentScene, handleSelectScene]);

  const handlePrevScene = useCallback(() => {
    handleSelectScene(Math.max(0, currentScene - 1));
  }, [currentScene, handleSelectScene]);

  const handleTogglePlay = useCallback(() => {
    if (isPlaying) {
      pauseAudio();
    } else if (currentTimeSec >= FILM_DURATION_SEC - 0.2) {
      playAudioWithVoice(0);
    } else {
      playAudioWithVoice();
    }
  }, [isPlaying, pauseAudio, currentTimeSec, playAudioWithVoice]);

  const handleReplay = useCallback(() => {
    setShowTitleCard(false);
    setLabInitialTab("steer");
    playAudioWithVoice(0);
  }, [playAudioWithVoice]);

  // Global Keyboard Shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

      if (e.code === "Space") {
        e.preventDefault();
        if (showTitleCard) {
          handleStartMovie();
        } else {
          handleTogglePlay();
        }
      } else if (e.key === "ArrowRight") {
        if (showTitleCard) {
          handleStartMovie();
        } else {
          handleNextScene();
        }
      } else if (e.key === "ArrowLeft" && !showTitleCard) {
        handlePrevScene();
      } else if (e.key.toLowerCase() === "m" && !showTitleCard) {
        setMuted((v) => !v);
      } else if (e.key.toLowerCase() === "c" && !showTitleCard) {
        setShowCaptions((v) => !v);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [showTitleCard, handleStartMovie, handleTogglePlay, handleNextScene, handlePrevScene]);

  // Order puzzles cleanly so our 3 featured story examples come first:
  // [0] 17b4x (Qxh7+ Queen sac), [1] 6qcvN (Rh2+ Rook sac), [2] 12Vtt (Qxf8+ Back-rank), followed by remaining puzzles
  const orderedPuzzles = useMemo(() => {
    if (!bundle) return [];
    const byId = new Map(bundle.showcase_puzzles.map((p) => [p.puzzle_id, p]));
    const priorityIds = ["17b4x","6qcvN","12Vtt","5HFGx","1Gj8u","1on2a","5oIT7","7ZQ4t"];
    const first = priorityIds.map((id) => byId.get(id)).filter((p): p is NonNullable<typeof p> => Boolean(p));
    const rest = bundle.showcase_puzzles.filter((p) => !priorityIds.includes(p.puzzle_id));
    return [...first, ...rest];
  }, [bundle]);

  if (error) {
    return (
      <div className="min-h-screen flex items-center justify-center p-6 text-rose-300 font-mono-code text-sm">
        Failed to load reproduction bundle: {error}
      </div>
    );
  }

  if (!bundle || orderedPuzzles.length === 0) {
    return (
      <div className="min-h-screen flex flex-col items-center justify-center gap-3 text-slate-400">
        <div className="w-8 h-8 rounded-full border-2 border-teal-400 border-t-transparent animate-spin" />
        <p className="text-xs font-mono-code">Loading verified Strict-FP32 chess film...</p>
      </div>
    );
  }

  const featured3 = orderedPuzzles.slice(0, 3);
  const activeChapter = chapters[currentScene] ?? chapters[0];

  return (
    <div className="relative h-[100dvh] overflow-hidden text-slate-100 flex flex-col">
      {/* Luxury 3D Obsidian & Silver Chess Studio Background — Landing Page ONLY */}
      {showTitleCard && (
        <Suspense fallback={null}>
          <LandingChessBackground />
        </Suspense>
      )}

      {/* Master Narration Audio Clock (Kokoro-82M af_heart @ 0.88x) */}
      <audio
        ref={audioRef}
        src="./film/narration.m4a"
        preload="auto"
        onTimeUpdate={(e) => setCurrentTimeSec(e.currentTarget.currentTime)}
        onSeeked={(e) => setCurrentTimeSec(e.currentTarget.currentTime)}
        onPlay={() => setIsPlaying(true)}
        onPause={() => setIsPlaying(false)}
        onEnded={() => {
          setIsPlaying(false);
          setCurrentTimeSec(FILM_DURATION_SEC);
        }}
      />

      {/* Minimal Calm Theater Top Bar */}
      <header
        className={`relative shrink-0 z-40 h-14 backdrop-blur-md border-b transition-colors duration-500 ${
          showTitleCard
            ? "bg-[#060910]/55 border-slate-800/45"
            : "bg-[#070B12]/85 border-slate-800/75"
        }`}
      >
        <div className="max-w-[1440px] mx-auto h-full px-4 sm:px-6 flex items-center justify-between gap-3">
          <button
            onClick={() => {
              pauseAudio();
              setShowTitleCard(true);
              seekSec(0, false);
            }}
            className="flex items-center gap-2.5 text-left cursor-pointer group"
            title="Return to Title Card"
          >
            <span className="text-lg">♟️</span>
            <span className="font-mono-code font-bold text-sm text-[#FAF7F0] tracking-tight group-hover:text-teal-300 transition">
              CPNN
            </span>
            <span className="hidden sm:inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-mono-code font-bold bg-emerald-500/15 text-emerald-300 border border-emerald-500/35">
              <CheckCircle2 className="w-3 h-3" /> VERIFIED
            </span>
          </button>

          {!showTitleCard && (
            <>
              <div className="flex md:hidden items-center gap-1 min-w-0 px-2 py-0.5 rounded-full bg-slate-900/90 border border-slate-800 text-[11px] font-mono-code">
                <span className="text-teal-300 font-semibold shrink-0">
                  {currentScene + 1}/{chapters.length}
                </span>
                <span className="text-slate-600 shrink-0">·</span>
                <span className="text-slate-200 truncate">{activeChapter.shortTitle}</span>
              </div>
              <div className="hidden md:flex items-center gap-2 text-xs font-mono-code text-slate-400">
                <span className="text-teal-300 font-semibold">
                  Scene {currentScene + 1}/{chapters.length}
                </span>
                <span className="text-slate-600">·</span>
                <span className="text-slate-200">{activeChapter.fullTitle}</span>
              </div>
            </>
          )}

          <div className="flex items-center gap-2">
            <a
              href="https://arxiv.org/abs/2508.21380"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium bg-slate-900/90 hover:bg-slate-800 border border-slate-800 text-slate-300 hover:text-white transition"
              title="Read Original Paper (arXiv:2508.21380)"
            >
              <BookOpen className="w-3.5 h-3.5 text-teal-300" />
              <span className="hidden sm:inline">Read Paper</span>
              <span className="sm:hidden">Paper</span>
            </a>
            <a
              href={bundle.meta.github_url}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-medium bg-slate-900/90 hover:bg-slate-800 border border-slate-800 text-slate-300 transition"
              title="Open GitHub Repository (v1.0.0)"
            >
              <Github className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">{bundle.meta.release_tag}</span>
            </a>
          </div>
        </div>
      </header>

      {/* Main Full-Viewport Cinema Stage (natural vertical scroll on mobile; 100% locked theater on lg+) */}
      <main
        ref={mainRef}
        className="relative z-10 flex-1 min-h-0 overflow-y-auto overscroll-y-contain lg:overflow-hidden px-3.5 sm:px-6 py-3 flex flex-col"
      >
        <div
          className={
            showTitleCard
              ? "w-full max-w-[1400px] mx-auto flex-1 min-h-0 flex flex-col"
              : "w-full max-w-[1400px] mx-auto lg:flex-1 lg:min-h-0 flex flex-col"
          }
        >
          {showTitleCard && (
            <Scene1MeetLeela
              onStartMovie={handleStartMovie}
              onTryPuzzleFirst={handleJumpToPlayLab}
            />
          )}

          {!showTitleCard && currentScene === 0 && (
            <IntroPage1SearchTree cueProgress={cueProgress} isPlaying={isPlaying} />
          )}

          {!showTitleCard && currentScene === 1 && (
            <IntroPage2LeelaBrain cueProgress={cueProgress} isPlaying={isPlaying} />
          )}

          {!showTitleCard && currentScene === 2 && (
            <IntroPage3Paradox
              bundle={bundle}
              teaserPuzzle={featured3[0]}
              cueProgress={cueProgress}
              isPlaying={isPlaying}
            />
          )}

          {!showTitleCard && currentScene === 3 && (
            <Scene2ThreeMysteries
              examples={featured3}
              activeVisual={activeCue.visual}
              cueProgress={cueProgress}
              isPlaying={isPlaying}
              solvedPuzzleIds={solvedPuzzleIds}
              onPuzzleSolved={handlePuzzleSolved}
              onPauseMovie={pauseAudio}
              onSeekVisual={(v) => seekToVisual(v, isPlaying)}
              onNextScene={handleNextScene}
            />
          )}

          {!showTitleCard && currentScene === 4 && (
            <Scene3BrainScan
              bundle={bundle}
              examples={featured3}
              activeVisual={activeCue.visual}
              cueProgress={cueProgress}
              isPlaying={isPlaying}
              onPauseMovie={pauseAudio}
              onSeekVisual={(v) => seekToVisual(v, true)}
            />
          )}

          {!showTitleCard && currentScene === 5 && (
            <Scene3Culprit
              bundle={bundle}
              activeVisual={activeCue.visual}
              cueProgress={cueProgress}
              isPlaying={isPlaying}
            />
          )}

          {!showTitleCard && currentScene === 6 && (
            <Scene5PlayAndSteer
              puzzles={orderedPuzzles}
              alpha={alpha}
              strengths={bundle.meta.strengths_13}
              activeVisual={activeCue.visual}
              cueProgress={cueProgress}
              isPlaying={isPlaying}
              initialTab={labInitialTab}
              solvedPuzzleIds={solvedPuzzleIds}
              onPuzzleSolved={handlePuzzleSolved}
              onAlphaChange={setAlpha}
              onPauseMovie={pauseAudio}
            />
          )}

          {!showTitleCard && currentScene === 7 && (
            <Scene5RescueMosaic
              bundle={bundle}
              activeVisual={activeCue.visual}
              cueProgress={cueProgress}
              isPlaying={isPlaying}
              onPauseMovie={pauseAudio}
            />
          )}

          {!showTitleCard && currentScene === 8 && (
            <Scene6NotLuck
              bundle={bundle}
              activeVisual={activeCue.visual}
              cueProgress={cueProgress}
              isPlaying={isPlaying}
            />
          )}

          {!showTitleCard && currentScene === 9 && (
            <Scene7Finale
              bundle={bundle}
              solvedCount={solvedPuzzleIds.length}
              cueProgress={cueProgress}
              onReplay={handleReplay}
              onPlayMorePuzzles={handleJumpToPlayLab}
            />
          )}
        </div>
      </main>

      {/* Subtle browser audio gesture notice if autoplay ever gets throttled */}
      {audioNotice && !showTitleCard && (
        <div className="fixed top-16 left-1/2 -translate-x-1/2 z-50">
          <button
            onClick={() => playAudioWithVoice()}
            className="px-4 py-1.5 rounded-full bg-amber-500/20 hover:bg-amber-500/30 border border-amber-400/60 text-amber-200 text-xs font-mono-code shadow-xl backdrop-blur-md cursor-pointer"
          >
            🔊 {audioNotice}
          </button>
        </div>
      )}

      {/* In-Flow Bottom Collapsible Caption + Audio Scrubber + 10-Chapter Transport Bar */}
      {!showTitleCard && (
        <MovieTransportBar
          chapters={chapters}
          currentScene={currentScene}
          currentTimeSec={currentTimeSec}
          durationSec={FILM_DURATION_SEC}
          isPlaying={isPlaying}
          muted={muted}
          showCaptions={showCaptions}
          captionText={activeCue.text}
          onTogglePlay={handleTogglePlay}
          onPrev={handlePrevScene}
          onNext={handleNextScene}
          onSelectScene={handleSelectScene}
          onSeekSec={(s) => seekSec(s, false)}
          onToggleMute={() => setMuted((v) => !v)}
          onToggleCaptions={() => setShowCaptions((v) => !v)}
          onReplay={handleReplay}
        />
      )}
    </div>
  );
}
