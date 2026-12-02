import React from "react";
import {
  ChevronLeft,
  ChevronRight,
  Play,
  Pause,
  Volume2,
  VolumeX,
  RotateCcw,
  Captions,
  CaptionsOff,
} from "lucide-react";

export interface SceneChapter {
  id: number;
  shortTitle: string;
  fullTitle: string;
  startSec: number;
  endSec: number;
}

interface Props {
  chapters: SceneChapter[];
  currentScene: number;
  currentTimeSec: number;
  durationSec: number;
  isPlaying: boolean;
  muted: boolean;
  showCaptions: boolean;
  captionText: string;
  onTogglePlay: () => void;
  onPrev: () => void;
  onNext: () => void;
  onSelectScene: (idx: number) => void;
  onSeekSec: (sec: number) => void;
  onToggleMute: () => void;
  onToggleCaptions: () => void;
  onReplay: () => void;
}

function fmtTime(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${r < 10 ? "0" : ""}${r}`;
}

export const MovieTransportBar: React.FC<Props> = ({
  chapters,
  currentScene,
  currentTimeSec,
  durationSec,
  isPlaying,
  muted,
  showCaptions,
  captionText,
  onTogglePlay,
  onPrev,
  onNext,
  onSelectScene,
  onSeekSec,
  onToggleMute,
  onToggleCaptions,
  onReplay,
}) => {
  const isFinished = durationSec > 0 && currentTimeSec >= durationSec - 0.15 && !isPlaying;

  return (
    <div className="shrink-0 z-40 w-full pb-[env(safe-area-inset-bottom)] backdrop-blur-xl bg-[#070B12]/96 border-t border-slate-800/90 shadow-[0_-12px_40px_rgba(0,0,0,0.65)]">
      {/* Optional Synchronized Cinema Caption Strip (OFF by default — toggle via CC button!) */}
      {showCaptions && captionText && (
        <div
          data-testid="caption-strip"
          className="border-b border-slate-800/60 bg-[#05080F]/90 px-4 py-2"
        >
          <p className="max-w-5xl mx-auto text-center text-xs sm:text-sm text-[#FAF7F0] leading-snug font-normal">
            {captionText}
          </p>
        </div>
      )}

      {/* Docked Transport & Scrubber Controls */}
      <div>
        {/* Full-Width Interactive Audio Scrubber Track */}
        <div className="max-w-[1440px] mx-auto px-3 sm:px-6 pt-2">
          <input
            type="range"
            min={0}
            max={Math.max(1, durationSec)}
            step={0.05}
            value={Math.min(durationSec || 1, currentTimeSec)}
            onChange={(e) => onSeekSec(Number(e.target.value))}
            aria-label="Scrub movie narration timeline"
            className="cinema-scrubber w-full cursor-pointer"
            style={{
              background: `linear-gradient(to right, #2dd4bf 0%, #2dd4bf ${
                durationSec > 0 ? Math.min(100, (currentTimeSec / durationSec) * 100) : 0
              }%, #1e293b ${
                durationSec > 0 ? Math.min(100, (currentTimeSec / durationSec) * 100) : 0
              }%, #1e293b 100%)`,
            }}
          />
        </div>

        <div className="max-w-[1440px] mx-auto px-3 sm:px-6 py-2 flex items-center justify-between gap-2 sm:gap-3">
          {/* Left: Playback Controls + Timecode */}
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              onClick={onPrev}
              disabled={currentScene === 0}
              className="inline-flex items-center justify-center min-h-[36px] min-w-[36px] sm:min-h-0 sm:min-w-0 p-2 sm:p-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 disabled:opacity-30 transition cursor-pointer"
              title="Previous scene (←)"
            >
              <ChevronLeft className="w-4 h-4" />
            </button>

            {isFinished ? (
              <button
                onClick={onReplay}
                className="inline-flex items-center justify-center gap-1.5 min-h-[36px] sm:min-h-0 px-3 sm:px-3.5 py-1.5 rounded-xl bg-teal-500 hover:bg-teal-400 text-slate-950 font-semibold text-xs shadow-lg shadow-teal-500/25 transition cursor-pointer"
                title="Replay narrated movie from Scene 1"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Replay</span>
              </button>
            ) : (
              <button
                onClick={onTogglePlay}
                className={`inline-flex items-center justify-center gap-1.5 min-h-[36px] min-w-[40px] sm:min-h-0 sm:min-w-0 px-3 sm:px-3.5 py-1.5 rounded-xl font-semibold text-xs transition cursor-pointer ${
                  isPlaying
                    ? "bg-amber-400/20 hover:bg-amber-400/30 text-amber-200 border border-amber-400/40"
                    : "bg-teal-500 hover:bg-teal-400 text-slate-950 shadow-lg shadow-teal-500/25"
                }`}
                title="Play / Pause movie (Space)"
              >
                {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 fill-current" />}
                <span className="hidden sm:inline">{isPlaying ? "Pause" : "Play"}</span>
              </button>
            )}

            <button
              onClick={onNext}
              disabled={currentScene >= chapters.length - 1}
              className="inline-flex items-center justify-center min-h-[36px] min-w-[36px] sm:min-h-0 sm:min-w-0 p-2 sm:p-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 disabled:opacity-30 transition cursor-pointer"
              title="Next scene (→)"
            >
              <ChevronRight className="w-4 h-4" />
            </button>

            <span className="hidden sm:inline-block ml-1.5 text-[11px] font-mono-code text-slate-400 tabular-nums">
              {fmtTime(currentTimeSec)} / {fmtTime(durationSec)}
            </span>
          </div>

          {/* Center: 10 Flat Clickable Main Scene Chapters with Exact Audio Progress */}
          <div className="flex-1 min-w-0 flex items-center gap-1 sm:gap-1.5 overflow-hidden">
            {chapters.map((ch, idx) => {
              const span = Math.max(0.1, ch.endSec - ch.startSec);
              const pct =
                currentTimeSec >= ch.endSec
                  ? 100
                  : currentTimeSec <= ch.startSec
                    ? 0
                    : ((currentTimeSec - ch.startSec) / span) * 100;
              const isActive = idx === currentScene;
              return (
                <button
                  key={ch.id}
                  onClick={() => onSelectScene(idx)}
                  className="flex-1 group flex flex-col gap-1 py-2.5 md:py-0.5 text-left cursor-pointer min-w-0"
                  title={`Jump to Scene ${idx + 1}: ${ch.fullTitle} (${fmtTime(ch.startSec)})`}
                >
                  <div className="w-full h-1.5 rounded-full bg-slate-800 overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all duration-150 ${
                        isActive
                          ? "bg-gradient-to-r from-teal-400 to-emerald-300"
                          : pct >= 99
                            ? "bg-teal-500/70"
                            : "bg-transparent group-hover:bg-slate-700"
                      }`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  <span
                    className={`hidden md:block text-[10px] font-mono-code truncate transition ${
                      isActive
                        ? "text-teal-300 font-semibold"
                        : pct >= 99
                          ? "text-slate-400 group-hover:text-slate-200"
                          : "text-slate-600 group-hover:text-slate-400"
                    }`}
                  >
                    {idx + 1}. {ch.shortTitle}
                  </span>
                </button>
              );
            })}
          </div>

          {/* Right: Compact Caption On/Off (CC) + Kokoro Voice Audio Equalizer Toggle */}
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              onClick={onToggleCaptions}
              aria-pressed={showCaptions}
              aria-label={showCaptions ? "Turn captions off" : "Turn captions on"}
              className={`inline-flex items-center justify-center gap-1.5 min-h-[36px] min-w-[36px] sm:min-h-0 sm:min-w-0 px-2.5 py-1.5 rounded-xl text-xs border transition cursor-pointer ${
                showCaptions
                  ? "bg-teal-500/15 border-teal-400/50 text-teal-200"
                  : "bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200"
              }`}
              title={showCaptions ? "Hide Captions (C)" : "Show Captions (C)"}
            >
              {showCaptions ? <Captions className="w-3.5 h-3.5" /> : <CaptionsOff className="w-3.5 h-3.5" />}
              <span className="hidden lg:inline">CC</span>
            </button>

            <button
              onClick={onToggleMute}
              className={`inline-flex items-center justify-center gap-2 min-h-[36px] min-w-[36px] sm:min-h-0 sm:min-w-0 px-2.5 py-1.5 rounded-xl text-xs border transition cursor-pointer ${
                !muted
                  ? "bg-teal-500/15 border-teal-400/50 text-teal-200"
                  : "bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200"
              }`}
              title="Mute / Unmute Kokoro-82M af_heart narration (M)"
            >
              {!muted ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
              {isPlaying && !muted && (
                <span className="inline-flex items-end gap-[2px] h-3" aria-hidden="true">
                  <span className="w-[2px] bg-teal-300 rounded-full eq-bar-1" />
                  <span className="w-[2px] bg-teal-300 rounded-full eq-bar-2" />
                  <span className="w-[2px] bg-teal-300 rounded-full eq-bar-3" />
                </span>
              )}
              <span className="hidden lg:inline">{!muted ? "Voice On" : "Muted"}</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
