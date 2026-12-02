#!/usr/bin/env python3
"""Render the English 8-scene interactive film narration & exact cue timings with Kokoro 0.9.4.

Uses Kokoro-82M (`af_heart` voice at calm 0.88x documentary speed, 24 kHz) with generous
per-cue breathing pauses (1.20s–1.45s right after chess moves so viewers can follow every
piece smoothly) and 1.40s chapter transitions, then encodes to 64 kbps AAC (.m4a).

Usage:
    uv run --with kokoro==0.9.4 --with soundfile --with pip python scripts/07_render_film_audio.py
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from kokoro import KModel, KPipeline

ROOT = Path(__file__).resolve().parents[1]
FILM = ROOT / "space" / "src" / "film"
PUBLIC = ROOT / "space" / "public" / "film"
SAMPLE_RATE = 24_000
VOICE = "af_heart"
SPEED = 0.88
CUE_PAUSE_SEC = 0.65
CHAPTER_PAUSE_SEC = 1.40


def main() -> None:
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    checkpoint = os.environ.get("CPNN_KOKORO_CHECKPOINT")
    voice = os.environ.get("CPNN_KOKORO_VOICE", VOICE)
    config = os.environ.get("CPNN_KOKORO_CONFIG")

    model = KModel(model=checkpoint, config=config)
    pipeline = KPipeline(lang_code="a", model=model, device="cpu")

    chapters = json.loads((FILM / "story.json").read_text(encoding="utf-8"))
    samples: list[np.ndarray] = []
    timeline: list[dict] = []
    cursor = 0

    for scene_idx, chapter in enumerate(chapters):
        cues = chapter["cues"]
        for cue_idx, cue in enumerate(cues):
            speech = [result.audio.numpy() for result in pipeline(cue["text"], voice=voice, speed=SPEED)]
            if not speech:
                raise ValueError(f"No narration generated for cue {cue['visual']!r}")
            default_pause = CHAPTER_PAUSE_SEC if cue_idx + 1 == len(cues) else CUE_PAUSE_SEC
            pause = float(cue.get("pause", default_pause))
            clip = np.concatenate([*speech, np.zeros(round(pause * SAMPLE_RATE), dtype=np.float32)])
            start = cursor / SAMPLE_RATE
            cursor += len(clip)
            end = cursor / SAMPLE_RATE
            timeline.append(
                {
                    "scene": scene_idx,
                    "chapter_id": chapter["id"],
                    "visual": cue["visual"],
                    "text": cue["text"],
                    "start": round(start, 4),
                    "end": round(end, 4),
                }
            )
            samples.append(clip)
        print(f"Rendered Scene {scene_idx + 1}: {chapter['title']} ({cursor / SAMPLE_RATE:.1f}s)", flush=True)

    PUBLIC.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        wave = Path(tmp) / "narration.wav"
        encoded = Path(tmp) / "narration.m4a"
        sf.write(wave, np.concatenate(samples), SAMPLE_RATE, subtype="PCM_16")
        subprocess.run(
            ["afconvert", "-f", "m4af", "-d", "aac", "-b", "64000", str(wave), str(encoded)],
            check=True,
        )
        out_m4a = PUBLIC / "narration.m4a"
        out_m4a.write_bytes(encoded.read_bytes())

    out_timings = FILM / "timings.json"
    out_timings.write_text(json.dumps(timeline, indent=2) + "\n", encoding="utf-8")
    total_sec = cursor / SAMPLE_RATE
    print(
        f"Done! Wrote {out_m4a.relative_to(ROOT)} ({out_m4a.stat().st_size / 1e6:.2f} MB, {total_sec:.1f}s) "
        f"and {out_timings.relative_to(ROOT)} ({len(timeline)} cues)."
    )


if __name__ == "__main__":
    main()
