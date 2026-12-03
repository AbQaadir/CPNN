#!/usr/bin/env python3
"""Stage, hygiene-audit, and optionally publish the CPNN Hugging Face Static Space.

Usage:
    # Stage dist_hf_space/ and run all security + artifact completeness checks (no upload)
    uv run python scripts/06_publish_hf_space.py --dry-run

    # Publish verified dist_hf_space/ to public HF Static Space Qaadir/CPNN
    uv run python scripts/06_publish_hf_space.py --publish --repo-id Qaadir/CPNN
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SPACE_DIST = REPO_ROOT / "space" / "dist"
STAGE_DIR = REPO_ROOT / "dist_hf_space"

SPACE_README_CONTENT = """---
title: CPNN — Leela Concept Steering Repro
emoji: ♟️
colorFrom: indigo
colorTo: green
sdk: static
app_file: app/index.html
pinned: false
license: mit
short_description: 10-scene narrated chess film & Leela steering reproduction
models:
  - Qaadir/CPNN-steering-vectors
datasets:
  - Qaadir/CPNN-repro-artifacts
---

# ♟️ CPNN — Interactive Reproduction of *"The Algorithm Is Not the Behavior"*

> **NeurIPS 2026 × ML Intern Repro Hackathon** · **Paper:** *The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network* (Sandmann, Lapuschkin, Samek — `arXiv:2508.21380v5`)  
> **Verdict:** **`VERIFIED`** — 100% Figure 6 steering, forgotten-puzzle transfer, and 50 matched random controls reproduced in Strict IEEE-754 FP32 (`allow_tf32=False`)

## Headline Reproduced Numbers (Zero-Shortcut Integrity)
- **Unsteered 10k General Baseline:** **`88.56%`** (`8,856 / 10,000`, `100.00%` CPU ↔ L40S exact match; paper: `88.6%`)
- **Layer 13 `Threats (opp.)` 200-Split MCCV:** **`92.38 ± 0.25%`** (`200/200` joint wins, modal strength `α = -0.5`; paper: `92.43 ± 0.25%`)
- **50 Matched Random Controls (All 16 Layers):** Layer 13 = **`88.96%`** (`95% CI [88.79%, 89.13%]`, gap **`+3.42 pp`**, `z = 5.84`, rank `1/51`, `p = 0.0196`)
- **8,595 Clean Forgotten Transfer Recovery (`α = -0.5`):** **`71.39%`** (`n=100` CCRL norm) / **`71.69%`** (`n=10,000` CCRL norm; paper: `71.7%`)
- **Modal Cloud Compute (8 × NVIDIA L40S, 35 shards):** `15.771` GPU-hr · **`$35.77` metered / `$0.00` billed**

## Submission Checklist (Hackathon Requirements)

| Requirement | Where it is |
| :--- | :--- |
| **Code — one script start-to-finish** | [`reproduce.sh`](./reproduce.sh): `--smoke`, `--local-core`, `--full`, `--modal-full` |
| **Environment** | [`pyproject.toml`](./pyproject.toml), [`uv.lock`](./uv.lock), [`.python-version`](./.python-version) |
| **Results — paper vs reproduced** | Headline table above and [`VERDICT.md`](./VERDICT.md) |
| **Logs — full output of every run** | [`logs/raw/`](./logs/raw/) (`MANIFEST.md`, `FAILURES.md`, per-step logs) |
| **Verdict** | `VERIFIED` — [`VERDICT.md`](./VERDICT.md) |
| **Agent trace** | [`trace/agent_workflow_trace.md`](./trace/agent_workflow_trace.md) and [`trace/README.md`](./trace/README.md); mirrored in the artifacts dataset |

## Included Submission Artifacts in This Space
- **10-Scene Narrated Interactive Film & Playable 2D Chess Lab:** `app/index.html` (`app/data/repro_bundle.json` + synchronized `0.88×` Kokoro-82M voice-over `app/film/narration.m4a` with collapsible `CC` captions, 3D Black & White falling-chess landing studio, 3 move-by-move sacrifice mysteries, 15-floor 3D residual brain scan, 8 playable forgotten puzzles, Layer 13 steering dial, 8,595-puzzle rescue mosaic, and 50-control proof chart)
- **Explicit Verdict & Verification Matrix:** [`VERDICT.md`](./VERDICT.md)
- **Full Source Code & Cloud Orchestrator:** [`src/cpnn/`](./src/cpnn/), [`scripts/`](./scripts/), [`modal_app.py`](./modal_app.py), [`reproduce.sh`](./reproduce.sh), [`tests/`](./tests/)
- **Pinned Environment:** [`pyproject.toml`](./pyproject.toml), [`uv.lock`](./uv.lock), [`.python-version`](./.python-version)
- **Figures, Metrics & Full Logs:** [`outputs/`](./outputs/), [`logs/raw/`](./logs/raw/)
- **Steering Vectors Model Repo (Zero-Pickle Safetensors — `64` FP32 safety vectors, `50` random controls, norms & `steering_config.json`):** https://huggingface.co/Qaadir/CPNN-steering-vectors
- **Raw Strict-FP32 Modal Artifacts Dataset (Zero-Pickle Parquet & Safetensors — `103.69M` evals + `10k` SF8 deltas):** https://huggingface.co/datasets/Qaadir/CPNN-repro-artifacts
- **Public Agent Workflow Trace:** [`trace/agent_workflow_trace.md`](./trace/agent_workflow_trace.md) · [`trace/README.md`](./trace/README.md)
- **GitHub Repository (`v1.1.0`):** https://github.com/AbQaadir/CPNN
"""

FORBIDDEN_EXTS = {".pkl", ".gz", ".onnx", ".pgn", ".zst", ".tar", ".env", ".pt", ".pth", ".bin"}
FORBIDDEN_PATTERNS = [
    ("personal macOS home path", re.compile(r"/Users/[A-Za-z0-9._-]+")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("GitHub classic token", re.compile(r"\bghp_[A-Za-z0-9]{20,}")),
    ("GitHub fine-grained token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}")),
    ("Modal token ID", re.compile(r"\bak-[A-Za-z0-9]{18,}")),
    ("Modal token secret", re.compile(r"\bas-[A-Za-z0-9]{18,}")),
    ("OpenAI-style secret key", re.compile(r"\bsk-[A-Za-z0-9]{20,}")),
]

TEXT_EXTS = {
    ".md", ".txt", ".json", ".csv", ".py", ".sh", ".toml", ".lock",
    ".html", ".css", ".js", ".ts", ".tsx", ".svg", ".yml", ".yaml",
}

REQUIRED_STAGED_FILES = [
    "README.md",
    "app/index.html",
    "app/data/repro_bundle.json",
    "app/film/narration.m4a",
    "VERDICT.md",
    "LICENSE",
    "pyproject.toml",
    "uv.lock",
    "reproduce.sh",
    "modal_app.py",
    "logs/modal_billing_summary.json",
    "logs/raw/README.md",
    "outputs/full_repro_metrics.json",
    "outputs/figure6_full_reproduced.png",
    "trace/agent_workflow_trace.md",
    "trace/README.md",
]


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def stage_space_bundle() -> Path:
    if not (SPACE_DIST / "index.html").exists():
        raise FileNotFoundError(
            f"Built static app not found at {SPACE_DIST / 'index.html'}. "
            "Run `cd space && npm run build` first."
        )

    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Hugging Face Static Space README with YAML frontmatter
    (STAGE_DIR / "README.md").write_text(SPACE_README_CONTENT, encoding="utf-8")

    # 2. Prebuilt Vite static bundle -> app/
    shutil.copytree(SPACE_DIST, STAGE_DIR / "app")

    # 3. Root reproducibility & governance files
    for rel in [
        "VERDICT.md",
        "LICENSE",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        "reproduce.sh",
        "modal_app.py",
    ]:
        src = REPO_ROOT / rel
        if src.exists():
            copy_file(src, STAGE_DIR / rel)

    # 4. Source code, CLI scripts & tests
    for folder in ["src/cpnn", "scripts", "tests"]:
        for py_file in sorted((REPO_ROOT / folder).glob("*.py")):
            copy_file(py_file, STAGE_DIR / folder / py_file.name)

    # 5. Full logs/ tree (top-level audits, smoke, raw per-step logs, sanitized web logs)
    for log_file in sorted((REPO_ROOT / "logs").rglob("*")):
        if log_file.is_file() and log_file.suffix.lower() not in FORBIDDEN_EXTS:
            copy_file(log_file, STAGE_DIR / "logs" / log_file.relative_to(REPO_ROOT / "logs"))

    # 6. Results & publication plots under outputs/ (top-level only — excludes steering/*.pkl*)
    for out_file in sorted((REPO_ROOT / "outputs").glob("*")):
        if out_file.is_file() and out_file.suffix.lower() not in FORBIDDEN_EXTS:
            copy_file(out_file, STAGE_DIR / "outputs" / out_file.name)

    # 7. Public agent trace (narrative + publishing instructions)
    for trace_file in sorted((REPO_ROOT / "trace").glob("*.md")):
        copy_file(trace_file, STAGE_DIR / "trace" / trace_file.name)

    return STAGE_DIR


def run_hygiene_audit(stage_dir: Path) -> None:
    print(f"=== Running Hygiene & Security Audit on {stage_dir.relative_to(REPO_ROOT)} ===")
    errors: list[str] = []

    # 1. Required files check
    for rel in REQUIRED_STAGED_FILES:
        p = stage_dir / rel
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"MISSING OR EMPTY REQUIRED FILE: {rel}")

    # 2. Walk every staged file for forbidden extensions, size, and sensitive patterns
    total_bytes = 0
    file_count = 0
    for p in sorted(stage_dir.rglob("*")):
        if not p.is_file():
            continue
        file_count += 1
        rel = p.relative_to(stage_dir)
        size = p.stat().st_size
        total_bytes += size

        if p.suffix.lower() in FORBIDDEN_EXTS or p.name.endswith(".pkl.gz") or p.name.endswith(".tar.gz"):
            errors.append(f"FORBIDDEN BINARY/ARCHIVE: {rel}")

        if p.suffix.lower() in TEXT_EXTS or p.name in {"LICENSE", ".python-version"}:
            try:
                content = p.read_text(encoding="utf-8", errors="ignore")
            except Exception as exc:
                errors.append(f"UNREADABLE TEXT FILE {rel}: {exc}")
                continue
            for label, pat in FORBIDDEN_PATTERNS:
                match = pat.search(content)
                if match:
                    errors.append(f"SECURITY VIOLATION ({label}) in {rel}: {match.group(0)!r}")

    total_mb = total_bytes / (1024 * 1024)
    if total_mb > 25.0:
        errors.append(f"STAGED BUNDLE TOO LARGE: {total_mb:.2f} MB > 25.0 MB limit")

    print(f"Staged files: {file_count} · Total size: {total_mb:.2f} MB")
    if errors:
        print("HYGIENE AUDIT FAILED:")
        for err in errors:
            print(f"  [FAIL] {err}")
        sys.exit(1)

    print("[PASS] 0 missing files, 0 forbidden binaries, 0 personal paths, 0 secret tokens!")


def publish_to_hf(stage_dir: Path, repo_id: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    whoami = api.whoami()
    print(f"Authenticated on Hugging Face as: {whoami.get('name')}")
    print(f"Creating/verifying public static Space: https://huggingface.co/spaces/{repo_id}")
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="static",
        private=False,
        exist_ok=True,
    )
    print(f"Uploading {stage_dir.name}/ -> hf://spaces/{repo_id} ...")
    commit_info = api.upload_folder(
        folder_path=str(stage_dir),
        repo_id=repo_id,
        repo_type="space",
        commit_message="Publish CPNN NeurIPS 2026 Replication and Interactive Explainer",
        delete_patterns=["**"],
    )
    print(f"Published successfully! Commit: {commit_info.commit_url}")
    print(f"Live Space URL: https://huggingface.co/spaces/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage, audit, and publish CPNN Hugging Face Static Space.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Stage dist_hf_space/ and run hygiene checks only.")
    mode.add_argument("--publish", action="store_true", help="Stage, audit, and upload to Hugging Face Spaces.")
    parser.add_argument("--repo-id", default="Qaadir/CPNN", help="Target HF Space repo id (default: Qaadir/CPNN).")
    args = parser.parse_args()

    stage_dir = stage_space_bundle()
    run_hygiene_audit(stage_dir)

    if args.dry_run:
        print(f"Dry-run complete! Staged static Space ready at: {stage_dir.relative_to(REPO_ROOT)}")
        return

    publish_to_hf(stage_dir, args.repo_id)


if __name__ == "__main__":
    main()
