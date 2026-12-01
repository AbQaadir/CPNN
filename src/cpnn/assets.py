"""Deterministic asset downloader with SHA-256 checksum provenance logging.

Fetches ONLY the minimal required files from:
  - Figshare deposit doi:10.6084/m9.figshare.29959928
  - Lc0 CCRL PGN archive (https://storage.lczero.org/files/ccrl-pgn.tar.bz2)

Author reference artifacts (`steering.tar.gz`) are strictly isolated under
`data/author_ref/` and NEVER used as inputs to reproduced metrics; they exist
solely for post-hoc cosine-similarity and element-wise parity audits.
"""

from __future__ import annotations

import hashlib
import json
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import requests
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "data"
LOGS_DIR = REPO_ROOT / "logs"


@dataclass(frozen=True)
class AssetSpec:
    name: str
    url: str
    rel_dest: str
    approx_mb: float
    role: str  # "model" | "dataset" | "concept_deltas" | "ccrl" | "author_ref_audit_only"


REQUIRED_ASSETS: list[AssetSpec] = [
    AssetSpec(
        name="lc0-original.onnx",
        url="https://ndownloader.figshare.com/files/71086722",
        rel_dest="data/lc0-original.onnx",
        approx_mb=378.7,
        role="model",
    ),
    AssetSpec(
        name="puzzles.csv",
        url="https://ndownloader.figshare.com/files/71086671",
        rel_dest="data/puzzles.csv",
        approx_mb=4.7,
        role="dataset",
    ),
    AssetSpec(
        name="forgotten_puzzles_without_corruptions.pkl",
        url="https://ndownloader.figshare.com/files/71086668",
        rel_dest="data/forgotten_puzzles_without_corruptions.pkl",
        approx_mb=5.4,
        role="dataset",
    ),
    AssetSpec(
        name="puzzle_histories.csv",
        url="https://ndownloader.figshare.com/files/71086686",
        rel_dest="data/puzzle_histories.csv",
        approx_mb=15.6,
        role="dataset",
    ),
    AssetSpec(
        name="puzzle_results.csv",
        url="https://ndownloader.figshare.com/files/71086674",
        rel_dest="data/puzzle_results.csv",
        approx_mb=6.7,
        role="dataset",
    ),
    AssetSpec(
        name="concept_deltas.pkl",
        url="https://ndownloader.figshare.com/files/71086710",
        rel_dest="data/concept_deltas.pkl",
        approx_mb=167.1,
        role="concept_deltas",
    ),
    AssetSpec(
        name="concept_deltas_raw.pkl",
        url="https://ndownloader.figshare.com/files/71086719",
        rel_dest="data/concept_deltas_raw.pkl",
        approx_mb=296.6,
        role="concept_deltas",
    ),
    AssetSpec(
        name="ccrl-pgn.tar.bz2",
        url="https://storage.lczero.org/files/ccrl-pgn.tar.bz2",
        rel_dest="data/ccrl-pgn.tar.bz2",
        approx_mb=564.9,
        role="ccrl",
    ),
    AssetSpec(
        name="steering.tar.gz",
        url="https://ndownloader.figshare.com/files/71086692",
        rel_dest="data/author_ref/steering.tar.gz",
        approx_mb=49.6,
        role="author_ref_audit_only",
    ),
]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _display_path(path: Path, base_dir: Path) -> str:
    try:
        return str(path.resolve().relative_to(base_dir.resolve()))
    except ValueError:
        return str(path)


def download_file(url: str, dest: Path, desc: str, base_dir: Path = REPO_ROOT) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cached] {_display_path(dest, base_dir)} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    headers = {"User-Agent": "cpnn-repro-hackathon/0.2"}
    with requests.get(url, stream=True, headers=headers, timeout=120) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with tmp.open("wb") as f, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=desc,
            mininterval=1.0,
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    tmp.replace(dest)
    return dest


def extract_ccrl_archive(archive_path: Path, dest_dir: Path, base_dir: Path = REPO_ROOT) -> Path:
    """Extract ccrl-pgn.tar.bz2 into data/ (creating data/cclr/train/...)."""
    cclr_train = dest_dir / "cclr" / "train"
    if cclr_train.is_dir() and any(cclr_train.rglob("*.pgn")):
        n_pgns = sum(1 for _ in cclr_train.rglob("*.pgn"))
        print(f"  [cached] {_display_path(cclr_train, base_dir)} ({n_pgns} PGN files)")
        return cclr_train

    print(f"  [extract] {_display_path(archive_path, base_dir)} -> {_display_path(dest_dir, base_dir)}/ ...")
    t0 = time.time()
    with tarfile.open(archive_path, "r:bz2") as tf:
        tf.extractall(path=dest_dir, filter="data")
    n_pgns = sum(1 for _ in cclr_train.rglob("*.pgn"))
    print(f"  [extracted] {n_pgns} PGN files in {time.time() - t0:.1f}s")
    return cclr_train


def extract_author_ref_steering(archive_path: Path, ref_dir: Path, base_dir: Path = REPO_ROOT) -> Path:
    """Extract Figshare steering.tar.gz strictly into data/author_ref/ for audit diffs."""
    steering_dir = ref_dir / "steering"
    if (steering_dir / "gradient_vectors.pkl").exists() and (steering_dir / "layer_mean_norms.pkl").exists():
        print(f"  [cached] {_display_path(steering_dir, base_dir)} (author audit reference)")
        return steering_dir

    print(f"  [extract] {_display_path(archive_path, base_dir)} -> {_display_path(ref_dir, base_dir)}/ ...")
    with tarfile.open(archive_path, "r:gz") as tf:
        tf.extractall(path=ref_dir, filter="data")
    return steering_dir


def ensure_all_assets(
    roles: Iterable[str] | None = None,
    extract_archives: bool = True,
    base_dir: Path = REPO_ROOT,
) -> dict[str, dict]:
    """Download required assets, extract archives, and write logs/asset_checksums.json."""
    base_dir = Path(base_dir).resolve()
    data_dir = base_dir / "data"
    logs_dir = base_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    selected = [a for a in REQUIRED_ASSETS if roles is None or a.role in roles]

    manifest: dict[str, dict] = {}
    checksum_path = logs_dir / "asset_checksums.json"
    if checksum_path.exists():
        manifest = json.loads(checksum_path.read_text(encoding="utf-8"))

    for spec in selected:
        dest = base_dir / spec.rel_dest
        download_file(spec.url, dest, desc=spec.name, base_dir=base_dir)
        size_bytes = dest.stat().st_size
        existing = manifest.get(spec.name)
        if existing and existing.get("size_bytes") == size_bytes and existing.get("sha256"):
            digest = existing["sha256"]
        else:
            digest = sha256_file(dest)
        manifest[spec.name] = {
            "rel_path": spec.rel_dest,
            "url": spec.url,
            "role": spec.role,
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / 1e6, 2),
            "sha256": digest,
        }
        checksum_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if extract_archives:
        ccrl_tar = data_dir / "ccrl-pgn.tar.bz2"
        if ccrl_tar.exists():
            extract_ccrl_archive(ccrl_tar, data_dir, base_dir=base_dir)
        ref_tar = data_dir / "author_ref" / "steering.tar.gz"
        if ref_tar.exists():
            extract_author_ref_steering(ref_tar, data_dir / "author_ref", base_dir=base_dir)

    return manifest


if __name__ == "__main__":
    ensure_all_assets()
    print("All assets ready and logged to logs/asset_checksums.json")
