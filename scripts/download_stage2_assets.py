#!/usr/bin/env python
"""
Utility script for Stage 2 setup: downloads the required checkpoints for
Grounding DINO and SAM 2, creating the expected directory structure if needed.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional
from urllib.request import Request, urlopen
import os


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Artifact:
    name: str
    url: str
    destination: Path
    sha256: Optional[str] = None


ARTIFACTS: tuple[Artifact, ...] = (
    Artifact(
        name="Grounding DINO SwinT weights",
        url=(
            "https://github.com/IDEA-Research/GroundingDINO/releases/download/"
            "v0.1.0-alpha/groundingdino_swint_ogc.pth"
        ),
        destination=ROOT / "GroundingDINO" / "weights" / "groundingdino_swint_ogc.pth",
        sha256=None,  # fill in manually if you want integrity enforcement
    ),
    Artifact(
        name="SAM 2 Hiera-L checkpoint",
        url="https://dl.fbaipublicfiles.com/sam2/checkpoints/sam2_hiera_large.pt",
        destination=ROOT / "sam2" / "checkpoints" / "sam2_hiera_large.pt",
        sha256=None,
    ),
)


def chunked(reader, size: int = 1 << 20):
    while True:
        buf = reader(size)
        if not buf:
            return
        yield buf


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for part in iter(lambda: fh.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def build_request(url: str) -> Request:
    headers = {"User-Agent": "stage2-downloader/1.0"}
    token = os.environ.get("HF_TOKEN")
    if "huggingface.co" in url and token:
        headers["Authorization"] = f"Bearer {token}"
    return Request(url, headers=headers)


def download(artifact: Artifact, overwrite: bool = False) -> None:
    artifact.destination.parent.mkdir(parents=True, exist_ok=True)
    if artifact.destination.exists() and not overwrite:
        print(f"[skip] {artifact.destination} already exists")
        return

    print(f"[download] {artifact.name}")
    try:
        request = build_request(artifact.url)
        with urlopen(request) as response, artifact.destination.open("wb") as out_file:
            total = 0
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out_file.write(chunk)
                total += len(chunk)
                print(f"  wrote {total / (1024 ** 2):.1f} MB", end="\r", flush=True)
    finally:
        print()

    if artifact.sha256:
        digest = compute_sha256(artifact.destination)
        if digest != artifact.sha256:
            artifact.destination.unlink(missing_ok=True)
            raise RuntimeError(
                f"Checksum mismatch for {artifact.destination}: {digest} != {artifact.sha256}"
            )
        print(f"  checksum OK ({digest})")


def verify(artifact: Artifact) -> None:
    if not artifact.destination.exists():
        raise FileNotFoundError(f"{artifact.destination} has not been downloaded yet")
    if artifact.sha256:
        digest = compute_sha256(artifact.destination)
        if digest != artifact.sha256:
            raise RuntimeError(
                f"Checksum mismatch for {artifact.destination}: {digest} != {artifact.sha256}"
            )
    print(f"[verify] {artifact.destination} exists ({artifact.destination.stat().st_size / (1024 ** 2):.1f} MB)")


def select_artifacts(names: Iterable[str]) -> list[Artifact]:
    if not names:
        return list(ARTIFACTS)
    mapping = {artifact.destination.name: artifact for artifact in ARTIFACTS}
    selected = []
    for name in names:
        if name not in mapping:
            raise SystemExit(
                f"Unknown artifact '{name}'. Available: {', '.join(mapping.keys())}"
            )
        selected.append(mapping[name])
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the checkpoints required for Stage 2."
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=(),
        help="Optional subset of artifact filenames to download "
        "(e.g. --only groundingdino_swint_ogc.pth)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download files even if they already exist.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip downloading and only verify that files exist (and checksums if provided).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        artifacts = select_artifacts(args.only)
        if args.verify_only:
            for artifact in artifacts:
                verify(artifact)
            return 0
        for artifact in artifacts:
            download(artifact, overwrite=args.overwrite)
            verify(artifact)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

