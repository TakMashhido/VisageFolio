"""Paths and tunables. Everything lives in one data directory so the app is easy to move or wipe."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

APP_NAME = "VisageFolio"
VERSION = "1.8.0"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".avif", ".bmp", ".tif", ".tiff"}
TINY = 64                        # pixels; icons and fragments up to this size are kept out of the library
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi", ".3gp"}
# Files that share a photo's stem and must travel with it (RAW twin, edits, Live Photo clip, metadata).
COMPANION_EXTS = {
    ".xmp", ".aae", ".mov", ".json",
    ".cr2", ".cr3", ".nef", ".arw", ".dng", ".raf", ".orf", ".rw2",
}


def _default_home() -> Path:
    env = os.environ.get("VISAGEFOLIO_HOME")
    if env:
        return Path(env).expanduser()
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / "pyproject.toml").exists():
        return checkout / "data"
    return Path.home() / ".local" / "share" / "visagefolio"


@dataclass
class Paths:
    home: Path = field(default_factory=_default_home)

    @property
    def db(self) -> Path:
        return self.home / "visagefolio.db"

    @property
    def models(self) -> Path:
        return self.home / "models"

    @property
    def cohort(self) -> Path:
        return self.home / "cohort"

    @property
    def people(self) -> Path:
        """Drop folder: People/<Name>/*.jpg are that person's reference photos."""
        return self.home / "People"

    @property
    def heads(self) -> Path:
        return self.home / "heads"

    @property
    def cache(self) -> Path:
        return self.home / "cache"

    def ensure(self) -> Paths:
        for p in (self.home, self.models, self.cohort, self.people, self.heads, self.cache):
            p.mkdir(parents=True, exist_ok=True)
        return self


# Detection
DET_SIZES = (640, 1280)          # the second pass finds small faces in group shots
DET_THRESHOLD = 0.5
MIN_FACE_PX = 24                 # shorter side; smaller faces carry no usable identity
# Embedding
EMB_DIM = 1024                   # 512 (AdaFace IR-101) + 512 (LVFace ViT-B)
FACE_MODEL = "adaface+lvface"    # descriptions made by anything else are renewed before they are used
EMBED_BATCH = 32
