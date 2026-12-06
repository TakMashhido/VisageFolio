"""Reading videos: still frames spread over the clip, and who appears in them."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Self

import av
import numpy as np

from .stamps import spot
from .vision import Decoded, Face, VisionEngine

log = logging.getLogger("visagefolio.video")
MOST_FRAMES = 40
FRAME_SIDE = 1280
LOOK_AT = (960,)                 # one detection pass per frame; a person is seen in many frames anyway
SAME_PERSON = 0.41


def _position(meta: dict) -> tuple[float, float] | None:
    """Phones write it as +27.1751+078.0421/."""
    raw = meta.get("com.apple.quicktime.location.ISO6709") or meta.get("location") or meta.get("location-eng") or ""
    m = re.match(r"([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)", raw)
    return spot(m[1], m[2]) if m else None


def _taken(meta: dict[str, str]) -> float | None:
    raw = meta.get("com.apple.quicktime.creationdate") or meta.get("creation_time")
    try:
        t = datetime.fromisoformat(raw).timestamp() if raw else None
    except ValueError:
        return None
    return t if t and t > 631152000 else None        # cameras with no clock write 1904 or 1970


def _picture(frame: av.VideoFrame, side: int) -> np.ndarray:
    """Upright RGB, shrunk while it is still in the decoder's format."""
    k = min(1.0, side / max(frame.width, frame.height))
    w, h = max(2, round(frame.width * k / 2) * 2), max(2, round(frame.height * k / 2) * 2)
    rgb = frame.to_ndarray(format="rgb24", width=w, height=h)
    return np.ascontiguousarray(np.rot90(rgb, round((frame.rotation or 0) / 90) % 4))


class Clip:
    """One open video file."""

    def __init__(self, path: Path) -> None:
        try:
            self.box = av.open(str(path))
        except av.error.FFmpegError as e:
            raise ValueError("The video is damaged and cannot be opened.") from e
        if not self.box.streams.video:
            self.box.close()
            raise ValueError("This file has sound but no picture.")
        self.stream = self.box.streams.video[0]
        self.stream.codec_context.thread_type = "AUTO"
        self.codec = self.stream.codec_context.name
        length = self.stream.duration * self.stream.time_base if self.stream.duration else 0
        self.duration = float(length or (self.box.duration or 0) / av.time_base)
        self.taken_at = _taken({**self.box.metadata, **self.stream.metadata})
        self.position = _position(self.box.metadata)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.box.close()

    def _decode(self, every: str, start: float | None = None) -> Iterator[tuple[float, av.VideoFrame]]:
        self.stream.codec_context.skip_frame = every
        if start is not None:
            self.box.seek(int(start * av.time_base), backward=True)
        first = float((self.stream.start_time or 0) * self.stream.time_base)
        try:
            for f in self.box.decode(self.stream):
                yield max(0.0, float(f.time or 0) - first), f
        except av.error.FFmpegError as e:             # a clip that breaks off half way is still worth what came before
            log.debug("Stopped reading a video early: %s", e)

    def frames(self, most: int = MOST_FRAMES, side: int = FRAME_SIDE) -> Iterator[tuple[float, np.ndarray]]:
        """Up to `most` moments spread over the clip, as (seconds, picture), not always in order."""
        gap = max(0.9, self.duration / most)
        if gap > 8:                                   # long recordings: jump instead of reading everything between
            for i in range(most):
                if got := next(self._decode("NONKEY", i * gap), None):
                    yield got[0], _picture(got[1], side)
            return
        at: list[float] = []
        for t, f in self._decode("NONKEY"):           # complete pictures only, which skips most of the decoding work
            if not at or t - at[-1] >= gap * 0.95:
                at.append(t)
                yield t, _picture(f, side)
        if self.duration > 180 or len(at) >= 8 or len(at) * 3 >= self.duration:
            return
        filled = sorted(at)
        for t, f in self._decode("NONREF", 0):         # complete pictures were far apart: fill in between
            if min((abs(t - x) for x in filled), default=9e9) >= max(gap, 1.8):
                filled.append(t)
                yield t, _picture(f, side)
                if len(filled) >= most:
                    return

    def at(self, seconds: float, side: int = FRAME_SIDE) -> np.ndarray:
        """The picture at one moment."""
        last = None
        for t, f in self._decode("DEFAULT", max(0.0, seconds)):
            last = f
            if t >= seconds - 0.02:
                break
        if last is None:
            raise ValueError("The video has no readable picture there.")
        return _picture(last, side)


def frame_at(path: Path, seconds: float, side: int = FRAME_SIDE) -> np.ndarray:
    with Clip(path) as clip:
        return clip.at(seconds, side)


class Cast:
    """Gathers the faces of a clip into one entry per person."""

    def __init__(self) -> None:
        self.seen: list[list[Face]] = []
        self.sums: list[np.ndarray] = []

    def add(self, faces: list[Face]) -> None:
        used: set[int] = set()
        for f in sorted(faces, key=lambda f: -f.quality):
            fit = [(float(s @ f.emb) / max(float(np.linalg.norm(s)), 1e-9), i) for i, s in enumerate(self.sums) if i not in used]
            best = max(fit, default=(0.0, -1))
            if best[0] >= SAME_PERSON:
                self.seen[best[1]].append(f)
                self.sums[best[1]] = self.sums[best[1]] + f.emb * (0.1 + f.quality)
                used.add(best[1])
            else:
                used.add(len(self.seen))
                self.seen.append([f])
                self.sums.append(f.emb * (0.1 + f.quality))

    def people(self, most: int = 40) -> list[Face]:
        """The clearest view of each person, described by their five clearest views together."""
        groups = [g for g in self.seen if len(g) > 1 or g[0].quality >= 0.35]      # a single blurred face says nothing
        out = []
        for g in sorted(groups, key=lambda g: (-len(g), -max(f.quality for f in g)))[:most]:
            top = sorted(g, key=lambda f: -f.quality)[:5]
            v = np.sum([f.emb * (0.1 + f.quality) for f in top], axis=0)
            best = top[0]
            best.emb = (v / max(float(np.linalg.norm(v)), 1e-9)).astype(np.float32)
            out.append(best)
        return out


def watch(path: Path, engine: VisionEngine) -> tuple[Decoded, list[Face]]:
    """Look through a video. Returns a cover picture with the clip's facts, and one face for each person in it."""
    with Clip(path) as clip:
        cast, cover, score, size = Cast(), None, -1.0, (0, 0)
        batch: list[tuple[float, np.ndarray]] = []

        def look() -> None:
            nonlocal cover, score
            for (t, rgb), faces in zip(batch, engine.analyse([b[1] for b in batch], LOOK_AT), strict=True):
                for f in faces:
                    f.at = t
                cast.add(faces)
                # A cover should show people clearly; failing that, any frame that is neither black nor flat.
                s = sum(f.quality for f in faces) * 10 + min(float(rgb[::8, ::8].std()) / 60, 1.0)
                if s > score:
                    cover, score = rgb, s
            batch.clear()

        for t, rgb in clip.frames():
            if size == (0, 0):
                size = rgb.shape[:2]
            elif rgb.shape[:2] != size:
                continue
            batch.append((t, rgb))
            if len(batch) == 8:
                look()
        if batch:
            look()
        if cover is None:
            raise ValueError("The video has no readable picture.")
        ctx = clip.stream.codec_context
        w, h = ctx.width, ctx.height
        if (w >= h) != (cover.shape[1] >= cover.shape[0]):
            w, h = h, w
        return Decoded(cover, w, h, clip.taken_at, clip.duration), cast.people()
