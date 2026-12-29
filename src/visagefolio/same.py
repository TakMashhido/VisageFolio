"""Telling whether two files are the same picture, one saved at a lower quality. Photos taken a moment apart
look alike too, so every pair is compared in detail before it counts."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
import torch

SIDE = 480                       # pictures are compared at this size, or at the smaller one's own size
FAR = 26                         # bits two fingerprints may differ before a pair is not worth comparing
SAME, SAME_SIZE, SAME_SMALL = 12.0, 9.0, 6.0      # largest difference inside one picture; stricter when neither file is the smaller one

SAME_FLAT = 4.0


def likely(prints: np.ndarray, shape: np.ndarray, far: int = FAR) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairs of rows with nearly the same fingerprint and the same proportions, and how many bits differ."""
    gpu = torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 1.5 * 2**30
    device = torch.device("cuda" if gpu else "cpu")
    x = torch.from_numpy(np.unpackbits(prints, axis=1).astype(np.float32) * 2 - 1).to(device)
    ratio = torch.from_numpy(np.log(shape).astype(np.float32)).to(device)
    a, b, bits = [], [], []
    for s in range(0, len(x), 2048):
        d = (x.shape[1] - x[s:s + 2048] @ x[s:].T) / 2
        i, j = torch.where((d <= far) & ((ratio[s:s + 2048, None] - ratio[None, s:]).abs() < 0.03))
        ahead = i < j
        i, j = i[ahead], j[ahead]
        a.append((i + s).cpu().numpy())
        b.append((j + s).cpu().numpy())
        bits.append(d[i, j].cpu().numpy())
    if not a:
        return (np.empty(0, np.int64),) * 3
    return np.concatenate(a), np.concatenate(b), np.concatenate(bits)


def difference(x: np.ndarray, y: np.ndarray) -> float:
    """How much the most different spot of two pictures differs, 0 to 255. Compression and resizing change every
    part a little; another shot of the same scene changes some part a lot."""
    h, w = min((x.shape[:2], y.shape[:2]), key=max)
    k = min(1, SIDE / max(h, w))
    w, h = max(8, round(w * k)), max(8, round(h * k))
    x, y = (cv2.GaussianBlur(cv2.resize(v, (w, h), interpolation=cv2.INTER_AREA), (0, 0), 0.8).astype(np.float32) for v in (x, y))
    spot = max(4.0, max(h, w) / 40)
    grid = max(1, round(w / spot)), max(1, round(h / spot))
    return float(cv2.resize(np.abs(x - y).mean(2), grid, interpolation=cv2.INTER_AREA).max())


def detail(rgb: np.ndarray, size: tuple[int, int]) -> float:
    """Fine detail left when a picture is shown at the given width and height."""
    g = cv2.cvtColor(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_32F).std())


def is_same(diff: float, small: Sequence[int], big: Sequence[int], flat: bool = False) -> bool:
    """Whether a difference is small enough. Two screenshots of one page differ by little more than the clock, so
    flat pictures need a closer match."""
    equal = small[0] * small[1] > 0.96 * big[0] * big[1]
    if flat:
        return diff <= (SAME_FLAT if equal else SAME_FLAT * 2)
    return diff <= (SAME if not equal else SAME_SIZE if max(small) >= 300 else SAME_SMALL)
