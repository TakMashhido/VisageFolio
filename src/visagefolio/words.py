"""Reading the text inside photos, so screenshots, signs and documents can be found by what they say.

Text is found with PP-OCRv6 and read line by line. Lines it cannot read well are tried again with a Devanagari model.
"""

from __future__ import annotations

import gc
import logging
import re
import threading
import time
import unicodedata
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

from .config import Paths
from .db import Database
from .library import Cancelled
from .vision import load_image
from .weights import download

log = logging.getLogger("visagefolio.words")
Progress = Callable[[str, float], None]
HUB = "https://huggingface.co/PaddlePaddle/{0}_onnx/resolve/main/{1}"
FIND, READ, HINDI = "PP-OCRv6_small_det", "PP-OCRv6_small_rec", "devanagari_PP-OCRv5_mobile_rec"
SIDE = 1600                      # longest side for pictures made of text
PHOTO_SIDE = 960                 # and for ordinary photos, where only signs and labels matter
MEMORY = int(1.2 * 2**30)        # most graphics memory each model may hold
WIDTHS = (320, 480, 640, 960, 1280, 1920, 3200)      # few different shapes: the graphics card prepares each new one anew
INK, BOX, GROW = 0.2, 0.45, 1.4  # the detector's own settings: pixel and box thresholds, and how far to widen a box
SURE = 0.8                       # below this a line is more likely noise than words
LINE = 48
# Collections that usually hold text are read first, so searching pays off early.
FIRST = ("Screenshots", "Documents", "Memes and posters")


@dataclass
class Line:
    text: str
    sure: float
    box: np.ndarray              # four corners in pixels


def text_files(models: Path) -> dict[str, Path]:
    return {f"{m}/{f}": models / "text" / f"{m}{Path(f).suffix}" for m in (FIND, READ, HINDI) for f in ("inference.onnx", "inference.yml")}


def text_model_ready(models: Path) -> bool:
    return all(p.exists() for p in text_files(models).values())


def ensure_text_model(models: Path, progress: Progress | None = None) -> None:
    files = text_files(models)
    for i, (name, path) in enumerate(files.items()):
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            download(HUB.format(*name.split("/")), path, None,
                     lambda _, f, i=i: progress and progress("text model", (i + f) / len(files)))


def _alphabet(yml: Path) -> list[str]:
    """The characters a reading model knows, in the order of its outputs."""
    out, on = [], False
    for line in yml.read_text("utf8").splitlines():
        if on:
            m = re.match(r"\s*- (.*)$", line)
            if not m:
                break
            c = m[1]
            if len(c) >= 2 and c[0] == c[-1] == "'":
                c = c[1:-1].replace("''", "'")
            elif len(c) >= 2 and c[0] == c[-1] == '"':
                c = c[1:-1].encode().decode("unicode_escape") if "\\" in c else c[1:-1]
            out.append(c)
        elif line.strip() == "character_dict:":
            on = True
    return ["", *out, " "]


class TextEngine:
    def __init__(self, models: Path) -> None:
        import onnxruntime as ort
        import torch

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        files = text_files(models)
        providers: list = ["CPUExecutionProvider"]
        if torch.cuda.is_available() and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, ("CUDAExecutionProvider", {
                "arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC",
                "gpu_mem_limit": MEMORY}))
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self._net = {m: ort.InferenceSession(str(files[f"{m}/inference.onnx"]), opts, providers=providers) for m in (FIND, READ, HINDI)}
        self._letters = {m: _alphabet(files[f"{m}/inference.yml"]) for m in (READ, HINDI)}
        self._lock = threading.RLock()

    def _run(self, model: str, x: np.ndarray) -> np.ndarray:
        net = self._net[model]
        return net.run(None, {net.get_inputs()[0].name: x})[0]

    def find(self, bgr: np.ndarray) -> list[np.ndarray]:
        """Four corners of every line of text."""
        h, w = bgr.shape[:2]
        k = min(1.0, SIDE / max(h, w))
        # Whole steps of 160 keep the number of different shapes small.
        tw, th = (max(160, int(np.ceil(v * k / 160)) * 160) for v in (w, h))
        img = cv2.resize(bgr, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        ih, iw = img.shape[:2]
        x = np.zeros((th, tw, 3), np.float32)
        x[:ih, :iw] = (img / 255.0 - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
        ink = self._run(FIND, x.transpose(2, 0, 1)[None])[0, 0][:ih, :iw]
        out = []
        shapes, _ = cv2.findContours((ink > INK).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(shapes, key=cv2.contourArea, reverse=True)[:400]:
            (cx, cy), (bw, bh), turn = cv2.minAreaRect(c)
            if min(bw, bh) < 3:
                continue
            x0, y0, rw, rh = cv2.boundingRect(c)
            mask = np.zeros((rh, rw), np.uint8)
            cv2.drawContours(mask, [c - (x0, y0)], -1, 1, -1)
            if cv2.mean(ink[y0:y0 + rh, x0:x0 + rw], mask)[0] < BOX:
                continue
            grow = 2 * bw * bh * GROW / (2 * (bw + bh))
            corners = cv2.boxPoints(((cx, cy), (bw + grow, bh + grow), turn)) / k
            s, d = corners.sum(1), corners[:, 1] - corners[:, 0]
            out.append(np.float32([corners[s.argmin()], corners[d.argmin()], corners[s.argmax()], corners[d.argmax()]]))
        return out

    @staticmethod
    def _strip(bgr: np.ndarray, q: np.ndarray) -> np.ndarray:
        w = int(max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[3] - q[2]), 1))
        h = int(max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2]), 1))
        m = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
        s = cv2.warpPerspective(bgr, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return np.rot90(s) if h >= w * 1.5 else s

    def _read(self, model: str, strips: Sequence[np.ndarray]) -> list[tuple[str, float]]:
        letters = self._letters[model]
        wide = [max(1, round(s.shape[1] * LINE / s.shape[0])) for s in strips]
        order = sorted(range(len(strips)), key=lambda i: wide[i])
        out: list[tuple[str, float]] = [("", 0.0)] * len(strips)
        while order:
            # Lines of similar length are read together; the longer they are, the fewer at once.
            width = next(w for w in WIDTHS if w >= min(WIDTHS[-1], wide[order[0]]))
            most = 16 if width <= 960 else 8 if width <= 1280 else 4 if width <= 1920 else 2
            part = [i for i in order[:most] if wide[i] <= width] or order[:1]
            order = order[len(part):]
            x = np.zeros((most if len(part) > most // 2 else most // 2, 3, LINE, width), np.float32)
            for n, i in enumerate(part):
                w = min(wide[i], width)
                x[n, :, :, :w] = cv2.resize(strips[i], (w, LINE)).transpose(2, 0, 1) / 127.5 - 1
            p = self._run(model, x)
            best, prob = p.argmax(2), p.max(2)
            for n, i in enumerate(part):
                keep = (best[n] != 0) & np.concatenate([[True], best[n][1:] != best[n][:-1]])
                if keep.any():
                    out[i] = "".join(letters[c] for c in best[n][keep]), float(prob[n][keep].mean())
        return out

    def read(self, rgb: np.ndarray) -> list[Line]:
        """Every line of text in reading order."""
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        with self._lock:
            boxes = self.find(bgr)
            if not boxes:
                return []
            strips = [self._strip(bgr, q) for q in boxes]
            got = self._read(READ, strips)
            weak = [i for i, (_, sure) in enumerate(got) if sure < 0.9]
            for i, (text, sure) in zip(weak, self._read(HINDI, [strips[i] for i in weak]) if weak else [], strict=True):
                if sure > got[i][1] and any("\u0900" <= c <= "\u097f" for c in text):
                    got[i] = text, sure
        lines = [Line(t.strip(), s, q) for (t, s), q in zip(got, boxes, strict=True)
                 if s >= SURE and sum(c.isalnum() for c in t) >= 2]
        return in_order(lines)


def in_order(lines: list[Line]) -> list[Line]:
    """Top to bottom, and left to right within one row."""
    rows: list[list[Line]] = []
    for x in sorted(lines, key=lambda x: float(x.box[:, 1].mean())):
        mid, tall = float(x.box[:, 1].mean()), float(np.ptp(x.box[:, 1]))
        if rows and abs(mid - float(np.mean([y.box[:, 1].mean() for y in rows[-1]]))) < tall * 0.4:
            rows[-1].append(x)
        else:
            rows.append([x])
    return [x for r in rows for x in sorted(r, key=lambda x: float(x.box[:, 0].min()))]


def plain(text: str) -> str:
    """One spelling for searching: no case, no accents on Latin letters, single spaces."""
    t = unicodedata.normalize("NFKD", text).casefold()
    t = "".join(c for c in t if not "\u0300" <= c <= "\u036f")
    return " ".join(unicodedata.normalize("NFC", t).split())


class Words:
    def __init__(self, db: Database, paths: Paths, engine: Callable[[], TextEngine] | None = None) -> None:
        self.db, self.paths = db, paths
        self._make = engine or (lambda: TextEngine(paths.models))
        self.make_room: Callable[[], None] = lambda: None      # frees the graphics card before loading
        self.wanted = threading.Event()              # set while something else needs the graphics card
        self.away = threading.Event()                # set once reading has let go of it

    @property
    def ready(self) -> bool:
        return text_model_ready(self.paths.models)

    def progress(self) -> dict:
        total = self.db.value("SELECT COUNT(*) FROM photos WHERE kind='library' AND status='ok' AND duration IS NULL")
        done = self.db.value("""SELECT COUNT(*) FROM words w JOIN photos p ON p.id=w.photo_id
                                WHERE p.kind='library' AND p.status='ok'""")
        return {"ready": self.ready, "done": done, "total": total}

    def read(self, progress: Progress, stopped: Callable[[], bool]) -> dict:
        """Read every photo that has not been read yet."""
        todo = self.db.all(
            f"""SELECT p.id, p.path, s.tag FROM photos p LEFT JOIN words w ON w.photo_id=p.id LEFT JOIN scenes s ON s.photo_id=p.id
                WHERE p.kind='library' AND p.status='ok' AND p.duration IS NULL AND w.photo_id IS NULL
                ORDER BY COALESCE(s.tag,'') IN ({','.join('?' * len(FIRST))}) DESC, p.taken_at DESC""", FIRST)
        found = done = trouble = 0
        if not todo:
            return {"read": 0, "found": 0}
        progress("Loading the text model", 0)
        engine = self._load()

        def open_(r) -> tuple[int, np.ndarray | None]:
            try:
                return r["id"], load_image(Path(r["path"]), SIDE if (r["tag"] or "Documents") in FIRST else PHOTO_SIDE).rgb
            except (OSError, ValueError):
                return r["id"], None

        t0, rest, size = time.time(), iter(todo), 12
        with ThreadPoolExecutor(6, thread_name_prefix="words") as pool:
            ahead = [pool.map(open_, part) for _ in range(2) if (part := list(islice(rest, size)))]
            while ahead:
                if self.wanted.is_set():
                    engine = None
                    self._wait(progress, stopped, done / len(todo))
                if stopped():
                    raise Cancelled
                engine = engine or self._load()
                batch = list(ahead.pop(0))
                if part := list(islice(rest, size)):
                    ahead.append(pool.map(open_, part))
                rows, seen = [], 0
                for pid, rgb in batch:
                    if seen and (stopped() or self.wanted.is_set()):       # react now, not after the whole batch
                        ahead.insert(0, batch[seen:])
                        break
                    seen += 1
                    try:
                        text = "\n".join(x.text for x in engine.read(rgb)) if rgb is not None else ""
                        trouble = 0
                    except Exception:                # one odd picture must not stop the rest
                        log.warning("Could not read the text in photo %s", pid, exc_info=True)
                        trouble += 1
                        if trouble >= 5:
                            raise
                        continue                     # left unread, so the next run tries it again
                    found += bool(text)
                    rows.append((pid, text, plain(text), time.time(), pid))
                with self.db.tx() as c:
                    c.executemany("""INSERT OR REPLACE INTO words(photo_id, text, plain, read_at)
                                     SELECT ?,?,?,? WHERE EXISTS (SELECT 1 FROM photos WHERE id=?)""", rows)
                done += seen
                progress(f"Reading text in photos: {done:,} of {len(todo):,} "
                         f"({done / max(time.time() - t0, 1e-3):.0f} per second)", done / len(todo))
        return {"read": done, "found": found}

    def _load(self) -> TextEngine:
        self.make_room()
        return self._make()

    def _wait(self, progress: Progress, stopped: Callable[[], bool], done: float) -> None:
        gc.collect()
        self.away.set()
        progress("Reading text is paused while you ask about a photo", done)
        while self.wanted.is_set() and not stopped():
            time.sleep(0.1)
        self.away.clear()

    def search(self, text: str, most: int = 2000) -> tuple[list[int], list[int]]:
        """Photos holding the exact phrase, and photos holding every word of it somewhere. Newest first."""
        phrase = plain(text)
        words = [w for w in re.split(r"[\s,;:!?\"“”]+", phrase) if len(w) > 1 or w.isdigit()]
        if not words or max(map(len, words)) < 2:
            return [], []
        rows = self.db.all(
            f"""SELECT w.photo_id, instr(w.plain, ?) > 0 whole, w.plain, instr(replace(w.plain, ' ', ''), ?) > 0 squeezed
                FROM words w JOIN photos p ON p.id=w.photo_id WHERE p.status='ok' AND p.kind='library'
                  AND ((squeezed AND ?) OR ({' AND '.join(['instr(w.plain, ?) > 0'] * len(words))}))
                ORDER BY p.taken_at DESC""", [phrase, tight := phrase.replace(" ", ""), len(tight) >= 8, *words])
        # "cat" should not match "location": each word has to begin where a word begins. Longer phrases may have lost
        # their spaces while being read, so those also match without any.
        starts = [re.compile(rf"(?<!\w){re.escape(w)}") for w in words]
        rows = [r for r in rows if (r["squeezed"] and len(tight) >= 8) or all(s.search(r["plain"]) for s in starts)]
        whole = [r["photo_id"] for r in rows if r["whole"] or (r["squeezed"] and len(tight) >= 8)]
        known = set(whole)
        return whole[:most], [r["photo_id"] for r in rows if r["photo_id"] not in known][:most]
