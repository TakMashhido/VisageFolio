"""Finding photos saved more than once: exact copies, copies of lower quality, and shots that look alike."""

from __future__ import annotations

import filecmp
import hashlib
import math
import os
import re
import shutil
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

from .config import Paths
from .db import Database
from .library import Cancelled
from .same import detail, difference, is_same, likely
from .scenes import Scenes
from .sorter import Sorter, sub_folder
from .stamps import FLAT
from .trash import Trash
from .vision import load_image

Progress = Callable[[str, float], None]
SAMPLE = 1 << 16
EXTRA_NAME = re.compile(r"(\s\(\d+\)|[-_ ]+copy(\s?\d+)?|[-_]\d{1,2}|~\d+)$", re.IGNORECASE)      # IMG (1), IMG copy, IMG-3


def digest(path: Path, size: int) -> str:
    """The size plus three samples. Enough to propose duplicates; whole files are compared before any is set aside."""
    h = hashlib.blake2b(str(size).encode(), digest_size=16)
    with path.open("rb") as f:
        for at in sorted({0, max(size // 2 - SAMPLE // 2, 0), max(size - SAMPLE, 0)}):
            f.seek(at)
            h.update(f.read(SAMPLE))
    return h.hexdigest()


class Twins:
    def __init__(self, db: Database, paths: Paths, scenes: Scenes, sorter: Sorter, trash: Trash) -> None:
        self.db, self.paths, self.scenes, self.sorter, self.trash = db, paths, scenes, sorter, trash

    @property
    def aside(self) -> Path:
        return self.paths.home / "Set aside"

    def find(self, progress: Progress, stopped: Callable[[], bool]) -> dict:
        self._sample(progress, stopped)
        rows = self.db.all(
            """SELECT p.id, p.path, p.size, p.mtime, p.width, p.height, p.duration, d.digest, s.look, s.tag, s.print,
                      CASE WHEN w.how='camera' THEN w.shot END shot,
                      EXISTS (SELECT 1 FROM spared x WHERE x.photo_id=p.id) spared,
                      EXISTS (SELECT 1 FROM favourites v WHERE v.photo_id=p.id) fav,
                      EXISTS (SELECT 1 FROM album_photos a WHERE a.photo_id=p.id) album,
                      EXISTS (SELECT 1 FROM moves m WHERE m.photo_id=p.id AND m.action='move' AND m.state='done') filed,
                      EXISTS (SELECT 1 FROM faces f JOIN labels l ON l.face_id=f.id WHERE f.photo_id=p.id) taught
               FROM photos p LEFT JOIN digests d ON d.photo_id=p.id AND d.size=p.size AND ABS(d.mtime-p.mtime)<=2
               LEFT JOIN scenes s ON s.photo_id=p.id LEFT JOIN dates w ON w.photo_id=p.id
               WHERE p.kind='library' AND p.status='ok'""")
        info = {r["id"]: r for r in rows}
        by_digest: dict[str, list[int]] = defaultdict(list)
        for r in rows:
            if r["digest"]:
                by_digest[r["digest"]].append(r["id"])
        out: list[tuple] = []
        extra: set[int] = set()
        # Every file is stood for by one of its exact copies.
        same: dict[int, list[int]] = {i: [i] for i in info}
        for g in (g for g in by_digest.values() if len(g) > 1):
            keep = min(g, key=lambda i: self._original(info[i]))
            for i in g:
                same.pop(i)
            same[keep] = g
        low = self._lower(info, [i for i in same if info[i]["duration"] is None and info[i]["print"]], progress, stopped)
        for n, (best, worse) in enumerate(sorted(low.items()), 1):
            out.append((best, "low", n, 1))
            for w in worse:
                out += [(i, "low", n, info[i]["spared"]) for i in same[w]]
                extra.update(same.pop(w))
        for n, (keep, g) in enumerate(((k, g) for k, g in same.items() if len(g) > 1), 1):
            out += [(i, "copy", n, int(i == keep)) for i in g]
            extra.update(i for i in g if i != keep)
        progress("Looking for shots of the same moment", 0.97)
        if self.scenes.ready and self.scenes.progress()["done"]:
            alike = []
            for g in self.scenes.look_alikes([i for i in info if i not in extra]):
                # A video is only like another of the same length: one matching cover says little about the rest.
                length: dict[int | None, list[int]] = defaultdict(list)
                for i in g:
                    length[None if info[i]["duration"] is None else round(info[i]["duration"])].append(i)
                alike += [x for x in length.values() if len(x) > 1]
            for n, g in enumerate(alike, 1):
                keep = max(g, key=lambda i: self._best(info[i]))
                out += [(i, "alike", n, int(i == keep)) for i in g]
        with self.db.tx() as c:
            c.execute("DELETE FROM twins")
            c.executemany("INSERT INTO twins(photo_id, kind, grp, keep) VALUES (?,?,?,?)", out)
            c.executemany("DELETE FROM spared WHERE photo_id=?", [(i,) for i in low])      # these stay anyway
        self.db.set_setting("twins_at", str(time.time()))
        return self.summary()

    def _lower(self, info: dict, ids: list[int], progress: Progress, stopped: Callable[[], bool]) -> dict[int, list[int]]:
        """For each best version, the lower-quality files of the same picture. Every one is compared with the file
        that stays, never with another copy, so small differences cannot add up."""
        if len(ids) < 2:
            return {}
        progress("Looking for lower-quality copies", 0.3)
        size = {i: (info[i]["width"], info[i]["height"]) for i in ids}
        a, b, _ = likely(np.stack([np.frombuffer(info[i]["print"], np.uint8) for i in ids]),
                         np.array([size[i][0] / size[i][1] for i in ids]))
        # Best first: more pixels, then a camera's own file, then the one that was compressed less.
        rank = {i: (int(math.log(max(size[i][0] * size[i][1], 1)) * 25), info[i]["shot"] is not None, info[i]["size"], -i)
                for i in ids}
        pairs = []
        for p, q in zip(a.tolist(), b.tolist(), strict=True):
            big, small = sorted((ids[p], ids[q]), key=rank.__getitem__, reverse=True)
            s, t = info[big]["shot"], info[small]["shot"]
            if s is None or t is None or abs(s - t) <= 2:            # two moments are two photos, however alike
                pairs.append((big, small))
        pairs.sort()

        @lru_cache(maxsize=512)
        def seen(i: int) -> np.ndarray | None:
            raw = cv2.imread(str(self.trash.preview(i)))
            return None if raw is None else cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)

        def compare(pair: tuple[int, int]) -> float | None:
            big, small = pair
            more, bigger = info[big]["size"] / max(info[small]["size"], 1), max(size[big]) > 1.02 * max(size[small])
            # More pixels in fewer bytes is an enlarged or edited copy, and the smaller file may be the original.
            # Equal in pixels, one with a date and one with far more bytes: each has something the other lacks.
            if (bigger and more < 1 or more < 1 / 1.2
                    or info[small]["shot"] is not None and info[big]["shot"] is None and more < 1.2):
                return None
            x, y = seen(big), seen(small)
            if x is None or y is None:
                return None
            d = difference(x, y)
            flat = info[big]["tag"] in FLAT or info[small]["tag"] in FLAT
            if not is_same(d, size[small], size[big], flat):
                return None
            # A larger file can still be the worse one, if it was blown up from something small.
            to = y.shape[1], y.shape[0]
            if detail(x, to) < 0.55 * detail(y, to):
                return None
            if bigger and more < 1.2 and max(size[small]) > 480:
                try:
                    k = min(1, 1600 / max(size[small]))
                    x, y = (load_image(Path(info[i]["path"]), 2048).rgb for i in pair)
                    to = round(size[small][0] * k), round(size[small][1] * k)
                    if detail(x, to) < 0.7 * detail(y, to):
                        return None
                except (OSError, ValueError):
                    return None
            return d

        near: dict[int, list[tuple[float, int]]] = defaultdict(list)
        with ThreadPoolExecutor(6, thread_name_prefix="compare") as pool:
            for s in range(0, len(pairs), 400):
                if stopped():
                    raise Cancelled
                part = pairs[s:s + 400]
                for (big, small), d in zip(part, pool.map(compare, part), strict=True):
                    if d is not None:
                        near[small].append((d, big))
                progress(f"Comparing photos in detail: {min(s + 400, len(pairs)):,} of {len(pairs):,}",
                         0.35 + 0.6 * s / len(pairs))
        stays: dict[int, list[int]] = defaultdict(list)
        gone: set[int] = set()
        for i in sorted(near, key=rank.__getitem__, reverse=True):
            best = min(((d, big) for d, big in near[i] if big not in gone), default=None)
            if best:
                stays[best[1]].append(i)
                gone.add(i)
        return dict(stays)

    def _sample(self, progress: Progress, stopped: Callable[[], bool]) -> None:
        """Only files of exactly equal size can be identical, so only those are opened."""
        todo = self.db.all(
            """SELECT p.id, p.path, p.size, p.mtime FROM photos p
               LEFT JOIN digests d ON d.photo_id=p.id AND d.size=p.size AND ABS(d.mtime-p.mtime)<=2
               WHERE p.kind='library' AND p.status='ok' AND d.photo_id IS NULL AND p.size IN
                 (SELECT size FROM photos WHERE kind='library' AND status='ok' GROUP BY size HAVING COUNT(*)>1)
               ORDER BY p.path""")

        def work(r) -> tuple | None:
            try:
                return r["id"], r["size"], r["mtime"], digest(Path(r["path"]), r["size"])
            except OSError:
                return None

        done, rest = 0, iter(todo)
        with ThreadPoolExecutor(6, thread_name_prefix="digest") as pool:
            while part := list(islice(rest, 400)):
                if stopped():
                    raise Cancelled
                got = [x for x in pool.map(work, part) if x]
                with self.db.tx() as c:
                    c.executemany("INSERT OR REPLACE INTO digests(photo_id, size, mtime, digest) VALUES (?,?,?,?)", got)
                done += len(part)
                progress(f"Checking for copies: {done:,} of {len(todo):,}", 0.3 * done / len(todo))

    @staticmethod
    def _original(r) -> tuple:
        """Sorts the copy most worth keeping first: one you used, then a clean file name, then the oldest."""
        stem = Path(r["path"]).stem
        return (-r["fav"], -r["album"], -r["filed"], -r["taught"], bool(EXTRA_NAME.search(stem)), r["mtime"],
                len(r["path"]), r["path"])

    @staticmethod
    def _best(r) -> tuple:
        return r["fav"], r["album"], r["taught"], (r["width"] or 0) * (r["height"] or 0), r["look"] or 0, r["size"]

    # showing them

    @staticmethod
    def _whole(kind: str) -> str:
        """Groups that can still be judged. Copies were only compared with the best file, so once that one has left the
        library nothing is known about the others until the next check. Look-alikes just need two photos."""
        best = "" if kind == "alike" else " AND SUM(x.keep=1 AND s.photo_id IS NULL)>0"
        return f"""(SELECT x.grp FROM twins x JOIN photos q ON q.id=x.photo_id LEFT JOIN spared s ON s.photo_id=x.photo_id
                    WHERE x.kind=? AND q.status='ok' GROUP BY x.grp HAVING COUNT(*)>1{best})"""

    def summary(self) -> dict:
        def count(kind: str) -> dict:
            r = self.db.one(
                f"""SELECT COUNT(DISTINCT t.grp) groups, COALESCE(SUM(t.keep=0),0) extra,
                           COALESCE(SUM((t.keep=0)*p.size),0) bytes
                    FROM twins t JOIN photos p ON p.id=t.photo_id WHERE t.kind=? AND p.status='ok'
                      AND t.grp IN {self._whole(kind)}""", (kind, kind))
            return dict(r)
        at = self.db.setting("twins_at")
        return {"at": float(at) if at else None, "copy": count("copy"), "low": count("low"),
                "alike": count("alike"), "folder": str(self.aside)}

    def groups(self, kind: str, offset: int, limit: int) -> dict:
        ids = self.db.all(
            f"""SELECT t.grp, SUM(p.size) b FROM twins t JOIN photos p ON p.id=t.photo_id
                WHERE t.kind=? AND p.status='ok' AND t.grp IN {self._whole(kind)} GROUP BY t.grp ORDER BY b DESC, t.grp""", (kind, kind))
        out = []
        for g in ids[offset:offset + limit]:
            rows = self.db.all(
                """SELECT p.id, p.path, p.width w, p.height h, p.size, p.taken_at t, t.keep FROM twins t
                   JOIN photos p ON p.id=t.photo_id LEFT JOIN spared s ON s.photo_id=p.id
                   WHERE t.kind=? AND t.grp=? AND p.status='ok'
                   ORDER BY t.keep DESC, s.photo_id IS NOT NULL, p.path""", (kind, g["grp"]))
            out.append({"id": g["grp"], "photos": [
                {**dict(r), "name": Path(r["path"]).name, "folder": str(Path(r["path"]).parent)} for r in rows]})
        return {"total": len(ids), "groups": out}

    def spare(self, photo_id: int, keep: bool) -> None:
        """Keep one lower-quality copy, now and after later checks."""
        with self.db.tx() as c:
            if keep:
                c.execute("INSERT OR IGNORE INTO spared SELECT id FROM photos WHERE id=?", (photo_id,))
            else:
                c.execute("DELETE FROM spared WHERE photo_id=?", (photo_id,))
            c.execute("UPDATE twins SET keep=? WHERE photo_id=? AND kind='low'", (int(keep), photo_id))

    # clearing them out

    def clear(self, kind: str, how: str, only: Sequence[int] | None, progress: Progress, stopped: Callable[[], bool]) -> dict:
        """Delete every extra file of one kind, after checking that the one that stays is still there and unchanged."""
        stays = {r["grp"]: r for r in self.db.all(
            """SELECT t.grp, p.id, p.path, p.size, p.mtime FROM twins t JOIN photos p ON p.id=t.photo_id
               WHERE t.kind=? AND t.keep=1 AND p.status='ok' AND NOT EXISTS
                 (SELECT 1 FROM spared s WHERE s.photo_id=p.id)""", (kind,))}
        rows = [r for r in self.db.all(
            """SELECT t.grp, p.id, p.path, p.size, p.mtime FROM twins t JOIN photos p ON p.id=t.photo_id
               WHERE t.kind=? AND t.keep=0 AND p.status='ok' ORDER BY t.grp, p.id""", (kind,)) if r["grp"] in stays]
        if kind == "tiny":                               # nothing to compare: they are all fragments
            rows = self.db.all("SELECT id, path, size, mtime FROM photos WHERE kind='library' AND status='tiny'")
        if only is not None:
            wanted = set(only)
            rows = [r for r in rows if r["id"] in wanted]
        going, left, gone = [], 0, 0
        for n, r in enumerate(rows, 1):
            if stopped():
                raise Cancelled
            if kind == "tiny":
                going.append(r["id"])
                continue
            k = stays[r["grp"]]
            if self._unchanged(k) and self._unchanged(r) and (kind != "copy" or self._identical(k["path"], r["path"])):
                self._inherit(r["id"], k["id"])
                going.append(r["id"])
            elif self._lost(k, r):
                gone += 1
            else:
                left += 1
            if n % 50 == 0 or n == len(rows):
                progress(f"Checking the photos that stay: {n:,} of {len(rows):,}", 0.3 * n / len(rows))
        if how == "app":
            return {"how": how, "done": self.trash.hide(going), "failed": left, "gone": gone, "bytes": 0}
        if not going:
            return {"how": how, "done": 0, "failed": left, "gone": gone, "bytes": 0}

        def step(message: str, f: float) -> None:
            progress(message, 0.3 + 0.7 * f)

        if how == "erase":
            got = self.trash.destroy(going, step, stopped)
        else:
            self.trash.mark(going)
            got = self.trash.collect(step, stopped)
        return {"how": how, "done": got["done"], "failed": got["failed"] + left, "gone": gone, "bytes": got.get("bytes", 0)}

    def _lost(self, *rows) -> bool:
        """Whether one of these files was removed outside the app. Such a photo leaves the library, as after a scan, so the
        pair is no longer listed, and what is left of it stays: it may be the last copy."""
        away = [r["id"] for r in rows if not Path(r["path"]).exists() and Path(r["path"]).parent.is_dir()]
        with self.db.tx() as c:
            c.executemany("UPDATE photos SET status='missing' WHERE id=? AND status='ok'", [(i,) for i in away])
        return bool(away)

    @staticmethod
    def _unchanged(r) -> bool:
        try:
            st = os.stat(r["path"])
        except OSError:
            return False
        return st.st_size == r["size"] and abs(st.st_mtime - r["mtime"]) <= 2

    @staticmethod
    def _identical(a: str, b: str) -> bool:
        try:
            return filecmp.cmp(a, b, shallow=False)
        except OSError:
            return False

    # setting aside

    def set_copies_aside(self, progress: Progress, stopped: Callable[[], bool]) -> dict:
        """Every exact copy but one per group, each compared byte for byte with the photo that stays."""
        rows = self.db.all(
            """SELECT t.grp, t.keep, p.id, p.path FROM twins t JOIN photos p ON p.id=t.photo_id
               WHERE t.kind='copy' AND p.status='ok' ORDER BY t.grp, t.keep DESC""")
        groups: dict[int, list] = defaultdict(list)
        for r in rows:
            groups[r["grp"]].append(r)
        steps = [(g[0], r) for g in groups.values() if g[0]["keep"] for r in g[1:]]
        return self._go([(r["id"], r["path"], k["id"], k["path"]) for k, r in steps], "Exact copies", progress, stopped)

    def set_aside(self, ids: Sequence[int], label: str, progress: Progress, stopped: Callable[[], bool]) -> dict:
        steps = []
        for i in dict.fromkeys(ids):
            if r := self.db.one("SELECT id, path FROM photos WHERE id=? AND kind='library' AND status IN ('ok','tiny')", (i,)):
                steps.append((r["id"], r["path"], None, None))
        return self._go(steps, label, progress, stopped)

    def _go(self, steps: list[tuple], label: str, progress: Progress, stopped: Callable[[], bool]) -> dict:
        if not steps:
            return {"batch": None, "done": 0, "failed": 0}
        self.aside.mkdir(parents=True, exist_ok=True)
        here, needed = self.aside.stat().st_dev, 0
        for _, raw, *_ in steps:                       # only photos on another disk take up new space
            try:
                st = os.stat(raw)
                needed += st.st_size if st.st_dev != here else 0
            except OSError:
                pass
        if needed > shutil.disk_usage(self.aside).free * 0.98:
            raise ValueError(f"There is not enough free space for these photos in {self.aside}.")
        base = self.aside / time.strftime("%Y-%m-%d %H.%M.%S")
        roots = [r["path"] for r in self.db.all("SELECT path FROM folders")]
        batch = self.sorter.open_batch("aside", base, [label])
        done = failed = 0
        for n, (pid, raw, keep_id, keep_path) in enumerate(steps, 1):
            if stopped():
                raise Cancelled
            src = Path(raw)
            try:
                same = keep_path is None or filecmp.cmp(keep_path, src, shallow=False)
            except OSError:
                same = False
            if same:
                if keep_id:
                    self._inherit(pid, keep_id)
                # Keep the folder structure, so the set-aside photos are easy to look through.
                same = self.sorter.step(batch, pid, "move", src, base / sub_folder(src, roots), status="aside") is not None
            done, failed = done + same, failed + (not same)
            progress(f"Setting photos aside: {n:,} of {len(steps):,}", n / len(steps))
        return {"batch": batch, "done": done, "failed": failed}

    def _inherit(self, gone: int, kept: int) -> None:
        """The photo that stays takes over what was said about the copy that goes: favourite, albums, names of faces."""
        with self.db.tx() as c:
            c.execute("INSERT OR IGNORE INTO favourites SELECT ?, created_at FROM favourites WHERE photo_id=?", (kept, gone))
            c.execute("""INSERT OR IGNORE INTO album_photos SELECT album_id, ?, added_at FROM album_photos
                         WHERE photo_id=?""", (kept, gone))
            c.execute("""UPDATE dates SET shot=(SELECT shot FROM dates WHERE photo_id=?), how='copy' WHERE photo_id=? AND shot IS NULL
                         AND EXISTS (SELECT 1 FROM dates WHERE photo_id=? AND how IN ('camera','printed','copy'))""",
                      (gone, kept, gone))
            said = c.execute("""SELECT l.*, f.x1, f.y1, f.x2, f.y2 FROM labels l JOIN faces f ON f.id=l.face_id
                                WHERE f.photo_id=? AND f.at IS NULL""", (gone,)).fetchall()
            theirs = c.execute("SELECT id, x1, y1, x2, y2 FROM faces WHERE photo_id=? AND at IS NULL",
                               (kept,)).fetchall() if said else []
            for r in said:
                best = max(theirs, key=lambda f: overlap(r, f), default=None)
                if best and overlap(r, best) >= 0.5 and not (r["value"] == 1 and c.execute(
                        "SELECT 1 FROM labels WHERE face_id=? AND value=1", (best["id"],)).fetchone()):
                    c.execute("INSERT OR IGNORE INTO labels VALUES (?,?,?,?,?)",
                              (r["person_id"], best["id"], r["value"], r["source"], r["created_at"]))


def overlap(a, b) -> float:
    """How far two boxes cover the same place, 0 to 1."""
    w, h = min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]), min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])
    if w <= 0 or h <= 0:
        return 0.0
    whole = sum((f["x2"] - f["x1"]) * (f["y2"] - f["y1"]) for f in (a, b))
    return w * h / (whole - w * h)
