"""When each photo was really taken. A file's own time is often just the day it was copied, so it is believed
only when nothing better is known and it does not fall in the middle of a large copy."""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
from PIL import Image

from .db import Database
from .library import Cancelled, is_video
from .stamps import FLAT, beside, in_file, in_name, position, printed, sound

Progress = Callable[[str, float], None]
CERTAIN = ("camera", "printed", "copy")                       # good enough to date a look-alike from
ALIKE = 0.97                # photos this similar were taken on the same day 99 times in 100
BUSY, WINDOW = 60, 300.0    # this many files written within this many seconds of one another were copied


class Dates:
    def __init__(self, db: Database, alike: Callable[[list[int], list[int]], tuple[np.ndarray, np.ndarray]]) -> None:
        self.db, self.alike = db, alike

    def waiting(self) -> int:
        return self.db.value("""SELECT COUNT(*) FROM photos p WHERE p.kind='library' AND p.status='ok'
                                AND NOT EXISTS (SELECT 1 FROM dates d WHERE d.photo_id=p.id)""")

    def refresh(self, progress: Progress, stopped: Callable[[], bool]) -> dict:
        self._read(progress, stopped)
        progress("Working out when photos were taken", 0.95)
        return self.settle()

    def _read(self, progress: Progress, stopped: Callable[[], bool]) -> None:
        """Look inside every file that has not been looked at yet."""
        todo = self.db.all("""SELECT p.id, p.path FROM photos p WHERE p.kind='library' AND p.status='ok'
                              AND NOT EXISTS (SELECT 1 FROM dates d WHERE d.photo_id=p.id) ORDER BY p.path""")
        listed: dict[str, set[str]] = {}

        def look(r) -> tuple[int, float | None, str | None, float | None, float | None]:
            p = Path(r["path"])
            folder = str(p.parent)
            if folder not in listed:
                try:
                    listed[folder] = {n for n in os.listdir(folder) if n.endswith(".json")}
                except OSError:
                    listed[folder] = set()
            t = here = None
            try:
                if is_video(p):
                    from .video import Clip

                    with Clip(p) as clip:
                        t, here = sound(clip.taken_at), clip.position
                else:
                    with Image.open(p) as img:
                        t, here = in_file(img), position(img)
            except Exception:  # noqa: BLE001 - one odd file must never stop the rest
                t = here = None
            noted = beside(p, listed[folder])
            t, here = t or noted[0], here or noted[1] or (None, None)
            return r["id"], t, "camera" if t else None, *here

        done, rest = 0, iter(todo)
        with ThreadPoolExecutor(6, thread_name_prefix="dates") as pool:
            while part := list(islice(rest, 500)):
                if stopped():
                    raise Cancelled
                got = list(pool.map(look, part))
                with self.db.tx() as c:
                    c.executemany("INSERT OR REPLACE INTO dates(photo_id, shot, how, lat, lon) VALUES (?,?,?,?,?)", got)
                done += len(part)
                progress(f"Reading dates and places: {done:,} of {len(todo):,}", 0.9 * done / len(todo))

    # deciding

    def _printed(self) -> list[tuple]:
        rows = self.db.all("""SELECT d.photo_id, w.text, s.tag FROM dates d JOIN words w ON w.photo_id=d.photo_id
                              LEFT JOIN scenes s ON s.photo_id=d.photo_id
                              WHERE (d.shot IS NULL OR d.how='alike') AND w.text<>''""")
        return [(t, "printed", r["photo_id"]) for r in rows if (t := printed(r["text"], r["tag"]))]

    def _from_copies(self) -> list[tuple]:
        """The same picture was taken at the same moment, whichever file still says when."""
        groups: dict[tuple, list] = defaultdict(list)
        for r in self.db.all("""SELECT t.kind, t.grp, t.keep, d.photo_id, d.shot, d.how FROM twins t
                                JOIN dates d ON d.photo_id=t.photo_id WHERE t.kind IN ('copy','low')"""):
            groups[r["kind"], r["grp"]].append(r)
        out = []
        for g in groups.values():
            known = [r for r in g if r["how"] in CERTAIN]
            if known:
                best = min(known, key=lambda r: (CERTAIN.index(r["how"]), -r["keep"], r["shot"]))
                out += [(best["shot"], "copy", r["photo_id"]) for r in g if r["how"] not in CERTAIN]
        return out

    def _from_look_alikes(self) -> list[tuple]:
        """Two photos of one moment, where only one still has its date."""
        marks = ",".join("?" * len(FLAT))
        rows = self.db.all(f"""SELECT d.photo_id, d.shot, d.how FROM dates d JOIN photos p ON p.id=d.photo_id
                               JOIN scenes s ON s.photo_id=p.id WHERE p.status='ok' AND p.kind='library'
                               AND COALESCE(s.tag,'') NOT IN ({marks})""", FLAT)
        sure = {r["photo_id"]: r["shot"] for r in rows if r["how"] in CERTAIN}
        open_ = [r["photo_id"] for r in rows if r["shot"] is None]
        if not sure or not open_:
            return []
        who, close = self.alike(open_, list(sure))
        return [(sure[int(w)], "alike", i) for i, w, c in zip(open_, who, close, strict=True) if c >= ALIKE]

    def settle(self) -> dict:
        """Give every photo the best date known for it, or none."""
        for find in (self._printed, self._from_copies, self._from_copies, self._from_look_alikes):     # twice: copies of copies
            with self.db.tx() as c:
                c.executemany("UPDATE dates SET shot=?, how=? WHERE photo_id=?", find())
        rows = self.db.all("""SELECT p.id, p.path, p.mtime, p.taken_at, p.taken_how, p.duration, p.status, d.shot, d.how FROM photos p
                              LEFT JOIN dates d ON d.photo_id=p.id WHERE p.kind='library'""")
        named = {r["id"]: in_name(Path(r["path"]).name) for r in rows if r["shot"] is None}
        # Files written close together were copied, unless their own dates say they were taken then.
        wrote = np.sort([r["mtime"] for r in rows if r["shot"] is None or abs(r["shot"] - r["mtime"]) > 86400]
                        + [t for t in named.values() if t])
        spread = np.searchsorted(wrote, wrote + WINDOW, "right") - np.searchsorted(wrote, wrote - WINDOW, "left")
        copied = set(wrote[spread >= BUSY * 2].tolist())       # a name and a time that agree count twice
        new, tally = [], defaultdict(int)
        for r in rows:
            t, how = r["shot"], r["how"]
            if t is None:
                n = named[r["id"]]
                # A name that only repeats the file's time adds nothing. One that is older was there first.
                t, how = (n, "name") if n and n < r["mtime"] - 86400 else (r["mtime"], "file")
                if t in copied or not sound(t):
                    t, how = None, None
            if r["status"] == "ok":
                tally[how or "unknown"] += 1
            if how != r["taken_how"] or t != r["taken_at"]:
                new.append((t, how, r["id"]))
        with self.db.tx() as c:
            c.executemany("UPDATE photos SET taken_at=?, taken_how=? WHERE id=?", new)
        return {"changed": len(new), **tally}
