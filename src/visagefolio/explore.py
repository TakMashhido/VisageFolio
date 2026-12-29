"""Search, filters, collections, albums and memories: every way of looking at the library."""

from __future__ import annotations

import re
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from .db import Database
from .learning import clean_name
from .places import Places
from .scenes import COLLECTIONS, NOT_MEMORIES, Scenes
from .words import Words

MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december")
FILLER = {"a", "an", "the", "of", "in", "on", "at", "to", "with", "and", "from", "by", "for", "my", "our", "me", "all",
          "photo", "photos", "picture", "pictures", "pic", "pics", "image", "images", "show", "find", "during", "taken"}
# Reads the person's matches once. Asking photo by photo takes minutes on a large library.
MATCHED = """p.id IN (SELECT f.photo_id FROM matches m CROSS JOIN faces f ON f.id=m.face_id
             WHERE m.person_id=? AND m.state=?)"""


@dataclass
class Query:
    people: list[int] = field(default_factory=list)
    any_of: bool = False                  # any of the people, rather than all of them together
    state: str | None = None              # match | unsure | unnamed | error | trash | hidden
    company: str | None = None            # alone | together
    year: int | None = None
    month: int | None = None
    tag: str | None = None
    album: int | None = None
    fav: bool = False
    media: str | None = None              # photo | video
    pile: str | None = None               # blurry | large | tiny: things worth a look when tidying up
    inside: bool = False                  # only photos whose own text holds the words
    place: str | None = None              # a town, a region or a country
    text: str = ""
    sort: str = ""                        # new | old | best | match | long
    start: float | None = None
    end: float | None = None


FLAT = (*NOT_MEMORIES, "Drawings and art")      # smooth on purpose, so never called blurry
BLURRY = 0.40                             # sharpness below which nothing in the picture has a clean edge
LARGE = 20_000_000                        # bytes


def span(year: int, month: int | None = None) -> tuple[float, float]:
    first = datetime(year, month or 1, 1)
    last = datetime(year + (month in (None, 12)), 1 if month in (None, 12) else month + 1, 1)
    return first.timestamp(), last.timestamp()


class Explorer:
    def __init__(self, db: Database, scenes: Scenes, words: Words | None = None, places: Places | None = None) -> None:
        self.db, self.scenes, self.words, self.places = db, scenes, words, places
        self._found: OrderedDict[tuple, tuple[list[int], bool, int]] = OrderedDict()
        self._lock = threading.Lock()

    # understanding what was typed

    def understand(self, raw: str, now: datetime | None = None) -> tuple[Query, dict]:
        """Pull people, dates and favourites out of plain words. What is left describes the picture itself."""
        now = now or datetime.now()
        q, rest = Query(), f" {raw.strip()} "
        said: dict = {"people": [], "when": None, "place": None, "fav": False, "text": ""}

        def take(pattern: str) -> re.Match | None:
            nonlocal rest
            m = re.search(rf"(?<!\w)(?:{pattern})(?!\w)", rest, re.IGNORECASE)
            if m:
                rest = f"{rest[:m.start()]} {rest[m.end():]}"
            return m

        people = self.db.all("SELECT id, name FROM people")
        first = Counter(p["name"].split()[0].casefold() for p in people)
        for p in sorted(people, key=lambda p: -len(p["name"])):
            short = p["name"].split()[0]
            hit = take(re.escape(p["name"]) + r"(?:'s|’s)?")
            if not hit and len(short) >= 3 and first[short.casefold()] == 1:
                hit = take(re.escape(short) + r"(?:'s|’s)?")
            if hit:
                q.people.append(p["id"])
                said["people"].append({"id": p["id"], "name": p["name"]})
        for name, key, title in self.places.named() if self.places else ():
            if take(rf"(?:(?:in|at|near|from|around)\s+)?{re.escape(name)}"):
                q.place, said["place"] = key, {"key": key, "name": title}
                break
        if take(r"favou?rites?"):
            q.fav = said["fav"] = True
        today = datetime(now.year, now.month, now.day)
        relative = {
            "today": (today, today + timedelta(1)), "yesterday": (today - timedelta(1), today),
            "this week": (today - timedelta(today.weekday()), today + timedelta(1)),
            "last week": (today - timedelta(today.weekday() + 7), today - timedelta(today.weekday())),
        }
        for words, (a, b) in relative.items():
            if take(words):
                q.start, q.end, said["when"] = a.timestamp(), b.timestamp(), words
        if take("this month"):
            q.year, q.month = now.year, now.month
        elif take("last month"):
            q.year, q.month = (now.year, now.month - 1) if now.month > 1 else (now.year - 1, 12)
        elif take("this year"):
            q.year = now.year
        elif take("last year"):
            q.year = now.year - 1
        else:
            if m := take(r"(?:19|20)\d\d"):
                q.year = int(m[0])
            # "may" and "march" are ordinary words too, so they count only next to a year or after "in".
            names = "|".join(MONTHS if q.year else (x for x in MONTHS if x not in ("may", "march")))
            if m := take(names) or take(r"in (?:may|march)"):
                q.month = MONTHS.index(m[0].split()[-1].lower()) + 1
        if q.year or q.month:
            said["when"] = " ".join(x for x in ((MONTHS[q.month - 1].title() if q.month else ""), str(q.year or "")) if x)
        words = rest.split()
        while words and words[0].lower().strip(",.") in FILLER:
            words.pop(0)
        while words and words[-1].lower().strip(",.") in FILLER:
            words.pop()
        q.text = said["text"] = " ".join(words).strip(" ,.")
        return q, said

    # filtering

    @staticmethod
    def _where(q: Query) -> tuple[str, list]:
        where, args = ["p.kind='library'", "p.status=?"], [q.state if q.state in ("error", "trash", "hidden") else "tiny" if q.pile == "tiny" else "ok"]
        if q.people:
            state = q.state if q.state in ("match", "unsure") else "match"
            where.append("(" + (" OR " if q.any_of else " AND ").join([MATCHED] * len(q.people)) + ")")
            for p in q.people:
                args += [p, state]
        elif q.state == "unnamed":
            where.append("""EXISTS (SELECT 1 FROM faces f WHERE f.photo_id=p.id AND NOT EXISTS
                            (SELECT 1 FROM matches m WHERE m.face_id=f.id AND m.state='match'))""")
        if q.company:
            where.append(f"(SELECT COUNT(*) FROM faces f WHERE f.photo_id=p.id) {'=1' if q.company == 'alone' else '>1'}")
        if q.year:
            a, b = span(q.year, q.month)
            where.append("p.taken_at>=? AND p.taken_at<?")
            args += [a, b]
        elif q.month:
            where.append("CAST(strftime('%m', p.taken_at, 'unixepoch', 'localtime') AS INTEGER)=?")
            args.append(q.month)
        if q.start is not None:
            where.append("p.taken_at>=? AND p.taken_at<?")
            args += [q.start, q.end]
        if q.place:
            cond, found = Places.where(q.place)
            where.append(cond)
            args += found
        if q.tag:
            where.append("EXISTS (SELECT 1 FROM scenes s WHERE s.photo_id=p.id AND s.tag=?)")
            args.append(q.tag)
        if q.album:
            where.append("EXISTS (SELECT 1 FROM album_photos a WHERE a.photo_id=p.id AND a.album_id=?)")
            args.append(q.album)
        if q.media:
            where.append(f"p.duration IS {'NOT ' if q.media == 'video' else ''}NULL")
        if q.pile == "blurry":
            marks = ",".join("?" * len(FLAT))
            where.append(f"""p.duration IS NULL AND EXISTS (SELECT 1 FROM scenes s WHERE s.photo_id=p.id AND s.sharp<?
                             AND COALESCE(s.tag,'') NOT IN ({marks}))""")
            args += [BLURRY, *FLAT]
        elif q.pile == "large":
            where.append("p.size>=?")
            args.append(LARGE)
        if q.fav:
            where.append("EXISTS (SELECT 1 FROM favourites v WHERE v.photo_id=p.id)")
        return " AND ".join(where), args

    def find(self, q: Query, offset: int, limit: int) -> dict:
        cond, args = self._where(q)
        if q.text:
            ids, close, inside = self._ranked(q, cond, args)
            return {"total": len(ids), "close": close, "inside": inside, "items": self.items(ids[offset:offset + limit])}
        order = "p.duration DESC, p.id" if q.sort == "long" else {"blurry": "(SELECT s.sharp FROM scenes s WHERE s.photo_id=p.id), p.id", "large": "p.size DESC, p.id"}.get(
            q.pile or "") or {"old": "p.taken_at IS NULL, p.taken_at, p.id",
                 "best": """(SELECT 0.7*s.look + 0.3*s.sharp FROM scenes s WHERE s.photo_id=p.id) DESC,
                            p.taken_at DESC, p.id DESC"""}.get(q.sort, "p.taken_at DESC, p.id DESC")
        if q.state in ("trash", "hidden"):
            order = "p.binned_at DESC, p.id"
        ids = [r[0] for r in self.db.all(f"SELECT p.id FROM photos p WHERE {cond} ORDER BY {order} LIMIT ? OFFSET ?",
                                         [*args, limit, offset])]
        return {"total": self.db.value(f"SELECT COUNT(*) FROM photos p WHERE {cond}", args), "items": self.items(ids)}

    def every(self, q: Query) -> dict:
        """All photos that fit, for acting on the lot. Only ids, so tens of thousands are no trouble."""
        cond, args = self._where(q)
        fits = set(self._ranked(q, cond, args)[0]) if q.text else None
        rows = [r for r in self.db.all(f"SELECT p.id, p.duration, p.size FROM photos p WHERE {cond} ORDER BY p.taken_at DESC, p.id DESC", args)
                if fits is None or r["id"] in fits]
        return {"ids": [r["id"] for r in rows], "videos": sum(r["duration"] is not None for r in rows), "bytes": sum(r["size"] for r in rows)}

    def timeline(self, q: Query) -> list[tuple[str | None, int]]:
        """How many photos each day holds, in the order the grid shows them. Photos with no date come last."""
        cond, args = self._where(q)
        day = "date(p.taken_at, 'unixepoch', 'localtime')"
        if q.text:
            ids = set(self._ranked(q, cond, args)[0])
            tally = Counter(r[1] for r in self.db.all(f"SELECT p.id, {day} FROM photos p WHERE {cond}", args) if r[0] in ids)
            rows = list(tally.items())
        else:
            rows = [tuple(r) for r in self.db.all(f"SELECT {day} d, COUNT(*) FROM photos p WHERE {cond} GROUP BY d", args)]
        dated = sorted((r for r in rows if r[0]), reverse=q.sort != "old")
        return dated + [r for r in rows if not r[0]]

    def _ranked(self, q: Query, cond: str, args: list) -> tuple[list[int], bool, int]:
        """Photo ids for the words typed, whether any really fit, and how many have those words written in them."""
        named = self.db.all(f"SELECT p.id, p.taken_at t FROM photos p WHERE {cond}", args)
        when = {r["id"]: r["t"] or 0 for r in named}
        done = self.scenes.progress()["done"] if self.scenes.ready else 0
        read = self.db.value("SELECT COUNT(*) FROM words") if self.words else 0
        key = (q.text.casefold(), cond, tuple(args), hash(frozenset(when)), done, q.sort, q.inside, read)
        with self._lock:
            if key in self._found:
                self._found.move_to_end(key)
                return self._found[key]
        like = q.text.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")
        by_name = [r[0] for r in self.db.all(
            f"SELECT p.id FROM photos p WHERE {cond} AND p.path LIKE ? ESCAPE '\\' ORDER BY p.taken_at DESC LIMIT 1000",
            [*args, f"%{like}%"])] if len(q.text) >= 3 else []
        by_name = [i for i in by_name if q.text.casefold() in self._name(i)]
        exact, loose = self.words.search(q.text) if read else ([], [])
        exact, loose = [i for i in exact if i in when], [i for i in loose if i in when]
        written = len(exact) + len(loose)
        if q.inside:
            ids, close = [*exact, *loose], True
        else:
            shown, close = self.scenes.search(q.text, set(when)) if done else ([], False)
            shown = shown if close or not (by_name or written) else []
            # A phrase or a number is usually something written down. A single word usually says what a photo shows.
            quoted = len(q.text.split()) > 1 or any(c.isdigit() for c in q.text)
            ids = list(dict.fromkeys([*by_name, *exact, *shown, *loose] if quoted else [*by_name, *shown, *exact, *loose]))
            close = close or bool(by_name or written)
        if q.sort in ("new", "old"):
            ids.sort(key=lambda i: (when[i] == 0, -when[i] if q.sort == "new" else when[i]))      # undated ones last
        with self._lock:
            self._found[key] = ids, close, written
            while len(self._found) > 24:
                self._found.popitem(last=False)
            return self._found[key]

    def _name(self, photo_id: int) -> str:
        return Path(self.db.value("SELECT path FROM photos WHERE id=?", (photo_id,))).name.casefold()

    def items(self, ids: Sequence[int]) -> list[dict]:
        """Grid entries, in the order given."""
        got: dict[int, dict] = {}
        for s in range(0, len(ids), 900):
            part = ids[s:s + 900]
            for r in self.db.all(
                    f"""SELECT p.id, p.path, p.width w, p.height h, p.taken_at t, p.error, p.duration d, p.size s,
                               EXISTS (SELECT 1 FROM favourites v WHERE v.photo_id=p.id) fav
                        FROM photos p WHERE p.id IN ({','.join('?' * len(part))})""", part):
                got[r["id"]] = {"id": r["id"], "name": Path(r["path"]).name, "w": r["w"], "h": r["h"], "t": r["t"],
                                "error": r["error"], "fav": bool(r["fav"]), "d": r["d"], "s": r["s"]}
        return [got[i] for i in ids if i in got]

    # overviews

    def facets(self) -> dict:
        years = [{"year": int(r[0]), "count": r[1]} for r in self.db.all(
            """SELECT strftime('%Y', taken_at, 'unixepoch', 'localtime') y, COUNT(*) FROM photos
               WHERE kind='library' AND status='ok' AND taken_at IS NOT NULL GROUP BY y ORDER BY y DESC""") if r[0]]
        counts = {r[0]: r[1] for r in self.db.all(
            """SELECT s.tag, COUNT(*) FROM scenes s CROSS JOIN photos p ON p.id=s.photo_id
               WHERE p.kind='library' AND p.status='ok' AND s.tag IS NOT NULL GROUP BY s.tag""")}
        covers: dict[str, list[int]] = {}
        for r in self.db.all(
                """SELECT tag, id FROM (SELECT s.tag, p.id, ROW_NUMBER() OVER (PARTITION BY s.tag
                     ORDER BY 0.7*s.look + 0.3*s.sharp DESC, p.id) n FROM scenes s CROSS JOIN photos p ON p.id=s.photo_id
                   WHERE p.kind='library' AND p.status='ok' AND s.tag IS NOT NULL) WHERE n<=12"""):
            covers.setdefault(r["tag"], []).append(r["id"])
        tags = [{"name": k, "count": counts[k], "covers": self._distinct(covers[k], 4)} for k in COLLECTIONS if k in counts]
        kinds = self.db.one("""SELECT COUNT(duration) videos, COALESCE(SUM(size),0) bytes FROM photos
                               WHERE kind='library' AND status='ok' AND duration IS NOT NULL""")
        places = [{**p, "covers": self._distinct(p["covers"], 4)} for p in self.places.overview()] if self.places else []
        return {"places": places, "videos": {"count": kinds["videos"], "bytes": kinds["bytes"], "covers": [r[0] for r in self.db.all(
                    """SELECT id FROM photos WHERE kind='library' AND status='ok' AND duration IS NOT NULL
                       ORDER BY taken_at DESC LIMIT 4""")] if kinds["videos"] else []},
                "years": years, "tags": sorted(tags, key=lambda t: -t["count"]),
                "favourites": self.db.value("""SELECT COUNT(*) FROM favourites v JOIN photos p ON p.id=v.photo_id
                                               WHERE p.status='ok'""")}

    def _distinct(self, ids: Iterable[int], most: int) -> list[int]:
        """Drop repeats of the same picture."""
        ids = list(ids)
        prints, seen, out = self.scenes.prints(ids), set(), []
        for i in ids:
            p = prints.get(i, i)
            if p not in seen:
                seen.add(p)
                out.append(i)
        return out[:most]

    def _best_between(self, a: float, b: float, most: int) -> list[int]:
        marks = ",".join("?" * len(NOT_MEMORIES))
        return self._distinct((r[0] for r in self.db.all(
            f"""SELECT p.id FROM photos p LEFT JOIN scenes s ON s.photo_id=p.id
                WHERE p.kind='library' AND p.status='ok' AND p.taken_at>=? AND p.taken_at<?
                  AND COALESCE(s.tag,'') NOT IN ({marks})
                ORDER BY EXISTS (SELECT 1 FROM faces f CROSS JOIN matches m ON m.face_id=f.id
                                 WHERE f.photo_id=p.id AND m.state='match')*0.35
                         + COALESCE(0.7*s.look + 0.3*s.sharp, 0) DESC LIMIT ?""", [a, b, *NOT_MEMORIES, most * 6])), most)

    def home(self, now: datetime | None = None) -> dict:
        now = now or datetime.now()
        today = datetime(now.year, now.month, now.day)
        oldest = self.db.value("SELECT MIN(taken_at) FROM photos WHERE kind='library' AND status='ok'")
        memories = []
        for year in range(now.year - 1, datetime.fromtimestamp(oldest).year - 1 if oldest else now.year, -1):
            try:
                day = today.replace(year=year)
            except ValueError:                           # 29 February
                continue
            ids, exact = self._best_between(day.timestamp(), (day + timedelta(1)).timestamp(), 12), True
            if len(ids) < 3:
                ids, exact = self._best_between((day - timedelta(3)).timestamp(), (day + timedelta(4)).timestamp(), 12), False
            if ids:
                memories.append({"year": year, "ago": now.year - year, "exact": exact, "items": self.items(ids)})
        newest = self.db.value("SELECT MAX(taken_at) FROM photos WHERE kind='library' AND status='ok' AND taken_at<=?",
                               (time.time() + 86400,))
        recent = self._best_between(newest - 60 * 86400, newest + 1, 12) if newest else []
        return {"memories": memories[:6], "recent": self.items(recent), "search": self.scenes.progress()}

    def story(self, pid: int) -> dict:
        """One person across the years."""
        theirs = f"FROM photos p WHERE p.kind='library' AND p.status='ok' AND {MATCHED.replace('m.state=?', "m.state='match'")}"
        months = [{"month": r[0], "count": r[1]} for r in self.db.all(
            f"""SELECT strftime('%Y-%m', p.taken_at, 'unixepoch', 'localtime') m, COUNT(*) {theirs}
                AND p.taken_at IS NOT NULL GROUP BY m ORDER BY m""", (pid,))]
        skip = ",".join("?" * len(NOT_MEMORIES))
        real = f"""{theirs} AND NOT EXISTS (SELECT 1 FROM scenes s WHERE s.photo_id=p.id AND s.tag IN ({skip}))"""
        ids = {k: [r[0] for r in self.db.all(f"SELECT p.id {real} ORDER BY {o} LIMIT {n}", (pid, *NOT_MEMORIES))] for k, o, n in (
            ("first", "p.taken_at IS NULL, p.taken_at, p.id", 1), ("latest", "p.taken_at DESC, p.id DESC", 1),
            ("best", "(SELECT 0.7*s.look + 0.3*s.sharp FROM scenes s WHERE s.photo_id=p.id) DESC, p.id", 60))}
        together = [dict(r) for r in self.db.all(
            """SELECT pe.id, pe.name, COUNT(DISTINCT f2.photo_id) count FROM matches m
               JOIN faces f ON f.id=m.face_id JOIN faces f2 ON f2.photo_id=f.photo_id
               JOIN matches m2 ON m2.face_id=f2.id AND m2.state='match' AND m2.person_id<>m.person_id
               JOIN people pe ON pe.id=m2.person_id JOIN photos p ON p.id=f.photo_id
               WHERE m.person_id=? AND m.state='match' AND p.status='ok' AND p.kind='library'
               GROUP BY pe.id ORDER BY count DESC LIMIT 8""", (pid,))]
        places = [{"name": r[0], "count": r[1]} for r in self.db.all(
            f"""SELECT s.tag, COUNT(*) FROM scenes s WHERE s.tag IS NOT NULL AND s.photo_id IN (SELECT p.id {theirs})
                GROUP BY s.tag ORDER BY 2 DESC LIMIT 8""", (pid,))]
        alone = self.db.value(f"""SELECT COUNT(*) {theirs} AND (SELECT COUNT(*) FROM faces f WHERE f.photo_id=p.id)=1""", (pid,))
        return {"months": months, "first": self.items(ids["first"]), "latest": self.items(ids["latest"]),
                "best": self.items(self._distinct(ids["best"], 12)), "together": together, "places": places,
                "alone": alone, "total": sum(m["count"] for m in months)}

    # favourites and albums

    def favourite(self, ids: Sequence[int], on: bool) -> None:
        with self.db.tx() as c:
            if on:
                c.executemany("""INSERT OR IGNORE INTO favourites SELECT id, ? FROM photos WHERE id=?""",
                              [(time.time(), i) for i in ids])
            else:
                c.executemany("DELETE FROM favourites WHERE photo_id=?", [(i,) for i in ids])

    def albums(self) -> list[dict]:
        out = []
        for a in self.db.all("SELECT * FROM albums ORDER BY name COLLATE NOCASE"):
            rows = self.db.all("""SELECT p.id, p.duration FROM album_photos a JOIN photos p ON p.id=a.photo_id
                                  WHERE a.album_id=? AND p.status='ok' ORDER BY a.added_at DESC, p.id DESC""", (a["id"],))
            ids = [r["id"] for r in rows]
            covers = [a["cover"]] if a["cover"] in ids else ids[:4]
            out.append({"id": a["id"], "name": a["name"], "kind": a["kind"], "count": len(ids),
                        "videos": sum(r["duration"] is not None for r in rows), "covers": covers})
        return out

    def album(self, name: str, kind: str | None = None, new: bool = False) -> int:
        """The album with this name, made if it does not exist. With `new` it must not exist yet."""
        name = clean_name(name)
        got = self.db.value("SELECT id FROM albums WHERE name=?", (name,))
        if got and new:
            raise ValueError(f"There is already an album called “{name}”.")
        return got or self.db.run("INSERT INTO albums(name, created_at, kind) VALUES (?,?,?)", (name, time.time(), kind or "all"))

    def fill(self, album: int, ids: Sequence[int]) -> dict:
        """Add photos to an album. One for photos only leaves videos out, and the other way round."""
        kind = self.db.value("SELECT kind FROM albums WHERE id=?", (album,))
        if not kind:
            raise KeyError(album)
        fits = {"photo": " AND duration IS NULL", "video": " AND duration IS NOT NULL"}.get(kind, "")
        with self.db.tx() as c:
            before = c.total_changes
            c.executemany(f"INSERT OR IGNORE INTO album_photos SELECT ?, id, ? FROM photos WHERE id=?{fits}",
                          [(album, time.time(), i) for i in ids])
            added = c.total_changes - before
        wrong = 0 if kind == "all" else sum(
            (self.db.value("SELECT duration FROM photos WHERE id=?", (i,)) is None) != (kind == "photo") for i in ids)
        return {"added": added, "skipped": wrong, "kind": kind}
