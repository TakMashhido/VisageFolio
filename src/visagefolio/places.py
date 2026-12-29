"""Where photos were taken. Positions come from the photos themselves and are turned into names with a list of the
world's towns kept on this computer, so no position is ever sent anywhere."""

from __future__ import annotations

import io
import re
import threading
import unicodedata
import zipfile
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

import numpy as np

from .db import Database
from .stamps import FLAT
from .weights import download

SOURCE = "https://download.geonames.org/export/dump/"          # GeoNames, CC BY 4.0
FILES = ("cities500.zip", "admin1CodesASCII.txt", "countryInfo.txt")
HOUR = 3600.0
# Checked on photos that do carry a position: the nearest one in time was in the same area 99 times in 100.
NEAR, BETWEEN, AREA = 2 * HOUR, 48 * HOUR, 10.0               # seconds, seconds, kilometres
FAR = 50.0                                                     # kilometres from a town before it no longer names a place
CITY = 50_000
AWAY, REST, LEAST = 60.0, 3, 8                                 # a trip: km from home, days without photos, photos
WHERE = """EXISTS (SELECT 1 FROM spots z JOIN places a ON a.id=z.place WHERE z.photo_id=p.id AND {})"""


def km(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance between positions in degrees."""
    a, b = np.radians(a), np.radians(b)
    h = np.sin((a[..., 0] - b[..., 0]) / 2) ** 2 \
        + np.cos(a[..., 0]) * np.cos(b[..., 0]) * np.sin((a[..., 1] - b[..., 1]) / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def plain(name: str) -> str:
    """Names as people write them: Zürich keeps its dots, Balarāmpur loses its line."""
    return unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", name) if c not in "\u0304\u0323\u0307\u0331"))


def folder(models: Path) -> Path:
    return models / "places"


def ensure_places(models: Path, progress: Callable[[str, float], None]) -> None:
    for f in FILES:
        download(SOURCE + f, folder(models) / f, None, progress)


class Atlas:
    """Towns of 500 people or more."""

    def __init__(self, models: Path) -> None:
        d = folder(models)
        region = dict(line.split("\t")[:2] for line in (d / FILES[1]).read_text("utf-8").splitlines() if line)
        country = {x[0]: x[4] for x in (line.split("\t") for line in (d / FILES[2]).read_text("utf-8").splitlines()
                                        if line and not line.startswith("#"))}
        self.rows: list[tuple] = []
        where, people = [], []
        with zipfile.ZipFile(d / FILES[0]) as z, z.open("cities500.txt") as raw:
            for line in io.TextIOWrapper(raw, "utf-8"):
                x = line.rstrip("\n").split("\t")
                if x[7] in ("PPLX", "PPLH", "PPLQ", "PPLW", "PPLCH"):      # parts of a town, and towns that are no more
                    continue
                code = f"{x[8]}.{x[10]}"
                name = plain(x[1])
                also = [a for a in dict.fromkeys([x[2], *x[3].split(",")]) if re.fullmatch(r"[A-Za-z][A-Za-z' -]{3,}", a) and a != name]
                self.rows.append((int(x[0]), name, code, plain(region.get(code, "")), x[8], country.get(x[8], x[8]),
                                  float(x[4]), float(x[5]), "|".join(also)))
                where.append((float(x[4]), float(x[5])))
                people.append(int(x[14] or 0))
        self.where, self.people = np.array(where), np.array(people, float)
        self.by_id = {r[0]: r for r in self.rows}
        self._order = np.argsort(self.where[:, 0])
        self._lat = self.where[self._order, 0]
        self._names = [(r[1].casefold(), n) for n, r in enumerate(self.rows)]

    def name(self, lat: float, lon: float) -> int | None:
        """The town a position belongs to. A large city reaches further than a village on its edge."""
        a, b = np.searchsorted(self._lat, [lat - 0.5, lat + 0.5])
        near = self._order[a:b]
        d = km(self.where[near], np.array([lat, lon]))
        near, d = near[d < FAR], d[d < FAR]
        if not len(near):
            return None
        people = self.people[near]
        reach = np.minimum(3 + 5 * np.sqrt(people / 1e5), 30)
        inside = d < reach
        if (city := inside & (people >= CITY)).any():             # its villages and suburbs are known by its name
            return self.rows[near[city][(d / reach)[city].argmin()]][0]
        return self.rows[near[inside][people[inside].argmax()] if inside.any()
                         else near[(d / reach + (d > 30) * 100).argmin()]][0]    # in the country: the town people would name

    def find(self, text: str, most: int = 8) -> list[tuple]:
        t = text.strip().casefold()
        hits = [n for name, n in self._names if name.startswith(t)] if t else []
        hits += [n for n, r in enumerate(self.rows) if len(t) >= 4 and f"|{r[8]}".casefold().find("|" + t) >= 0]
        hits = list(dict.fromkeys(hits))
        return [self.rows[n] for n in sorted(hits, key=lambda n: -self.people[n])[:most]]


class Places:
    def __init__(self, db: Database, models: Path) -> None:
        self.db, self.models = db, models
        self._atlas: Atlas | None = None
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return all((folder(self.models) / f).exists() for f in FILES)

    def atlas(self) -> Atlas:
        with self._lock:
            if self._atlas is None:
                self._atlas = Atlas(self.models)
            return self._atlas

    def rest(self) -> None:
        self._atlas = None

    # deciding

    def settle(self) -> dict:
        """Give every photo the best position known for it, or none. What the user chose always stays."""
        rows = self.db.all("""SELECT d.photo_id id, d.shot, d.how dated, d.lat, d.lon, s.tag, z.how, z.lat zlat, z.lon zlon, z.place
                              FROM dates d JOIN photos p ON p.id=d.photo_id LEFT JOIN scenes s ON s.photo_id=d.photo_id
                              LEFT JOIN spots z ON z.photo_id=d.photo_id WHERE p.kind='library'""")
        spot: dict[int, tuple[float, float, str]] = {}
        chosen = {r["id"]: r["place"] for r in rows if r["how"] == "you"}
        for r in rows:
            if r["id"] in chosen:
                if r["zlat"] is not None:
                    spot[r["id"]] = r["zlat"], r["zlon"], "you"
            elif r["lat"] is not None:
                spot[r["id"]] = r["lat"], r["lon"], "gps"
        known = {r["id"] for r in rows}
        groups: dict[tuple, list[int]] = defaultdict(list)
        for r in self.db.all("SELECT kind, grp, photo_id FROM twins WHERE kind IN ('copy','low') ORDER BY keep DESC"):
            if r["photo_id"] in known:
                groups[r["kind"], r["grp"]].append(r["photo_id"])
        for _ in range(2):                                     # twice: copies of copies
            for g in groups.values():
                if src := next((spot[i] for i in g if i in spot), None):
                    for i in g:
                        if i not in chosen:
                            spot.setdefault(i, (src[0], src[1], "copy"))
        self._by_time(rows, spot, chosen)

        old = {r["id"]: (r["zlat"], r["zlon"], r["how"], r["place"]) for r in rows if r["how"]}
        new, names = [], {}
        atlas = self.atlas() if self.ready and spot else None
        for i, (lat, lon, how) in spot.items():
            if i in chosen:
                continue
            at = round(lat, 3), round(lon, 3)
            if atlas and at not in names:
                names[at] = atlas.name(lat, lon)
            now = lat, lon, how, names.get(at)
            if old.get(i) != now:
                new.append((i, *now))
        gone = [(i,) for i in old if i not in spot and i not in chosen]
        with self.db.tx() as c:
            c.executemany("DELETE FROM spots WHERE photo_id=?", gone)
            c.executemany("INSERT OR REPLACE INTO spots(photo_id, lat, lon, how, place) VALUES (?,?,?,?,?)", new)
            if atlas:
                self._remember(c, atlas, {n for n in names.values() if n})
        return {"placed": len(spot), **Counter(h for *_, h in spot.values())}

    @staticmethod
    def _remember(c, atlas: Atlas, ids: set[int]) -> None:
        c.executemany("INSERT OR REPLACE INTO places(id, name, region_id, region, country_id, country, lat, lon, also) "
                      "VALUES (?,?,?,?,?,?,?,?,?)", [atlas.by_id[i] for i in ids])

    @staticmethod
    def _by_time(rows: list, spot: dict, chosen: dict) -> None:
        """A phone with no position at 3 o'clock was where it was at 2 and at 4."""
        told = sorted((r["shot"], *spot[r["id"]][:2]) for r in rows
                      if r["shot"] is not None and r["dated"] in ("camera", "printed", "copy") and r["id"] in spot
                      and spot[r["id"]][2] in ("gps", "copy"))
        if not told:
            return
        times = [t[0] for t in told]
        for r in rows:
            t = r["shot"]
            if t is None or r["id"] in spot or r["id"] in chosen or r["tag"] in FLAT:
                continue
            n = bisect_left(times, t)
            sides = [told[k] for k in (n - 1, n) if 0 <= k < len(told)]
            best = min(sides, key=lambda s: abs(s[0] - t))
            agree = len(sides) == 2 and sides[1][0] - sides[0][0] <= BETWEEN \
                and km(np.array(sides[0][1:]), np.array(sides[1][1:])) <= AREA
            if agree or abs(best[0] - t) <= NEAR:
                spot[r["id"]] = best[1], best[2], "near"

    def choose(self, ids: Sequence[int], place: int | None) -> int:
        """The user says where photos were taken, or that it is not known."""
        lat = lon = None
        if place is not None:
            row = self.atlas().by_id.get(place)
            if row is None:
                raise ValueError("That place is not in the list.")
            lat, lon = row[6], row[7]
        with self.db.tx() as c:
            if place is not None:
                self._remember(c, self.atlas(), {place})
            for i in ids:
                c.execute("INSERT OR REPLACE INTO spots(photo_id, lat, lon, how, place) SELECT id, ?, ?, 'you', ? FROM photos WHERE id=?",
                          (lat, lon, place, i))
        return len(ids)

    # reading back

    def of(self, photo_id: int) -> dict | None:
        r = self.db.one("""SELECT a.id, a.name, a.region, a.country, z.how, z.lat, z.lon FROM spots z LEFT JOIN places a ON a.id=z.place
                           WHERE z.photo_id=? AND z.lat IS NOT NULL""", (photo_id,))
        return dict(r) if r else None

    def named(self) -> list[tuple[str, str, str]]:
        """What the library's places are called: (name, key, title), longest first."""
        out: dict[str, tuple[str, str]] = {}
        for r in self.db.all("SELECT DISTINCT a.* FROM places a JOIN spots z ON z.place=a.id"):
            for name in (r["also"] or "").split("|"):
                if len(name) >= 4:
                    out.setdefault(name.casefold(), (str(r["id"]), r["name"]))
        rows = self.db.all("""SELECT a.*, COUNT(*) n FROM places a JOIN spots z ON z.place=a.id GROUP BY a.id ORDER BY n""")
        for r in rows:                                         # the real names win, and of two alike the one with more photos
            out[r["name"].casefold()] = str(r["id"]), r["name"]
        for r in rows:
            if r["region"]:
                out.setdefault(r["region"].casefold(), (r["region_id"], r["region"]))
            out[r["country"].casefold()] = r["country_id"], r["country"]
        return sorted(((k, *v) for k, v in out.items()), key=lambda x: -len(x[0]))

    @staticmethod
    def where(key: str) -> tuple[str, list]:
        """A condition for a town (its number), a region (IN.24) or a country (IN)."""
        if key.isdigit():
            return WHERE.format("a.id=?"), [int(key)]
        return WHERE.format("a.region_id=?" if "." in key else "a.country_id=?"), [key]

    def title(self, key: str) -> str:
        cond, args = self.where(key)
        col = "a.name" if key.isdigit() else "a.region" if "." in key else "a.country"
        cond = cond.split("AND ", 1)[1].rstrip(")")
        return self.db.value(f"SELECT {col} FROM places a WHERE {cond}", args) or key

    def overview(self) -> list[dict]:
        """Towns with photos, most photos first."""
        rows = self.db.all("""SELECT a.id, a.name, a.region_id, a.region, a.country_id, a.country, a.lat, a.lon, COUNT(*) n
                              FROM spots z CROSS JOIN places a ON a.id=z.place CROSS JOIN photos p ON p.id=z.photo_id
                              WHERE p.kind='library' AND p.status='ok' GROUP BY a.id ORDER BY n DESC""")
        covers: dict[int, list[int]] = {}
        for r in self.db.all("""SELECT place, id FROM (SELECT z.place, p.id, ROW_NUMBER() OVER (PARTITION BY z.place
                                  ORDER BY COALESCE(0.7*s.look + 0.3*s.sharp, 0) DESC, p.id) n FROM spots z
                                CROSS JOIN photos p ON p.id=z.photo_id LEFT JOIN scenes s ON s.photo_id=p.id
                                WHERE p.kind='library' AND p.status='ok' AND z.place IS NOT NULL) WHERE n<=12"""):
            covers.setdefault(r["place"], []).append(r["id"])
        return [{"key": str(r["id"]), "name": r["name"], "region": r["region"], "region_key": r["region_id"],
                 "country": r["country"], "country_key": r["country_id"], "lat": r["lat"], "lon": r["lon"], "count": r["n"], "covers": covers.get(r["id"], [])}
                for r in rows]

    def trips(self) -> list[dict]:
        """Days in a row spent away from wherever home was at the time."""
        days: dict[int, list] = defaultdict(list)
        for r in self.db.all("""SELECT p.id, p.taken_at t, z.lat, z.lon, a.name, COALESCE(0.7*s.look + 0.3*s.sharp, 0) nice FROM spots z
                                JOIN photos p ON p.id=z.photo_id JOIN places a ON a.id=z.place LEFT JOIN scenes s ON s.photo_id=p.id
                                WHERE p.kind='library' AND p.status='ok' AND p.taken_at IS NOT NULL AND p.taken_how IN ('camera','printed','copy')
                                AND z.lat IS NOT NULL AND NOT EXISTS (SELECT 1 FROM twins w WHERE w.photo_id=p.id AND w.keep=0
                                                                      AND w.kind IN ('copy','low'))"""):
            days[datetime.fromtimestamp(r["t"]).toordinal()].append(r)
        order = sorted(days)
        middle = {d: np.median([(r["lat"], r["lon"]) for r in days[d]], axis=0) for d in order}
        away = []
        for d in order:
            around = np.array([middle[x] for x in order if abs(x - d) <= 60])
            # Home is the spot with the most other days close by.
            close = np.array([(km(around, a) < AWAY).sum() for a in around])
            if km(around[close.argmax()], middle[d]) >= AWAY and close.max() > 2 * (km(around, middle[d]) < AWAY).sum():
                away.append(d)
        runs: list[list[int]] = []
        for d in away:
            if runs and d - runs[-1][-1] <= REST:
                runs[-1].append(d)
            else:
                runs.append([d])
        out = []
        for run in runs:
            photos = [r for d in run for r in days[d]]
            if len(photos) < LEAST:
                continue
            towns = [t for t, n in Counter(r["name"] for r in photos).most_common(2) if n >= len(photos) * 0.2]
            out.append({"name": " and ".join(towns or [photos[0]["name"]]), "start": min(r["t"] for r in photos),
                        "end": max(r["t"] for r in photos), "count": self.db.value("""SELECT COUNT(*) FROM photos WHERE kind='library' AND status='ok'
                                                               AND taken_at>=? AND taken_at<=?""", (min(r["t"] for r in photos), max(r["t"] for r in photos))),
                        "covers": [r["id"] for r in sorted(photos, key=lambda r: -r["nice"])[:12]]})
        return out[::-1]
