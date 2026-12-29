"""SQLite storage. One connection per thread; writers are serialised by a process-wide lock."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from .config import EMB_DIM, TINY

log = logging.getLogger("visagefolio.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS folders (
  id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, added_at REAL NOT NULL, scanned_at REAL);
CREATE TABLE IF NOT EXISTS photos (
  id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE,
  kind TEXT NOT NULL DEFAULT 'library',          -- library | reference
  size INTEGER NOT NULL, mtime REAL NOT NULL, width INTEGER, height INTEGER, taken_at REAL,
  status TEXT NOT NULL DEFAULT 'ok',             -- ok | tiny | error | missing | aside | trash | hidden (removed from the app only)
                                                 -- | vault (waiting to be locked away)
  error TEXT, indexed_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS photos_time ON photos(kind, status, taken_at DESC);
CREATE TABLE IF NOT EXISTS faces (
  id INTEGER PRIMARY KEY, photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
  x1 REAL, y1 REAL, x2 REAL, y2 REAL,            -- fractions of the upright photo
  score REAL, quality REAL, yaw REAL, brightness REAL,
  emb BLOB NOT NULL, cluster INTEGER);
CREATE INDEX IF NOT EXISTS faces_photo ON faces(photo_id);
CREATE INDEX IF NOT EXISTS faces_cluster ON faces(cluster);
CREATE TABLE IF NOT EXISTS renewed (               -- descriptions by a new face model, until there is one for every face
  face_id INTEGER PRIMARY KEY REFERENCES faces(id) ON DELETE CASCADE, emb BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS crops (
  face_id INTEGER PRIMARY KEY REFERENCES faces(id) ON DELETE CASCADE, jpg BLOB NOT NULL, aug BLOB);
CREATE TABLE IF NOT EXISTS people (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE, created_at REAL NOT NULL,
  strictness REAL NOT NULL DEFAULT 0);           -- added to the filing threshold, in logits
CREATE TABLE IF NOT EXISTS labels (
  person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
  face_id INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
  value INTEGER NOT NULL,                        -- 1 is this person, 0 is not, -1 asked but unsure
  source TEXT NOT NULL,                          -- reference | review | group
  created_at REAL NOT NULL, PRIMARY KEY (person_id, face_id));
CREATE INDEX IF NOT EXISTS labels_face ON labels(face_id);
CREATE TABLE IF NOT EXISTS heads (
  id INTEGER PRIMARY KEY, person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
  version INTEGER NOT NULL, created_at REAL NOT NULL, file TEXT NOT NULL,
  auto REAL NOT NULL, review REAL NOT NULL, metrics TEXT NOT NULL, labels_used INTEGER NOT NULL,
  UNIQUE (person_id, version));
CREATE TABLE IF NOT EXISTS matches (
  person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
  face_id INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
  logit REAL NOT NULL, conf REAL NOT NULL,
  state TEXT NOT NULL,                           -- match | unsure | repeat (a doubt in a photo already matched)
  PRIMARY KEY (person_id, face_id));
CREATE INDEX IF NOT EXISTS matches_state ON matches(person_id, state, conf DESC);
CREATE INDEX IF NOT EXISTS matches_face ON matches(face_id);
CREATE TABLE IF NOT EXISTS batches (
  id INTEGER PRIMARY KEY, created_at REAL NOT NULL, mode TEXT NOT NULL, dest TEXT NOT NULL,
  people TEXT NOT NULL, undone_at REAL);
CREATE TABLE IF NOT EXISTS moves (
  id INTEGER PRIMARY KEY, batch_id INTEGER NOT NULL REFERENCES batches(id) ON DELETE CASCADE,
  photo_id INTEGER, action TEXT NOT NULL,        -- move | copy
  src TEXT NOT NULL, dst TEXT NOT NULL, size INTEGER NOT NULL, mtime REAL NOT NULL,
  state TEXT NOT NULL, error TEXT);              -- pending | done | failed | undone | erased
CREATE INDEX IF NOT EXISTS moves_batch ON moves(batch_id);
CREATE INDEX IF NOT EXISTS moves_dst ON moves(dst);
CREATE INDEX IF NOT EXISTS moves_photo ON moves(photo_id);
CREATE TABLE IF NOT EXISTS scenes (                -- what each photo shows
  photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
  emb BLOB NOT NULL, tag TEXT, look REAL NOT NULL, sharp REAL NOT NULL, print BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS words (                 -- the text inside each photo; empty when there is none
  photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
  text TEXT NOT NULL, plain TEXT NOT NULL, read_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS scenes_best ON scenes(tag, photo_id, look, sharp);
CREATE TABLE IF NOT EXISTS favourites (
  photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS albums (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS album_photos (
  album_id INTEGER NOT NULL REFERENCES albums(id) ON DELETE CASCADE,
  photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
  added_at REAL NOT NULL, PRIMARY KEY (album_id, photo_id));
CREATE INDEX IF NOT EXISTS album_photos_photo ON album_photos(photo_id);
CREATE TABLE IF NOT EXISTS activity (              -- jobs that have ended, for the activity page
  id INTEGER PRIMARY KEY, kind TEXT NOT NULL, key TEXT NOT NULL, title TEXT NOT NULL, state TEXT NOT NULL,
  result TEXT, error TEXT, steps TEXT NOT NULL, started_at REAL NOT NULL, finished_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS dates (                 -- what is known about when each photo was taken
  photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
  shot REAL, how TEXT);                          -- camera | printed | copy | alike
CREATE TABLE IF NOT EXISTS digests (               -- content samples, to find identical files quickly
  photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
  size INTEGER NOT NULL, mtime REAL NOT NULL, digest TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS twins (                 -- result of the last search for duplicates
  photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
  kind TEXT NOT NULL, grp INTEGER NOT NULL, keep INTEGER NOT NULL, PRIMARY KEY (photo_id, kind));   -- copy | low | alike
CREATE TABLE IF NOT EXISTS spared (                -- lower-quality copies the user chose to keep
  photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE);
CREATE TABLE IF NOT EXISTS places (                -- towns the library has photos from
  id INTEGER PRIMARY KEY, name TEXT NOT NULL, region_id TEXT, region TEXT, country_id TEXT, country TEXT,
  lat REAL, lon REAL, also TEXT);                  -- also: other names, split by |
CREATE TABLE IF NOT EXISTS spots (                 -- where each photo was taken
  photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
  lat REAL, lon REAL, how TEXT NOT NULL, place INTEGER);      -- how: gps | copy | near | you
CREATE INDEX IF NOT EXISTS spots_place ON spots(place);
CREATE INDEX IF NOT EXISTS twins_group ON twins(kind, grp);
"""


def pack(emb: np.ndarray) -> bytes:
    return np.asarray(emb, np.float16).tobytes()


def unpack(rows: Sequence[bytes]) -> np.ndarray:
    if not rows:
        return np.empty((0, EMB_DIM), np.float32)
    x = np.frombuffer(b"".join(rows), np.float16).reshape(len(rows), EMB_DIM).astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._local = threading.local()
        self._write = threading.RLock()
        with self.tx() as c:
            c.executescript(SCHEMA)
            # Columns added after the first release: a video's length, a face's moment in it, when a photo was deleted,
            # how its date is known, and its position. Then who is pinned, what an album holds, and its cover.
            for table, column, kind in (("photos", "duration", "REAL"), ("faces", "at", "REAL"), ("photos", "binned_at", "REAL"),
                                        ("photos", "taken_how", "TEXT"), ("dates", "lat", "REAL"), ("dates", "lon", "REAL"),
                                        ("people", "pinned_at", "REAL"), ("albums", "cover", "INTEGER"),
                                        ("albums", "kind", "TEXT NOT NULL DEFAULT 'all'")):          # all | photo | video
                if column not in {r["name"] for r in c.execute(f"PRAGMA table_info({table})")}:
                    c.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
            c.execute("""UPDATE photos SET status='tiny' WHERE kind='library' AND status='ok' AND duration IS NULL
                         AND max(width, height)<=?""", (TINY,))

    @property
    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            c.execute("PRAGMA foreign_keys=ON")
            self._local.conn = c
        return c

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._write:
            c = self.conn
            if c.in_transaction:               # nested use joins the outer transaction
                yield c
                return
            c.execute("BEGIN IMMEDIATE")
            try:
                yield c
            except BaseException:
                c.execute("ROLLBACK")
                raise
            if c.in_transaction:
                c.execute("COMMIT")

    def scrub(self) -> bool:
        """Write the whole file anew. Text that was deleted can linger in half-empty pages, where only this reaches it."""
        with self._write:
            try:
                self.conn.execute("VACUUM")
                for _ in range(20):                        # a page that is loading may still be reading the old file
                    if not self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                        return True
                    time.sleep(0.25)
            except sqlite3.OperationalError as e:
                log.warning("The database could not be cleaned: %s", e)
        return False

    def all(self, sql: str, args: Sequence[Any] = ()) -> list[sqlite3.Row]:
        return self.conn.execute(sql, args).fetchall()

    def one(self, sql: str, args: Sequence[Any] = ()) -> sqlite3.Row | None:
        return self.conn.execute(sql, args).fetchone()

    def value(self, sql: str, args: Sequence[Any] = ()) -> Any:
        row = self.one(sql, args)
        return row[0] if row else None

    def run(self, sql: str, args: Sequence[Any] = ()) -> int:
        with self.tx() as c:
            return c.execute(sql, args).lastrowid or 0

    def setting(self, key: str, default: str | None = None) -> str | None:
        row = self.one("SELECT value FROM settings WHERE key=?", (key,))
        return row[0] if row else default

    def set_setting(self, key: str, value: str) -> None:
        self.run("INSERT INTO settings VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))
