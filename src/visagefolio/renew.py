"""Bring a library made with an older face model up to date.

Descriptions from two models cannot be compared, so all of them change together: new ones are made from the saved
face pictures and wait in a table of their own, then replace the old ones in one step, and everybody is learned again.
Until that is through, the matches found before stay as they are. It can be stopped at any point and carries on later."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from .config import FACE_MODEL
from .db import Database, pack, unpack
from .library import Cancelled
from .vision import VisionEngine, decode_jpeg

Progress = Callable[[str, float], None]
BATCH = 64


def model_of(db: Database) -> str:
    """The face model this library was described with. A library without faces takes the current one."""
    if (saved := db.setting("faces_by")) is not None:
        return saved
    if db.one("SELECT 1 FROM faces LIMIT 1"):
        return "adaface+arcface"
    db.set_setting("faces_by", FACE_MODEL)
    return FACE_MODEL


def due(db: Database) -> bool:
    return model_of(db) != FACE_MODEL


def renew(db: Database, engine: Callable[[], VisionEngine], train: Callable[[int, Progress], object],
          progress: Progress, stopped: Callable[[], bool]) -> dict | None:
    """Describe every known face with the current model, then learn everyone again. None when nothing was due."""
    if not due(db):
        return None
    if db.setting("faces_swapped") != FACE_MODEL:
        _describe(db, engine(), progress, stopped)
        with db.tx() as c:
            c.execute("UPDATE faces SET emb=(SELECT r.emb FROM renewed r WHERE r.face_id=faces.id) "
                      "WHERE id IN (SELECT face_id FROM renewed)")
            c.execute("UPDATE crops SET aug=NULL WHERE aug IS NOT NULL")
            c.execute("INSERT OR REPLACE INTO settings VALUES ('faces_swapped', ?)", (FACE_MODEL,))
            c.execute("INSERT OR REPLACE INTO settings VALUES ('faces_since', ?)", (str(time.time()),))
        db.run("DELETE FROM renewed")
    since = float(db.setting("faces_since") or 0)
    people = db.all("""SELECT id, name FROM people p WHERE EXISTS (SELECT 1 FROM heads h WHERE h.person_id=p.id)
                       AND NOT EXISTS (SELECT 1 FROM heads h WHERE h.person_id=p.id AND h.created_at>=?)
                       AND EXISTS (SELECT 1 FROM labels l WHERE l.person_id=p.id AND l.value=1) ORDER BY name""", (since,))
    for i, p in enumerate(people):
        if stopped():
            raise Cancelled
        progress(f"Learning everyone again: {i:,} of {len(people):,} ({p['name']})", 0.8 + 0.2 * i / len(people))
        train(p["id"], lambda *_: None)
    db.set_setting("faces_by", FACE_MODEL)
    return {"faces": db.value("SELECT COUNT(*) FROM faces"), "people": len(people)}


def _describe(db: Database, engine: VisionEngine, progress: Progress, stopped: Callable[[], bool]) -> None:
    todo = [r[0] for r in db.all("""SELECT f.id FROM faces f WHERE NOT EXISTS
                                    (SELECT 1 FROM renewed r WHERE r.face_id=f.id) ORDER BY f.id""")]
    total = db.value("SELECT COUNT(*) FROM faces")
    done = total - len(todo)

    def read(ids: list[int]) -> tuple[list[int], list, list]:
        rows = db.all(f"""SELECT f.id, f.emb, c.jpg FROM faces f JOIN crops c ON c.face_id=f.id
                          WHERE f.id IN ({','.join('?' * len(ids))})""", ids)
        return [r["id"] for r in rows], unpack([r["emb"] for r in rows]), [decode_jpeg(r["jpg"]) for r in rows]

    parts = [todo[s:s + BATCH] for s in range(0, len(todo), BATCH)]
    with ThreadPoolExecutor(3, thread_name_prefix="renew") as pool:
        ahead = [pool.submit(read, p) for p in parts[:4]]
        for i in range(len(parts)):
            if stopped():
                raise Cancelled
            ids, old, crops = ahead.pop(0).result()
            if i + 4 < len(parts):
                ahead.append(pool.submit(read, parts[i + 4]))
            if ids:
                new = engine.renew(crops, old)
                with db.tx() as c:
                    c.executemany("INSERT OR REPLACE INTO renewed VALUES (?,?)",
                                  [(f, pack(e)) for f, e in zip(ids, new, strict=True)])
            done += len(parts[i])
            progress(f"Looking at every face with the new model: {done:,} of {total:,}", 0.8 * done / max(total, 1))
