"""People, reference photos, training runs, matching and the questions the app asks to improve itself."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from . import heads, renew
from .cohort import load_cohort
from .config import EMB_DIM, Paths
from .db import Database, unpack
from .library import Library, walk_images
from .vision import VisionEngine, decode_jpeg

log = logging.getLogger("visagefolio.learning")
Progress = Callable[[str, float], None]

SAME_FACE = 0.26          # fused cosine above which two reference faces plausibly show one person
SAME_IDENTITY = 0.41      # average similarity to the person's mean face; true strangers average near zero
BURST = 0.81              # near-identical shots; kept in one validation fold
MAX_AUG_COPIES = 12


def clean_name(raw: str) -> str:
    """A display name that is also a safe folder name on Linux, Windows and macOS."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", raw)
    name = re.sub(r"\s+", " ", name).strip(" .")[:80].strip(" .")
    if not name:
        raise ValueError("Enter a name.")
    if re.fullmatch(r"(?i)con|prn|aux|nul|com\d|lpt\d", name):
        raise ValueError(f"“{name}” is a reserved name. Choose another.")
    return name


def without_lookalike_identity(neg: np.ndarray, group: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The strangers are public figures. If the person being learned is one of them, drop that identity."""
    centre = pos.mean(0)
    sim = neg @ (centre / max(float(np.linalg.norm(centre)), 1e-9))
    _, inv = np.unique(group, return_inverse=True)
    typical = np.bincount(inv, sim) / np.bincount(inv)
    keep = typical[inv] < SAME_IDENTITY
    return neg[keep], group[keep]

ANSWERED = ("review", "sure")         # answers the user gave; "sure" is a No that was given twice


class Learner:
    def __init__(self, db: Database, paths: Paths, library: Library, engine: Callable[[], VisionEngine]) -> None:
        self.db, self.paths, self.library, self.engine = db, paths, library, engine
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._match_lock = threading.Lock()

    # people and reference photos

    def add_person(self, raw: str) -> int:
        name = clean_name(raw)
        row = self.db.one("SELECT id FROM people WHERE name=?", (name,))
        if row:
            return row["id"]
        pid = self.db.run("INSERT INTO people(name, created_at) VALUES (?,?)", (name, time.time()))
        (self.paths.people / name).mkdir(parents=True, exist_ok=True)
        return pid

    def rename_person(self, pid: int, raw: str) -> None:
        name = clean_name(raw)
        old = self.db.value("SELECT name FROM people WHERE id=?", (pid,))
        if old is None:
            raise KeyError(pid)
        if name == old:
            return
        clash = self.db.value("SELECT id FROM people WHERE name=? AND id<>?", (name, pid))
        src, dst = self.paths.people / old, self.paths.people / name
        if clash or (dst.exists() and name.lower() != old.lower()):
            raise ValueError(f"Someone is already called “{name}”.")
        with self.db.tx() as c:
            if src.exists():
                src.rename(dst)
            c.execute("UPDATE people SET name=? WHERE id=?", (name, pid))
            head = str(src) + "/"
            c.execute("UPDATE photos SET path=? || substr(path, ?) WHERE kind='reference' AND substr(path,1,?)=?",
                      (str(dst) + "/", len(head) + 1, len(head), head))

    def remove_person(self, pid: int) -> None:
        """Forget what was learned. The reference folder is set aside, never deleted."""
        name = self.db.value("SELECT name FROM people WHERE id=?", (pid,))
        if name is None:
            return
        src = self.paths.people / name
        files = [r["file"] for r in self.db.all("SELECT file FROM heads WHERE person_id=?", (pid,))]
        with self.db.tx() as c:
            prefix = str(src) + "/"
            c.execute("DELETE FROM photos WHERE kind='reference' AND substr(path,1,?)=?", (len(prefix), prefix))
            c.execute("DELETE FROM people WHERE id=?", (pid,))
        for f in files:
            (self.paths.heads / f).unlink(missing_ok=True)
        if src.exists():
            if any(src.iterdir()):
                aside = self.paths.home / "Removed people"
                aside.mkdir(exist_ok=True)
                src.rename(aside / f"{name} {time.strftime('%Y-%m-%d %H%M%S')}")
            else:
                src.rmdir()
        self.match()

    def sync_folders(self) -> None:
        """Every sub-folder of People is a person; pick up folders the user made by hand."""
        for d in sorted(self.paths.people.iterdir()):
            if d.is_dir() and not d.name.startswith("."):
                try:
                    name = clean_name(d.name)
                except ValueError:
                    continue
                if name != d.name:
                    target = self.paths.people / name
                    if target.exists():
                        continue
                    d.rename(target)
                self.add_person(name)

    def person_dir(self, pid: int) -> Path:
        name = self.db.value("SELECT name FROM people WHERE id=?", (pid,))
        if name is None:
            raise KeyError(pid)
        return self.paths.people / name

    def cover(self, pid: int) -> int | None:
        """The face that stands for this person: clear, and looking at the camera."""
        return self.db.value("""SELECT f.id FROM labels l JOIN faces f ON f.id=l.face_id
                                WHERE l.person_id=? AND l.value=1 ORDER BY f.quality - abs(f.yaw) DESC LIMIT 1""", (pid,))

    def reference_counts(self, pid: int) -> tuple[int, int]:
        """Photos in the person's folder, and how many of those have not been trained on yet."""
        folder = self.person_dir(pid)
        prefix = str(folder) + "/"
        known = {r["path"] for r in self.db.all(
            "SELECT path FROM photos WHERE kind='reference' AND substr(path,1,?)=?", (len(prefix), prefix))}
        here = [str(p) for p in walk_images(folder)]
        return len(here), sum(p not in known for p in here)

    def ingest_references(self, pid: int, progress: Progress, stopped: Callable[[], bool]) -> None:
        folder = self.person_dir(pid)
        prefix = str(folder) + "/"
        rows = self.db.all("SELECT id, path FROM photos WHERE kind='reference' AND substr(path,1,?)=?",
                           (len(prefix), prefix))
        have = {r["path"] for r in rows}
        with self.db.tx() as c:
            c.executemany("DELETE FROM photos WHERE id=?", [(r["id"],) for r in rows if not Path(r["path"]).exists()])
        new = [p for p in walk_images(folder) if str(p) not in have]
        self.library.index(new, "reference", progress, stopped)
        self.pick_reference_faces(pid)

    def reference_faces(self, pid: int):
        prefix = str(self.person_dir(pid)) + "/"
        return self.db.all(
            """SELECT f.id, f.photo_id, f.emb, f.quality, (f.x2-f.x1)*(f.y2-f.y1) area, l.value, l.source
               FROM faces f JOIN photos p ON p.id=f.photo_id
               LEFT JOIN labels l ON l.face_id=f.id AND l.person_id=?
               WHERE p.kind='reference' AND p.status='ok' AND substr(p.path,1,?)=? ORDER BY f.id""",
            (pid, len(prefix), prefix))

    def pick_reference_faces(self, pid: int) -> None:
        """Work out which face in each reference photo is the person.

        In a group shot the right face is the one that keeps turning up in the other photos, so faces are
        scored by how well they agree with the best face of every other photo. Photos that agree with
        nothing are not trusted: they become questions for the user instead of training data.
        """
        rows = self.reference_faces(pid)
        fixed = {r["id"] for r in rows if r["source"] in ANSWERED}
        if not rows:
            return
        x = unpack([r["emb"] for r in rows])
        photo = np.array([r["photo_id"] for r in rows])
        photos = np.unique(photo)
        sim = x @ x.T
        confirmed = np.array([r["source"] in ANSWERED and r["value"] == 1 for r in rows])
        rejected = np.array([r["source"] in ANSWERED and r["value"] == 0 for r in rows])
        # agreement[i] = average, over the other photos, of the best match to face i
        best = np.stack([np.where(photo[None, :] == p, sim, -1).max(1) for p in photos], 1)
        best[photo[:, None] == photos[None, :]] = np.nan
        with np.errstate(all="ignore"):
            agree = np.nanmean(np.where(best >= SAME_FACE, best, 0), 1) if len(photos) > 1 else np.zeros(len(rows))
        if confirmed.any():
            agree = agree + sim[:, confirmed].max(1)
        agree[rejected] = -9
        chosen: dict[int, int] = {}
        for p in photos:
            own = np.where(photo == p)[0]
            chosen[p] = own[np.argmax(agree[own])]
        picks = np.array(list(chosen.values()))
        centre = np.average(x[picks], axis=0, weights=np.maximum(agree[picks], 0.01))
        fit = x @ (centre / np.linalg.norm(centre))
        now = time.time()
        with self.db.tx() as c:
            c.execute("DELETE FROM labels WHERE person_id=? AND source='reference'", (pid,))
            for p, i in chosen.items():
                own = np.where(photo == p)[0]
                if any(confirmed[own]):
                    continue
                alone = len(own) == 1
                if len(photos) == 1:
                    value = 1 if alone else -1           # one group photo: only the user can say who is who
                elif len(photos) == 2:
                    value = 1 if alone or agree[i] > 0 else -1
                else:
                    value = 1 if agree[i] > 0.06 and fit[i] >= SAME_FACE else -1
                for j in own if value == -1 and not alone else [i]:
                    if rows[j]["id"] not in fixed:
                        c.execute("INSERT OR REPLACE INTO labels VALUES (?,?,?,'reference',?)",
                                  (pid, rows[j]["id"], value, now))

    # labels

    def label(self, pid: int, face_id: int, value: int, source: str = "review") -> None:
        if value not in (0, 1, -1):
            raise ValueError("value must be 1, 0 or -1")
        with self.db.tx() as c:
            if not c.execute("SELECT 1 FROM faces WHERE id=?", (face_id,)).fetchone():
                raise KeyError(face_id)
            if value == 0 and source == "review" and c.execute(
                    "SELECT 1 FROM labels WHERE person_id=? AND face_id=? AND value=0 AND source IN ('review','sure')",
                    (pid, face_id)).fetchone():
                source = "sure"                          # said twice, so it is not a slip
            if value == 1:                               # a face has one owner
                c.execute("DELETE FROM labels WHERE face_id=? AND person_id<>? AND value=1", (face_id, pid))
                c.execute("DELETE FROM matches WHERE face_id=? AND person_id<>?", (face_id, pid))
            c.execute("INSERT OR REPLACE INTO labels VALUES (?,?,?,?,?)", (pid, face_id, value, source, time.time()))
            c.execute("DELETE FROM matches WHERE face_id=? AND person_id=?", (face_id, pid))
            kind = c.execute("SELECT p.kind FROM faces f JOIN photos p ON p.id=f.photo_id WHERE f.id=?",
                             (face_id,)).fetchone()[0]
            if value == 1 and kind == "library":
                c.execute("INSERT INTO matches VALUES (?,?,?,?,'match')", (pid, face_id, 99.0, 1.0))

    def unlabel(self, pid: int, face_id: int) -> None:
        self.db.run("DELETE FROM labels WHERE person_id=? AND face_id=? AND source<>'reference'", (pid, face_id))
        self.match()

    # training

    def _augmented(self, ids: list[int], copies: int, progress: Progress) -> np.ndarray:
        """Embeddings of degraded copies, cached per face because they cost real GPU time."""
        out = np.empty((len(ids), copies, EMB_DIM), np.float32)
        missing: list[int] = []
        for i, fid in enumerate(ids):
            blob = self.db.value("SELECT aug FROM crops WHERE face_id=?", (fid,))
            if blob and len(blob) >= copies * EMB_DIM * 2:
                out[i] = np.frombuffer(blob, np.float16).reshape(-1, EMB_DIM)[:copies]
            else:
                missing.append(i)
        for s in range(0, len(missing), 64):
            part = missing[s:s + 64]
            crops = [decode_jpeg(self.db.value("SELECT jpg FROM crops WHERE face_id=?", (ids[i],))) for i in part]
            emb = self.engine().embed_augmented(crops, copies, seed=ids[part[0]])
            out[part] = emb
            with self.db.tx() as c:
                c.executemany("UPDATE crops SET aug=? WHERE face_id=?",
                              [(emb[j].astype(np.float16).tobytes(), ids[i]) for j, i in enumerate(part)])
            progress("Practising on harder versions of these photos", (s + len(part)) / len(missing))
        return out / np.maximum(np.linalg.norm(out, axis=2, keepdims=True), 1e-6)

    def train_set(self, pid: int, progress: Progress) -> tuple[heads.TrainSet, int]:
        pos = self.db.all(
            """SELECT f.id, f.photo_id, f.emb, f.quality FROM labels l JOIN faces f ON f.id=l.face_id
               WHERE l.person_id=? AND l.value=1 ORDER BY f.id""", (pid,))
        if not pos:
            raise ValueError("No usable face was found in the reference photos. Add clear photos of this person.")
        x = unpack([r["emb"] for r in pos])
        group = np.array([r["photo_id"] for r in pos])
        quality = np.clip(np.array([r["quality"] for r in pos]), 0.15, 1)
        for i, j in zip(*np.where(np.triu(x @ x.T, 1) >= BURST), strict=True):
            group[group == group[j]] = group[i]
        copies = MAX_AUG_COPIES if len(pos) <= 60 else 6 if len(pos) <= 200 else 3
        aug = self._augmented([r["id"] for r in pos], copies, progress)

        hard = self.db.all(
            """SELECT DISTINCT f.id, f.photo_id, f.emb,
                      EXISTS (SELECT 1 FROM labels r WHERE r.face_id=f.id AND r.person_id=:p AND r.value=0) said_no,
                      EXISTS (SELECT 1 FROM labels r WHERE r.face_id=f.id AND ((r.person_id=:p AND r.source='sure')
                              OR (r.person_id<>:p AND r.value=1))) certain
               FROM faces f WHERE f.id IN (
                 SELECT face_id FROM labels WHERE person_id=:p AND value=0
                 UNION SELECT face_id FROM labels WHERE person_id<>:p AND value=1
                 UNION SELECT o.id FROM labels l JOIN faces f2 ON f2.id=l.face_id
                       JOIN faces o ON o.photo_id=f2.photo_id AND o.id<>f2.id AND o.at IS f2.at
                       WHERE l.person_id=:p AND l.value=1)
               AND f.id NOT IN (SELECT face_id FROM labels WHERE person_id=:p AND value<>0)""", {"p": pid})
        hx = unpack([r["emb"] for r in hard])
        if len(hard):
            # Someone beside the person in one frame is a stranger, unless it is a mirror or a collage.
            keep = np.array([bool(r["said_no"]) for r in hard]) | ((hx @ x.T).max(1) < 0.50)
            keep &= ~heads.look_like_them(x, quality, hx) | np.array([bool(r["certain"]) for r in hard])
            hard, hx = [r for r, k in zip(hard, keep, strict=True) if k], hx[keep]
        neg, neg_group = without_lookalike_identity(*load_cohort(self.paths), x)
        labels = self.db.value("SELECT COUNT(*) FROM labels WHERE person_id=? AND value>=0", (pid,))
        answers = self.db.value("""SELECT COUNT(*) FROM labels WHERE person_id=? AND value>=0
                                   AND source IN ('review','sure')""", (pid,))
        return heads.TrainSet(
            aug, group, quality,
            neg, neg_group, hx, np.array([r["photo_id"] for r in hard], int), answers), labels

    def train(self, pid: int, progress: Progress, stopped: Callable[[], bool] = lambda: False) -> dict:
        self.ingest_references(pid, progress, stopped)
        ds, labels = self.train_set(pid, progress)
        t0 = time.time()
        fit = heads.train_person(ds, self.device, progress=lambda m, f: progress("Training and validating", f))
        fit.metrics["seconds"] = round(time.time() - t0, 1)
        fit.metrics["device"] = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        version = (self.db.value("SELECT MAX(version) FROM heads WHERE person_id=?", (pid,)) or 0) + 1
        file = f"{pid}-v{version}.pt"
        heads.save_head(fit, self.paths.heads / file)
        self.db.run("""INSERT INTO heads(person_id,version,created_at,file,auto,review,metrics,labels_used)
                       VALUES (?,?,?,?,?,?,?,?)""",
                    (pid, version, time.time(), file, fit.auto, fit.review, json.dumps(fit.metrics), labels))
        progress("Looking through your library", 0.9)
        self.match()
        return {"version": version, **fit.metrics}

    def latest_head(self, pid: int):
        return self.db.one("SELECT * FROM heads WHERE person_id=? ORDER BY version DESC LIMIT 1", (pid,))

    # matching

    def match(self) -> None:
        """Score every library face against every trained person and store matches and doubts."""
        if renew.due(self.db):                       # half-way to a new face model: what was found before still stands
            return
        with self._match_lock:
            people = [(r["id"], r["strictness"], h) for r in self.db.all("SELECT id, strictness FROM people")
                      if (h := self.latest_head(r["id"])) and (self.paths.heads / h["file"]).exists()]
            faces = self.db.all("""SELECT f.id, f.photo_id, f.emb, f.quality, f.at FROM faces f
                                   JOIN photos p ON p.id=f.photo_id WHERE p.kind='library'""")
            labels = self.db.all("""SELECT l.person_id, l.face_id, l.value FROM labels l
                                    JOIN faces f ON f.id=l.face_id JOIN photos p ON p.id=f.photo_id
                                    WHERE p.kind='library'""")
            rows = self._decide(people, faces, labels) if faces else []
            with self.db.tx() as c:
                c.execute("DELETE FROM matches")
                c.executemany("INSERT OR REPLACE INTO matches VALUES (?,?,?,?,?)", rows)

    def _decide(self, people, faces, labels) -> list[tuple]:
        index = {r["id"]: i for i, r in enumerate(faces)}
        photo = np.array([r["photo_id"] for r in faces])
        qual = np.array([r["quality"] for r in faces])
        moving = [r["at"] is not None for r in faces]
        owner = {r["face_id"]: r["person_id"] for r in labels if r["value"] == 1}
        refused = {(r["person_id"], r["face_id"]) for r in labels if r["value"] == 0}
        rows = [(p, f, 99.0, 1.0, "match") for f, p in owner.items()]
        if not people:
            return rows
        x = unpack([r["emb"] for r in faces])
        logits = np.full((len(people), len(faces)), -99.0, np.float32)
        margin = np.full_like(logits, -99.0)
        conf = np.zeros_like(logits)
        limits = []
        for k, (pid, strict, h) in enumerate(people):
            head, auto, review = heads.load_head(self.paths.heads / h["file"], self.device)
            auto, review = auto + strict, review + min(strict, 0) * 0.5
            limits.append((auto, review))
            logits[k] = heads.score(head, x, self.device)
            for p, f in refused:
                if p == pid:
                    logits[k, index[f]] = -99.0
            conf[k] = heads.confidence(logits[k], auto, review)
            margin[k] = logits[k] - auto
        for f in owner:
            logits[:, index[f]] = -99.0
        best = margin.argmax(0)
        taken = {(owner[f], photo[index[f]]) for f in owner}
        for k, (pid, _, _) in enumerate(people):
            auto, review = limits[k]
            cand = np.where((best == k) & (logits[k] >= review))[0]
            for i in cand[np.argsort(-logits[k, cand])]:
                sure = logits[k, i] >= auto + (1.0 if qual[i] < 0.2 else 0.0)
                key = (pid, photo[i])
                if sure and key in taken and not moving[i]:       # one person appears once per photo; ask about twins
                    sure = False
                if sure:
                    taken.add(key)
                c = float(conf[k, i]) if sure else min(float(conf[k, i]), 0.89)
                rows.append((pid, faces[i]["id"], float(logits[k, i]), c, "match" if sure else "unsure"))
        # A doubt changes nothing once its photo or video is filed for that person, so it is not worth a question.
        found = {(r[0], photo[index[r[1]]]) for r in rows if r[4] == "match"}
        return [(*r[:4], "repeat") if r[4] == "unsure" and (r[0], photo[index[r[1]]]) in found else r for r in rows]

    # questions

    def slips(self, pid: int) -> list:
        """Faces answered No that look just like the person: worth asking once more."""
        no = self.db.all("""SELECT f.id, f.photo_id, f.emb FROM labels l JOIN faces f ON f.id=l.face_id
                            JOIN photos p ON p.id=f.photo_id
                            WHERE l.person_id=? AND l.value=0 AND l.source='review' AND p.status='ok'""", (pid,))
        yes = self.db.all("""SELECT f.emb, f.quality FROM labels l JOIN faces f ON f.id=l.face_id
                             WHERE l.person_id=? AND l.value=1""", (pid,)) if no else []
        if not yes:
            return []
        alike = heads.look_like_them(unpack([r["emb"] for r in yes]), np.clip([r["quality"] for r in yes], 0.15, 1),
                                     unpack([r["emb"] for r in no]))
        return [r for r, a in zip(no, alike, strict=True) if a]

    def questions(self, pid: int) -> int:
        """How many faces are waiting for an answer: the number shown wherever this person appears."""
        return len(self.slips(pid)) + self.db.value(
            """SELECT (SELECT COUNT(*) FROM matches m JOIN faces f ON f.id=m.face_id JOIN photos p ON p.id=f.photo_id
                       LEFT JOIN labels l ON l.face_id=m.face_id AND l.person_id=m.person_id
                       WHERE m.person_id=?1 AND m.state='unsure' AND l.face_id IS NULL AND p.status='ok')
                    + (SELECT COUNT(*) FROM labels l JOIN faces f ON f.id=l.face_id JOIN photos p ON p.id=f.photo_id
                       WHERE l.person_id=?1 AND l.value=-1 AND l.source='reference' AND p.status='ok')""", (pid,))

    def review(self, pid: int, limit: int = 24, doubts: bool = False) -> dict:
        """The most useful faces to ask about: real doubts, new looks and a few spot checks. `doubts` leaves out the
        last two, which would never run out. `left` counts every doubt still open, not just the ones returned."""
        rows = self.db.all(
            """SELECT m.face_id, m.conf, m.logit, m.state, f.emb, f.photo_id, f.quality, f.yaw
               FROM matches m JOIN faces f ON f.id=m.face_id JOIN photos p ON p.id=f.photo_id
               LEFT JOIN labels l ON l.face_id=m.face_id AND l.person_id=m.person_id
               WHERE m.person_id=? AND m.state<>'repeat' AND l.face_id IS NULL AND p.status='ok'""", (pid,))
        ask = self.db.all(
            """SELECT f.id face_id, f.photo_id FROM labels l JOIN faces f ON f.id=l.face_id
               JOIN photos p ON p.id=f.photo_id
               WHERE l.person_id=? AND l.value=-1 AND l.source='reference' AND p.status='ok'""", (pid,))
        cards = [{"face_id": r["face_id"], "photo_id": r["photo_id"], "conf": None, "why": "reference"} for r in ask]
        cards += [{"face_id": r["id"], "photo_id": r["photo_id"], "conf": None, "why": "again"} for r in self.slips(pid)]
        if not rows:
            return {"left": len(cards), "cards": cards[:limit]}
        left = len(cards) + sum(r["state"] != "match" for r in rows)
        known = unpack([r["emb"] for r in self.db.all(
            "SELECT f.emb FROM labels l JOIN faces f ON f.id=l.face_id WHERE l.person_id=? AND l.value=1", (pid,))])
        x = unpack([r["emb"] for r in rows])
        near = (x @ known.T).max(1) if len(known) else np.zeros(len(rows))
        conf = np.array([r["conf"] for r in rows])
        sure = np.array([r["state"] == "match" for r in rows])
        qual = np.array([r["quality"] for r in rows])
        # Doubt peaks at the filing threshold; a confident match teaches most when it looks unlike the references.
        doubt = np.where(sure, 0, 1.0 + conf)
        novelty = np.where(sure, 1 - near, 0)
        value = (doubt + novelty) * (0.5 + 0.5 * qual)
        spread = np.ones(len(rows))
        # Doubts are always worth asking about. Confident matches only need a few spot checks, and only early on.
        confirmed = self.db.value(
            "SELECT COUNT(*) FROM labels WHERE person_id=? AND value=1 AND source='review'", (pid,))
        budget = {"doubt": limit, "new-look": 0 if doubts else 8, "check": 4 if confirmed < 8 and not doubts else 0}
        for _ in range(len(rows)):
            i = int(np.argmax(value * spread))
            if spread[i] <= 0 or len(cards) >= limit:
                break
            why = "doubt" if not sure[i] else "new-look" if near[i] < 0.45 else "check"
            if not budget[why]:
                spread[i] = 0
                continue
            budget[why] -= 1
            cards.append({"face_id": rows[i]["face_id"], "photo_id": rows[i]["photo_id"],
                          "conf": float(conf[i]), "why": why})
            # Do not ask twice about shots that look alike.
            spread = np.minimum(spread, 1 - np.clip(x @ x[i], 0, 1) ** 4 * 0.9)
            spread[i] = 0
        return {"left": left, "cards": cards[:limit]}

    def coverage(self, pid: int) -> dict:
        """What the training photos show, and what would help most if added."""
        rows = self.db.all(
            """SELECT f.yaw, f.brightness, f.quality, f.photo_id FROM labels l JOIN faces f ON f.id=l.face_id
               WHERE l.person_id=? AND l.value=1""", (pid,))
        n = len(rows)
        yaw = np.array([r["yaw"] for r in rows]) if n else np.empty(0)
        light = np.array([r["brightness"] for r in rows]) if n else np.empty(0)
        qual = np.array([r["quality"] for r in rows]) if n else np.empty(0)
        have = {"photos": n, "facing": int((np.abs(yaw) < 0.3).sum()), "left": int((yaw <= -0.3).sum()),
                "right": int((yaw >= 0.3).sum()), "dim": int((light < 0.33).sum()),
                "small": int((qual < 0.45).sum())}
        tips = []
        if n < 10:
            tips.append(f"Add {10 - n} more photos. Ten varied ones make a solid model.")
        if n >= 3 and have["left"] + have["right"] < 2:
            tips.append("Add a few photos with the head turned to one side.")
        if n >= 5 and have["dim"] == 0:
            tips.append("Add a photo taken indoors or at night.")
        if n >= 5 and have["small"] == 0:
            tips.append("Add a photo where they stand further from the camera.")
        return {**have, "tips": tips[:2]}
