"""Finding photos on disk, analysing them on the GPU, and grouping unnamed faces."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import prefs
from .config import IMAGE_EXTS, TINY, VIDEO_EXTS, Paths
from .db import Database, pack, unpack
from .vision import Decoded, Face, VisionEngine, encode_jpeg, load_image, shrink

log = logging.getLogger("visagefolio.library")
Progress = Callable[[str, float], None]
THUMB_SIDE = 480


class Cancelled(Exception):
    """The user stopped a running job."""


def walk_images(root: Path) -> Iterator[Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith((".", "$")) and d != "@eaDir")
        for name in sorted(filenames):
            if not name.startswith(".") and os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                yield Path(dirpath) / name


def walk_media(root: Path) -> Iterator[Path]:
    """Photos and videos. The short clip a Live Photo carries belongs to its photo and is not listed."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith((".", "$")) and d != "@eaDir")
        named = [(n, *os.path.splitext(n)) for n in sorted(filenames) if not n.startswith(".")]
        stills = {stem for _, stem, ext in named if ext.lower() in IMAGE_EXTS}
        for name, stem, ext in named:
            e = ext.lower()
            if e in IMAGE_EXTS or (e in VIDEO_EXTS and not (e == ".mov" and stem in stills)):
                yield Path(dirpath) / name


def is_video(path: Path | str) -> bool:
    return os.path.splitext(path)[1].lower() in VIDEO_EXTS


class Library:
    def __init__(self, db: Database, paths: Paths, engine: Callable[[], VisionEngine]) -> None:
        self.db, self.paths, self.engine = db, paths, engine

    def thumb_path(self, photo_id: int) -> Path:
        return self.paths.cache / "thumbs" / f"{photo_id % 256:02x}" / f"{photo_id}.jpg"

    # folders

    def add_folder(self, raw: str) -> int:
        p = Path(raw).expanduser()
        if not p.is_absolute() or not p.is_dir():
            raise ValueError(f"“{raw}” is not a folder on this computer.")
        p = p.resolve()
        home = self.paths.home.resolve()
        if p == home or home in p.parents:
            raise ValueError("That folder is inside VisageFolio's own data folder. Choose a photo folder instead.")
        if p == Path(p.anchor):
            raise ValueError("Choose a photo folder, not the whole disk.")
        for row in self.db.all("SELECT path FROM folders"):
            other = Path(row["path"])
            if p == other or other in p.parents:
                raise ValueError(f"“{p.name}” is already covered by {other}.")
        return self.db.run("INSERT INTO folders(path, added_at) VALUES (?,?)", (str(p), time.time()))

    def remove_folder(self, folder_id: int) -> None:
        """Forget a folder's photos. Files on disk are never touched."""
        row = self.db.one("SELECT path FROM folders WHERE id=?", (folder_id,))
        if not row:
            return
        prefix = row["path"].rstrip("/") + "/"
        with self.db.tx() as c:
            c.execute("DELETE FROM photos WHERE kind='library' AND substr(path,1,?)=?", (len(prefix), prefix))
            c.execute("DELETE FROM folders WHERE id=?", (folder_id,))

    # scanning

    def scan(self, progress: Progress, stopped: Callable[[], bool]) -> dict:
        """Index new and changed photos in every folder, and mark vanished ones as missing."""
        folders = self.db.all("SELECT id, path FROM folders")
        home = str(self.paths.home.resolve()) + "/"
        known = {r["path"]: (r["id"], r["size"], r["mtime"], r["status"]) for r in
                 self.db.all("SELECT id, path, size, mtime, status FROM photos WHERE kind='library'")}
        # Copies this app made are the same photo again, not a new one.
        copies = {r[0] for r in self.db.all("SELECT dst FROM moves WHERE action='copy' AND state='done'")}
        seen: set[str] = set()
        todo: list[Path] = []
        offline: list[str] = []
        progress("Looking for photos and videos", 0)
        for f in folders:
            root = Path(f["path"])
            if not root.is_dir():
                offline.append(f["path"].rstrip("/") + "/")        # unplugged drive: keep its records
                continue
            for p in walk_media(root):
                s = str(p)
                if s in seen or s in copies or s.startswith(home):
                    continue
                seen.add(s)
                old = known.get(s)
                if old and old[3] in ("hidden", "vault"):  # removed from the app on purpose, or about to be locked away
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                if (not old or old[1] != st.st_size or abs(old[2] - st.st_mtime) > 2
                        or old[3] in ("missing", "pending", "error")):
                    todo.append(p)
                if len(seen) % 500 == 0:
                    progress(f"Looking for photos and videos: {len(seen):,} found", 0)
                    if stopped():
                        raise Cancelled
        gone = [(v[0],) for k, v in known.items()
                if k not in seen and v[3] not in ("missing", "aside", "trash", "hidden", "vault") and not any(k.startswith(o) for o in offline)
                and any(k.startswith(f["path"].rstrip("/") + "/") for f in folders)]
        with self.db.tx() as c:
            c.executemany("UPDATE photos SET status='missing' WHERE id=? AND status NOT IN ('aside','trash','hidden','vault')", gone)
        clips = [p for p in todo if is_video(p)] if prefs.load(self.db).videos else []     # left for a later scan
        done, faces, failed = self.index([p for p in todo if not is_video(p)], "library", progress, stopped)
        watched, more, broken = self.watch(clips, progress, stopped)
        with self.db.tx() as c:
            c.executemany("UPDATE folders SET scanned_at=? WHERE id=?", [(time.time(), f["id"]) for f in folders])
        return {"photos": len(seen), "indexed": done, "videos": watched, "faces": faces + more,
                "failed": failed + broken, "missing": len(gone)}

    def watch(self, files: Sequence[Path], progress: Progress, stopped: Callable[[], bool]) -> tuple[int, int, int]:
        """Look through videos for people. Returns (videos, faces, failures)."""
        from .video import watch

        if not files:
            return 0, 0, 0
        engine, faces, failed, t0 = self.engine(), 0, 0, time.time()
        for n, p in enumerate(files, 1):
            if stopped():
                raise Cancelled
            try:
                d, cast = watch(p, engine)
                if self._store(p, "library", d, cast) is not None:
                    faces += len(cast)
            except (OSError, ValueError) as e:       # one damaged video must never stop a scan
                failed += 1
                log.debug("Unreadable video %s: %s", p, e)
                self._store_error(p, "library", e)
            progress(f"Watching videos: {n:,} of {len(files):,} ({n / max(time.time() - t0, 1e-3):.1f} per second)", n / len(files))
        return len(files) - failed, faces, failed

    def index(self, files: Iterable[Path], kind: str, progress: Progress,
              stopped: Callable[[], bool] = lambda: False) -> tuple[int, int, int]:
        """Decode on CPU threads while the GPU works on the previous batch. Returns (photos, faces, failures)."""
        files = list(files)
        if not files:
            return 0, 0, 0
        engine = self.engine()
        batch_size, ahead = 8, 16                    # bounds memory: at most 24 decoded photos alive
        n_faces = failed = done = 0
        t0 = time.time()

        def decode(p: Path) -> Decoded | Exception:
            try:
                return load_image(p)
            except Exception as e:  # noqa: BLE001 - one corrupt file must never stop a scan
                return e

        with ThreadPoolExecutor(min(8, os.cpu_count() or 4), thread_name_prefix="decode") as pool:
            queue: list[tuple[Path, Future]] = []
            cursor = 0
            while cursor < len(files) or queue:
                if stopped():
                    for _, fut in queue:
                        fut.cancel()
                    raise Cancelled
                while cursor < len(files) and len(queue) < ahead + batch_size:
                    queue.append((files[cursor], pool.submit(decode, files[cursor])))
                    cursor += 1
                batch, queue = queue[:batch_size], queue[batch_size:]
                results = [(p, fut.result()) for p, fut in batch]
                good = [(p, d) for p, d in results if isinstance(d, Decoded)]
                found = engine.analyse([d.rgb for _, d in good]) if good else []
                for (p, d), fs in zip(good, found, strict=True):
                    if self._store(p, kind, d, fs) is not None:
                        n_faces += len(fs)
                for p, d in results:
                    if isinstance(d, Exception):
                        failed += 1
                        log.debug("Unreadable photo %s: %s", p, d)
                        self._store_error(p, kind, d)
                done += len(batch)
                rate = done / max(time.time() - t0, 1e-3)
                progress(f"Analysing photos: {done:,} of {len(files):,} ({rate:.0f} per second)", done / len(files))
        if failed:
            log.info("%d files could not be read. The app lists them under Library, Unreadable.", failed)
        return done - failed, n_faces, failed

    def _upsert(self, c, p: Path, kind: str, status: str, error: str | None,
                d: Decoded | None) -> int | None:
        try:
            st = p.stat()
        except OSError:
            return None                              # vanished between decoding and saving
        taken = (d.taken_at if d else None) or st.st_mtime
        c.execute(
            """INSERT INTO photos(path, kind, size, mtime, width, height, taken_at, status, error, indexed_at, duration)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(path) DO UPDATE SET size=excluded.size, mtime=excluded.mtime, width=excluded.width,
                 height=excluded.height, taken_at=excluded.taken_at, status=excluded.status,
                 error=excluded.error, indexed_at=excluded.indexed_at, duration=excluded.duration""",
            (str(p), kind, st.st_size, st.st_mtime, d and d.width, d and d.height, taken, status, error, time.time(),
             d.duration if d else 0.0 if is_video(p) else None))
        return c.execute("SELECT id FROM photos WHERE path=?", (str(p),)).fetchone()[0]

    def _store_error(self, p: Path, kind: str, e: Exception) -> None:
        with self.db.tx() as c:
            self._upsert(c, p, kind, "error", (str(e) or type(e).__name__)[:300], None)

    def _store(self, p: Path, kind: str, d: Decoded, faces: list[Face]) -> int | None:
        h, w = d.rgb.shape[:2]
        with self.db.tx() as c:
            old = c.execute("SELECT id, size, mtime FROM photos WHERE path=?", (str(p),)).fetchone()
            tiny = kind == "library" and d.duration is None and max(d.width, d.height) <= TINY
            pid = self._upsert(c, p, kind, "tiny" if tiny else "ok", None, d)
            if pid is None:
                return None
            if old:
                now = c.execute("SELECT size, mtime FROM photos WHERE id=?", (pid,)).fetchone()
                has = c.execute("SELECT 1 FROM faces WHERE photo_id=? LIMIT 1", (pid,)).fetchone()
                if has and old["size"] == now["size"] and abs(old["mtime"] - now["mtime"]) <= 2:
                    return pid                       # it only came back; keep faces and the user's labels
                for table in ("faces", "scenes", "digests", "twins", "words", "dates", "spots"):       # the file changed: look at it afresh
                    c.execute(f"DELETE FROM {table} WHERE photo_id=?", (pid,))
            for f in faces:
                x1, y1, x2, y2 = (float(v) for v in f.box)
                fid = c.execute(
                    """INSERT INTO faces(photo_id,x1,y1,x2,y2,score,quality,yaw,brightness,emb,at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (pid, x1 / w, y1 / h, x2 / w, y2 / h, f.score, f.quality, f.yaw, f.brightness,
                     pack(f.emb), f.at)).lastrowid
                c.execute("INSERT INTO crops(face_id, jpg) VALUES (?,?)", (fid, encode_jpeg(f.crop, 94)))
        thumb = self.thumb_path(pid)
        thumb.parent.mkdir(parents=True, exist_ok=True)
        thumb.write_bytes(encode_jpeg(shrink(d.rgb, THUMB_SIDE), 84))
        return pid

    # grouping unnamed faces

    def cluster(self, progress: Progress) -> int:
        """Group unlabelled faces by identity so the user can name a whole group at once."""
        rows = self.db.all(
            """SELECT f.id, f.emb FROM faces f JOIN photos p ON p.id=f.photo_id
               WHERE p.kind='library' AND p.status='ok' AND f.quality >= 0.3
                 AND NOT EXISTS (SELECT 1 FROM labels l WHERE l.face_id=f.id AND l.value=1)
                 AND NOT EXISTS (SELECT 1 FROM matches m WHERE m.face_id=f.id AND m.state='match')""")
        progress("Grouping faces", 0.2)
        labels = group_faces(unpack([r["emb"] for r in rows]))
        with self.db.tx() as c:
            c.execute("UPDATE faces SET cluster=NULL WHERE cluster IS NOT NULL")
            c.executemany("UPDATE faces SET cluster=? WHERE id=?",
                          [(int(g), r["id"]) for g, r in zip(labels, rows, strict=True) if g >= 0])
        progress("Grouping faces", 1)
        return int(labels.max() + 1) if len(labels) else 0


def group_faces(x: np.ndarray, link: float = 0.38, neighbours: int = 24, min_size: int = 3) -> np.ndarray:
    """Weighted label propagation over a nearest-neighbour graph. Returns a group id per face, or -1."""
    n = len(x)
    if n < min_size:
        return np.full(n, -1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t = torch.from_numpy(x).to(device)
    k = min(neighbours + 1, n)
    idx, sim = np.empty((n, k), np.int64), np.empty((n, k), np.float32)
    for s in range(0, n, 4096):
        v, i = (t[s:s + 4096] @ t.T).topk(k, dim=1)
        sim[s:s + 4096], idx[s:s + 4096] = v.cpu().numpy(), i.cpu().numpy()
    weight = np.where((sim >= link) & (idx != np.arange(n)[:, None]), sim - link + 0.05, 0)
    label = np.arange(n)
    order_rng = np.random.default_rng(0)
    for _ in range(20):
        changed = 0
        for i in order_rng.permutation(n):
            w = weight[i]
            if not w.any():
                continue
            votes: dict[int, float] = {}
            for lab, ww in zip(label[idx[i]], w, strict=True):
                if ww:
                    votes[lab] = votes.get(lab, 0.0) + ww
            best = max(votes, key=votes.get)
            if best != label[i]:
                label[i] = best
                changed += 1
        if changed <= n // 1000:
            break
    # Propagation can split one identity in two; merge groups whose average faces agree strongly.
    uniq, inv = np.unique(label, return_inverse=True)
    for _ in range(3):
        cent = np.zeros((len(uniq), x.shape[1]), np.float32)
        np.add.at(cent, inv, x)
        cent /= np.maximum(np.linalg.norm(cent, axis=1, keepdims=True), 1e-9)
        size = np.bincount(inv)
        big = np.where(size >= min_size)[0]
        if len(big) < 2:
            break
        s = cent[big] @ cent[big].T
        np.fill_diagonal(s, 0)
        target = np.arange(len(uniq))
        merged = False
        for a, b in zip(*np.where(np.triu(s) >= 0.57), strict=True):
            ra, rb = big[a], big[b]
            while target[ra] != ra:
                ra = target[ra]
            while target[rb] != rb:
                rb = target[rb]
            if ra != rb:
                target[rb] = ra
                merged = True
        if not merged:
            break
        for i in range(len(target)):
            r = i
            while target[r] != r:
                r = target[r]
            target[i] = r
        uniq, inv = np.unique(target[inv], return_inverse=True)
    size = np.bincount(inv)
    rank = np.full(len(size), -1)
    order = np.argsort(-size, kind="stable")
    keep = [g for g in order if size[g] >= min_size]
    rank[keep] = np.arange(len(keep))
    return rank[inv]
