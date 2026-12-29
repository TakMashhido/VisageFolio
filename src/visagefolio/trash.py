"""Three ways to delete. A photo can leave the app while its file stays where it is, go to the trash with its file
until it is restored, or be erased for good. Erasing is the only thing in this app that destroys a photo, and it
happens only when asked for."""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from .config import TINY, Paths
from .db import Database
from .library import Cancelled
from .sorter import Progress, Sorter, sub_folder

Stopped = Callable[[], bool]


class Trash:
    def __init__(self, db: Database, paths: Paths, sorter: Sorter, preview: Callable[[int], Path]) -> None:
        self.db, self.paths, self.sorter, self.preview = db, paths, sorter, preview

    @property
    def folder(self) -> Path:
        return self.paths.home / "Trash"

    def holds(self, path: str | Path) -> bool:
        """Whether a file really sits inside the trash folder, links resolved."""
        return self.folder.resolve() in (Path(path).parent.resolve() / "x").parents

    def summary(self) -> dict:
        r = self.db.one("SELECT COUNT(*) total, COALESCE(SUM(size),0) bytes FROM photos WHERE kind='library' AND status='trash'")
        return {**dict(r), "folder": str(self.folder)}

    def _rows(self, ids: Sequence[int] | None) -> list:
        rows = self.db.all("SELECT id, path, size FROM photos WHERE kind='library' AND status='trash' ORDER BY id")
        wanted = None if ids is None else set(ids)
        return [r for r in rows if wanted is None or r["id"] in wanted]

    def waiting(self) -> list:
        """Deleted photos whose files have not been moved yet, for example because the app was closed."""
        return [r for r in self._rows(None) if not self.holds(r["path"])]

    # out of the app, with the file left alone

    def hide(self, ids: Sequence[int]) -> int:
        """Remove photos from the app only. Scans pass over them until they are brought back."""
        now, n = time.time(), 0
        with self.db.tx() as c:
            for i in dict.fromkeys(ids):
                n += c.execute("""UPDATE photos SET status='hidden', binned_at=? WHERE id=? AND kind='library'
                                  AND status IN ('ok','tiny','error')""", (now, i)).rowcount
        return n

    def unhide(self, ids: Sequence[int] | None) -> int:
        rows = self.db.all("SELECT id FROM photos WHERE kind='library' AND status='hidden'")
        wanted = None if ids is None else set(ids)
        back = [r["id"] for r in rows if wanted is None or r["id"] in wanted]
        self._keep(back, "hidden")
        return len(back)

    # deleting

    def mark(self, ids: Sequence[int]) -> int:
        """Take photos out of the library now. collect() moves their files."""
        now, n = time.time(), 0
        with self.db.tx() as c:
            for i in dict.fromkeys(ids):
                n += c.execute("""UPDATE photos SET status='trash', binned_at=? WHERE id=? AND kind='library'
                                  AND status IN ('ok','tiny')""", (now, i)).rowcount
        return n

    def _keep(self, ids: Sequence[int], was: str = "trash") -> None:
        """Back in the library, where the file still is."""
        with self.db.tx() as c:
            c.executemany("""UPDATE photos SET binned_at=NULL, status=CASE WHEN error IS NOT NULL THEN 'error'
                             WHEN duration IS NULL AND max(width, height)<=? THEN 'tiny' ELSE 'ok' END
                             WHERE id=? AND status=?""", [(TINY, i, was) for i in ids])

    def collect(self, progress: Progress, stopped: Stopped) -> dict:
        """Move the files of deleted photos into the trash folder."""
        todo = self.waiting()
        if not todo:
            return {"batch": None, "done": 0, "failed": 0}
        self.folder.mkdir(parents=True, exist_ok=True)
        here, needed = self.folder.stat().st_dev, 0
        for r in todo:                                 # only photos on another disk take up new space
            try:
                st = os.stat(r["path"])
                needed += st.st_size if st.st_dev != here else 0
            except OSError:
                pass
        if needed > shutil.disk_usage(self.folder).free * 0.98:
            self._keep([r["id"] for r in todo])
            raise ValueError("There is not enough free space to keep these photos in the trash, so they were not deleted.")
        base = self.folder / time.strftime("%Y-%m-%d %H.%M.%S")
        roots = [r["path"] for r in self.db.all("SELECT path FROM folders")]
        batch = self.sorter.open_batch("trash", base, ["Deleted photos"])
        done = failed = 0
        for n, r in enumerate(todo, 1):
            if stopped():
                raise Cancelled
            if self.db.value("SELECT status FROM photos WHERE id=?", (r["id"],)) != "trash":
                continue
            src = Path(r["path"])
            if self.sorter.step(batch, r["id"], "move", src, base / sub_folder(src, roots), status="trash"):
                done += 1
            else:
                failed += 1
                self._keep([r["id"]])
            progress(f"Moving photos to the trash: {n:,} of {len(todo):,}", n / len(todo))
        return {"batch": batch, "done": done, "failed": failed}

    # and back

    def restore(self, ids: Sequence[int] | None, progress: Progress) -> dict:
        """Put photos back where they were. A name that is taken by now gets a number."""
        rows = self._rows(ids)
        here = [r["id"] for r in rows if not self.holds(r["path"])]
        self._keep(here)
        roots = [r["path"] for r in self.db.all("SELECT path FROM folders")]
        moves, lost = [], 0
        for r in rows:
            if r["id"] in here:
                continue
            m = self.db.one("""SELECT m.* FROM moves m JOIN batches b ON b.id=m.batch_id WHERE b.mode='trash'
                               AND m.state='done' AND m.photo_id=? AND m.dst=? ORDER BY m.id DESC""", (r["id"], r["path"]))
            # A drive that is not plugged in must not get a new folder in its place.
            home = m and next((x for x in roots if m["src"].startswith(x.rstrip("/") + "/")), None)
            if m and (home is None or Path(home).is_dir()):
                moves.append(m)
            else:
                lost += 1
        restored, kept = self.sorter.put_back(moves, progress)
        for batch in {m["batch_id"] for m in moves}:
            self.sorter.settle(batch)
        self._sweep(m["dst"] for m in moves)
        return {"restored": restored + len(here), "kept": kept + lost}

    # for good

    def destroy(self, ids: Sequence[int], progress: Progress, stopped: Stopped) -> dict:
        """Erase photos straight from the library. They pass through the trash, so a stop half way loses nothing more."""
        ids = list(dict.fromkeys(ids))
        self.mark(ids)
        return self.erase(ids, progress, stopped)

    def erase(self, ids: Sequence[int] | None, progress: Progress, stopped: Stopped) -> dict:
        """Destroy the files and forget everything about them. Only ever touches files inside the trash folder."""
        self.collect(progress, stopped)                    # photos deleted a moment ago may still be on their way
        rows, done, failed, freed = self._rows(ids), 0, 0, 0
        batches = {r[0] for r in self.db.all("SELECT id FROM batches WHERE mode='trash' AND undone_at IS NULL")}
        try:
            for n, r in enumerate(rows, 1):
                if stopped():
                    raise Cancelled
                p = Path(r["path"])
                try:
                    if not self.holds(p):
                        raise OSError("The file is not in the trash folder")
                    p.unlink(missing_ok=True)
                except OSError:
                    failed += 1
                    continue
                self._forget(r["id"])
                done, freed = done + 1, freed + r["size"]
                progress(f"Deleting photos: {n:,} of {len(rows):,}", n / len(rows))
        finally:
            for b in batches:
                self.sorter.settle(b)
            self._sweep(r["path"] for r in rows)
        return {"done": done, "failed": failed, "bytes": freed}

    def _forget(self, photo_id: int) -> None:
        faces = [r[0] for r in self.db.all("SELECT id FROM faces WHERE photo_id=?", (photo_id,))]
        with self.db.tx() as c:
            c.execute("""UPDATE moves SET state='erased' WHERE photo_id=? AND state='done'
                         AND batch_id IN (SELECT id FROM batches WHERE mode='trash')""", (photo_id,))
            # The number may be given to a new photo later, and the journal must not mix the two up.
            c.execute("UPDATE moves SET photo_id=-photo_id WHERE photo_id=?", (photo_id,))
            c.execute("DELETE FROM photos WHERE id=?", (photo_id,))
        cache = self.paths.cache
        for p in (self.preview(photo_id), *(cache / "clips").glob(f"{photo_id}-*.mp4"),
                  *(cache / "faces" / f"{f % 256:02x}" / f"{f}.jpg" for f in faces)):
            p.unlink(missing_ok=True)

    def _sweep(self, paths) -> None:
        """Remove folders left empty inside the trash."""
        for folder in sorted({Path(p).parent for p in paths}, key=lambda d: -len(d.parts)):
            for d in (folder, *folder.parents):
                if self.folder not in d.parents:
                    break
                try:
                    d.rmdir()                              # succeeds only when empty
                except OSError:
                    break
