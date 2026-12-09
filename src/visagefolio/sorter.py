"""Filing photos into a folder per person: previewed, journalled, never overwriting, always undoable."""

from __future__ import annotations

import json
import os
import shutil
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from .config import COMPANION_EXTS, TINY
from .db import Database
from .learning import clean_name
from .library import Cancelled
from .weights import sha256

Progress = Callable[[str, float], None]
MODES = ("move", "copy")
LAYOUTS = {"person": "", "year": "%Y", "month": "%Y/%m %B"}      # sub-folders inside each person's folder


def sub_folder(src: Path, roots: list[str]) -> Path:
    """Where a photo sits within its library folder, so a photo that leaves keeps a recognisable place."""
    root = next((r for r in sorted(roots, key=len, reverse=True) if str(src).startswith(r.rstrip("/") + "/")), None)
    return Path(Path(root).name) / src.parent.relative_to(root) if root else Path(src.parent.name)


def reserve(folder: Path, name: str) -> Path:
    """Claim a free file name atomically by creating it empty. Existing files are never touched."""
    stem, ext = os.path.splitext(name)
    n = 1
    while True:
        p = folder / (name if n == 1 else f"{stem} ({n}){ext}")
        try:
            os.close(os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
            return p
        except FileExistsError:
            n += 1


def transfer(src: Path, dst: Path, keep_source: bool) -> None:
    """Move or copy onto a reserved placeholder. Across disks, the source goes only after the copy verifies."""
    if not keep_source and src.stat().st_dev == dst.parent.stat().st_dev:
        os.replace(src, dst)
        return
    tmp = dst.with_name(f".{dst.name}.part")
    try:
        shutil.copy2(src, tmp)
        with tmp.open("rb+") as f:
            os.fsync(f.fileno())
        if sha256(tmp) != sha256(src):
            raise OSError(f"The copy of {src.name} did not match the original")
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    if not keep_source:
        src.unlink()


def companions(photo: Path) -> list[Path]:
    """RAW twins, edits and metadata that belong to a photo: IMG_1.xmp, IMG_1.CR2, IMG_1.jpg.json."""
    return Neighbours().of(photo)


class Neighbours:
    """Companions of many photos, listing each folder once: some folders hold thousands of files."""

    def __init__(self) -> None:
        self._seen: dict[Path, dict[str, list[Path]]] = {}

    def of(self, photo: Path) -> list[Path]:
        folder = photo.parent
        if folder not in self._seen:
            by_stem: dict[str, list[Path]] = {}
            try:
                for name in os.listdir(folder):
                    stem, ext = os.path.splitext(name)
                    if ext.lower() in COMPANION_EXTS:
                        by_stem.setdefault(stem, []).append(folder / name)
            except OSError:
                pass
            self._seen[folder] = by_stem
        near = [p for key in {photo.stem, photo.name} for p in self._seen[folder].get(key, [])]
        return sorted(p for p in near if p != photo and p.is_file())


class Sorter:
    def __init__(self, db: Database) -> None:
        self.db = db

    def default_dest(self) -> str:
        saved = self.db.setting("dest")
        if saved:
            return saved
        first = self.db.value("SELECT path FROM folders ORDER BY id LIMIT 1")
        return str(Path(first) / "Sorted by person") if first else ""

    def check_dest(self, raw: str) -> Path:
        p = Path(raw).expanduser()
        if not raw.strip() or not p.is_absolute():
            raise ValueError("Choose a destination folder.")
        parent = p
        while not parent.exists():
            parent = parent.parent
        if not parent.is_dir() or not os.access(parent, os.W_OK):
            raise ValueError(f"VisageFolio cannot write to {parent}.")
        return p.resolve()

    def plan(self, people: list[int], mode: str, dest: str, layout: str = "person", videos: bool = True) -> dict:
        """What sorting would do, without touching anything.

        A photo showing several chosen people is moved to the first of them and copied for the others,
        because one file cannot sit in two folders.
        """
        if mode not in MODES:
            raise ValueError("mode must be move or copy")
        if layout not in LAYOUTS:
            raise ValueError("Unknown folder layout.")
        root = self.check_dest(dest)
        names = {r["id"]: r["name"] for r in self.db.all("SELECT id, name FROM people")}
        chosen = [p for p in dict.fromkeys(people) if p in names]
        if not chosen:
            raise ValueError("Choose at least one person.")
        marks = ",".join("?" * len(chosen))
        rows = self.db.all(
            f"""SELECT DISTINCT p.id, p.path, p.size, p.taken_at, p.duration, m.person_id FROM matches m
                JOIN faces f ON f.id=m.face_id JOIN photos p ON p.id=f.photo_id
                WHERE m.state='match' AND p.kind='library' AND p.status='ok' AND m.person_id IN ({marks})
                  {'' if videos else 'AND p.duration IS NULL'}
                ORDER BY p.id""", chosen)
        by_photo: dict[int, dict] = {}
        for r in rows:
            by_photo.setdefault(r["id"], {"path": r["path"], "size": r["size"], "taken": r["taken_at"],
                                          "video": r["duration"] is not None, "people": set()})["people"].add(
                r["person_id"])
        folder_of = {p: root / clean_name(names[p]) for p in names}
        by_folder = {f: p for p, f in folder_of.items()}

        def owner(path: Path) -> int | None:
            """Whose folder, or sub-folder of it, a file sits in."""
            return next((by_folder[d] for d in path.parents if d in by_folder), None)

        copied = {(r["photo_id"], owner(Path(r["dst"]))) for r in self.db.all(
            "SELECT photo_id, dst FROM moves WHERE action='copy' AND state='done'") if Path(r["dst"]).exists()}
        steps, already, missing = [], 0, 0
        for photo_id, info in by_photo.items():
            src = Path(info["path"])
            if not src.exists():
                missing += 1
                continue
            filed_for = owner(src)
            primary_free = filed_for is None               # already filed for someone: leave that copy there
            inside = time.strftime(LAYOUTS[layout], time.localtime(info["taken"])) if info["taken"] else "No date"
            for pid in (p for p in chosen if p in info["people"]):
                target = str(folder_of[pid] / inside if LAYOUTS[layout] else folder_of[pid])
                if filed_for == pid and mode == "move" and str(src.parent) != target:
                    steps.append({"photo_id": photo_id, "person_id": pid, "src": str(src), "folder": target,
                                  "action": "move", "size": info["size"]})      # same person, new arrangement
                    continue
                if filed_for == pid or (photo_id, pid) in copied:
                    already += 1
                    continue
                action = mode if primary_free else "copy"
                primary_free = primary_free and action == "copy" and mode == "copy"
                steps.append({"photo_id": photo_id, "person_id": pid, "src": str(src), "folder": target,
                              "action": action, "size": info["size"]})
        # Copies are made before the move that takes the original away.
        steps.sort(key=lambda s: (s["photo_id"], s["action"] == "move"))
        return {
            "steps": steps, "dest": str(root), "mode": mode, "already": already, "missing": missing,
            "moves": sum(s["action"] == "move" for s in steps), "copies": sum(s["action"] == "copy" for s in steps),
            "videos": sum(by_photo[s["photo_id"]]["video"] for s in steps), "copy_bytes": sum(s["size"] for s in steps if s["action"] == "copy"),
            "per_person": [{"id": p, "name": names[p], "folder": str(folder_of[p]),
                            "count": sum(s["person_id"] == p for s in steps)} for p in chosen],
        }

    def open_batch(self, mode: str, dest: Path | str, names: list[str]) -> int:
        return self.db.run("INSERT INTO batches(created_at, mode, dest, people) VALUES (?,?,?,?)",
                           (time.time(), mode, str(dest), json.dumps(names)))

    def run(self, people: list[int], mode: str, dest: str, progress: Progress,
            stopped: Callable[[], bool], layout: str = "person", videos: bool = True) -> dict:
        plan = self.plan(people, mode, dest, layout, videos)
        self.db.set_setting("dest", plan["dest"])
        self.db.set_setting("layout", layout)
        if not plan["steps"]:
            return {"batch": None, "done": 0, "failed": 0, "already": plan["already"]}
        out = self._file(plan, mode, [p["name"] for p in plan["per_person"]], progress, stopped)
        return {**out, "already": plan["already"]}

    def file(self, ids: list[int], mode: str, dest: str, progress: Progress, stopped: Callable[[], bool]) -> dict:
        """Copy or move hand-picked photos into one folder."""
        if mode not in MODES:
            raise ValueError("mode must be move or copy")
        root = self.check_dest(dest)
        steps = []
        for i in dict.fromkeys(ids):
            r = self.db.one("SELECT path, size FROM photos WHERE id=? AND kind='library' AND status='ok'", (i,))
            if r and Path(r["path"]).parent != root:
                steps.append({"photo_id": i, "src": r["path"], "folder": str(root), "action": mode, "size": r["size"]})
        if not steps:
            return {"batch": None, "done": 0, "failed": 0}
        plan = {"steps": steps, "dest": str(root), "copy_bytes": sum(s["size"] for s in steps if mode == "copy")}
        return self._file(plan, mode, ["Selected photos"], progress, stopped)

    def _file(self, plan: dict, mode: str, names: list[str], progress: Progress, stopped: Callable[[], bool]) -> dict:
        steps = plan["steps"]
        free = shutil.disk_usage(next(p for p in [Path(plan["dest"]), *Path(plan["dest"]).parents] if p.exists())).free
        if plan["copy_bytes"] > free * 0.98:
            raise ValueError("There is not enough free space at the destination for the copies.")
        batch = self.open_batch(mode, plan["dest"], names)
        beside = Neighbours()
        tally: Counter[str] = Counter()
        for i, s in enumerate(steps):
            if stopped():
                raise Cancelled
            src = Path(s["src"])
            extra = beside.of(src)
            ok = self.step(batch, s["photo_id"], s["action"], src, Path(s["folder"]))
            tally["done" if ok else "failed"] += 1
            if ok:
                for c in extra:
                    self.step(batch, None, s["action"], c, Path(s["folder"]), stem=ok.name if c.stem == src.name else ok.stem)
            progress(f"Filing photos: {i + 1:,} of {len(steps):,}", (i + 1) / len(steps))
        return {"batch": batch, "done": tally["done"], "failed": tally["failed"]}

    def step(self, batch: int, photo_id: int | None, action: str, src: Path, folder: Path,
             stem: str | None = None, status: str = "ok") -> Path | None:
        """Journal, act, confirm. Every state a crash could leave behind is resolved by recover()."""
        move_id = 0
        dst: Path | None = None
        try:
            st = src.stat()
            folder.mkdir(parents=True, exist_ok=True)
            dst = reserve(folder, f"{stem}{src.suffix}" if stem else src.name)
            move_id = self.db.run(
                """INSERT INTO moves(batch_id,photo_id,action,src,dst,size,mtime,state)
                   VALUES (?,?,?,?,?,?,?,'pending')""",
                (batch, photo_id, action, str(src), str(dst), st.st_size, st.st_mtime))
            transfer(src, dst, keep_source=action == "copy")
            self._finish(move_id, photo_id, action, dst, status)
            return dst
        except OSError as e:
            if dst and dst.exists() and dst.stat().st_size == 0 and src.exists() and src.stat().st_size > 0:
                dst.unlink()
            if move_id:
                self.db.run("UPDATE moves SET state='failed', error=? WHERE id=?", (str(e)[:300], move_id))
            else:
                self.db.run("""INSERT INTO moves(batch_id,photo_id,action,src,dst,size,mtime,state,error)
                               VALUES (?,?,?,?,?,0,0,'failed',?)""",
                            (batch, photo_id, action, str(src), str(dst or folder), str(e)[:300]))
            return None

    def _finish(self, move_id: int, photo_id: int | None, action: str, dst: Path, status: str = "ok") -> None:
        with self.db.tx() as c:
            c.execute("UPDATE moves SET state='done' WHERE id=?", (move_id,))
            if photo_id is not None and action == "move":
                c.execute("DELETE FROM photos WHERE path=? AND id<>?", (str(dst), photo_id))
                # A photo deleted while it was being filed stays deleted.
                c.execute("""UPDATE photos SET path=?, status=CASE WHEN status IN ('trash','hidden','vault') THEN status ELSE ? END
                             WHERE id=?""", (str(dst), status, photo_id))

    def recover(self) -> int:
        """Settle steps that were interrupted by a crash or power cut."""
        rows = self.db.all("""SELECT m.*, b.mode FROM moves m JOIN batches b ON b.id=m.batch_id
                              WHERE m.state='pending'""")
        for r in rows:
            src, dst = Path(r["src"]), Path(r["dst"])
            dst.with_name(f".{dst.name}.part").unlink(missing_ok=True)
            complete = dst.exists() and dst.stat().st_size == r["size"]
            if complete and src.exists() and r["action"] == "move":
                if r["size"] and sha256(src) == sha256(dst):
                    src.unlink()
                else:
                    complete = False
            if complete and (r["size"] or not src.exists()):
                self._finish(r["id"], r["photo_id"], r["action"], dst, r["mode"] if r["mode"] in ("aside", "trash") else "ok")
                continue
            if dst.exists() and dst.stat().st_size == 0 and src.exists():
                dst.unlink()
            self.db.run("UPDATE moves SET state='failed', error='Interrupted' WHERE id=?", (r["id"],))
        return len(rows)

    def undo(self, batch: int, progress: Progress) -> dict:
        """Put every moved file back and remove copies that are still exactly as they were made."""
        rows = self.db.all("SELECT * FROM moves WHERE batch_id=? AND state='done' ORDER BY id DESC", (batch,))
        restored, kept = self.put_back(rows, progress)
        top = Path(self.db.value("SELECT dest FROM batches WHERE id=?", (batch,)) or "/")
        for folder in sorted({Path(r["dst"]).parent for r in rows}, key=lambda d: -len(d.parts)):
            for d in (folder, *folder.parents):
                if d != top and top not in d.parents:
                    break
                try:
                    d.rmdir()                            # succeeds only when empty
                except OSError:
                    break
        self.settle(batch)
        return {"restored": restored, "kept": kept}

    def settle(self, batch: int) -> None:
        """Close a batch once nothing in it can be put back any more."""
        if not self.db.value("SELECT COUNT(*) FROM moves WHERE batch_id=? AND state='done'", (batch,)):
            self.db.run("UPDATE batches SET undone_at=? WHERE id=?", (time.time(), batch))

    def put_back(self, rows: list, progress: Progress) -> tuple[int, int]:
        """Reverse finished steps. Returns how many were reversed and how many had to stay."""
        restored = kept = 0
        for i, r in enumerate(rows):
            src, dst = Path(r["src"]), Path(r["dst"])
            try:
                if r["action"] == "copy":
                    if dst.exists():
                        st = dst.stat()
                        if st.st_size != r["size"] or abs(st.st_mtime - r["mtime"]) > 2:
                            kept += 1                    # edited since: the user's work, leave it
                            continue
                        dst.unlink()
                else:
                    if not dst.exists():
                        kept += 1
                        continue
                    src.parent.mkdir(parents=True, exist_ok=True)
                    back = reserve(src.parent, src.name)
                    try:
                        transfer(dst, back, keep_source=False)
                    except OSError:
                        if back.exists() and back.stat().st_size == 0 and dst.exists():
                            back.unlink()
                        raise
                    if r["photo_id"] is not None:
                        with self.db.tx() as c:
                            c.execute("DELETE FROM photos WHERE path=? AND id<>?", (str(back), r["photo_id"]))
                            c.execute("""UPDATE photos SET path=?, binned_at=NULL,
                                         status=CASE WHEN status IN ('hidden','vault') THEN status
                                         WHEN duration IS NULL AND max(width, height)<=?
                                         THEN 'tiny' ELSE 'ok' END WHERE id=?""", (str(back), TINY, r["photo_id"]))
                self.db.run("UPDATE moves SET state='undone' WHERE id=?", (r["id"],))
                restored += 1
            except OSError as e:
                kept += 1
                self.db.run("UPDATE moves SET error=? WHERE id=?", (f"Undo failed: {e}"[:300], r["id"]))
            progress(f"Putting photos back: {i + 1:,} of {len(rows):,}", (i + 1) / len(rows))
        return restored, kept

    def history(self) -> list[dict]:
        rows = self.db.all(
            """SELECT b.*, SUM(m.photo_id IS NOT NULL AND m.state='done') done,
                      SUM(m.photo_id IS NOT NULL AND m.state='failed') failed,
                      SUM(m.photo_id IS NOT NULL AND m.state='undone') undone
               FROM batches b LEFT JOIN moves m ON m.batch_id=b.id
               WHERE b.mode<>'trash' GROUP BY b.id ORDER BY b.id DESC LIMIT 50""")
        return [{**dict(r), "people": json.loads(r["people"])} for r in rows]
