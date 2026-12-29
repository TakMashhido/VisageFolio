"""The cards in the vault: albums made by hand, and people who are hidden from the People page.

A hidden person leaves nothing readable behind. Their name, reference photos, trained models and the answers given about
them are encrypted into one card, and only then removed from the library. Putting the card back undoes all of it."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from . import seal
from .learning import clean_name
from .library import Library, walk_images
from .sorter import Progress
from .vault import ROOM, Vault, drop_previews

if TYPE_CHECKING:
    from .learning import Learner

NEAR = 0.03                                          # how far a face may shift, as a part of the photo, and still be the same one
CORNERS = ("x1", "y1", "x2", "y2")


class Cards:
    def __init__(self, vault: Vault, learner: Learner, library: Library) -> None:
        self.vault, self.learner, self.library = vault, learner, library
        self.db, self.paths = vault.db, learner.paths

    # into the vault

    def notes(self, pid: int) -> dict:
        """What would be lost once photos leave the library: the answers about them, and the face on the card."""
        folder = self.learner.person_dir(pid)
        answers = []
        for r in self.db.all("""SELECT l.value, l.source, l.created_at, p.path, p.kind, f.x1, f.y1, f.x2, f.y2, f.at
                                FROM labels l JOIN faces f ON f.id=l.face_id JOIN photos p ON p.id=f.photo_id
                                WHERE l.person_id=?""", (pid,)):
            ref = r["kind"] == "reference"
            answers.append({"path": os.path.relpath(r["path"], folder) if ref else r["path"], "ref": ref, "value": r["value"],
                            "source": r["source"], "when": r["created_at"], "at": r["at"], "box": [r[k] for k in CORNERS]})
        face = None
        if (cover := self.learner.cover(pid)) is not None:
            shown = self.paths.cache / "faces" / f"{cover % 256:02x}" / f"{cover}.jpg"
            face = shown.read_bytes() if shown.exists() else self.db.value("SELECT jpg FROM crops WHERE face_id=?", (cover,))
        return {"answers": answers, "face": face}

    def check(self, pid: int) -> list[Path]:
        """The files that belong to a person. Raises when they could not all be moved."""
        folder = self.learner.person_dir(pid)
        if folder.is_symlink():
            raise ValueError("This person's folder is a link to another place, so it cannot be moved into the vault.")
        found = sorted(folder.rglob("*")) if folder.is_dir() else []
        if any(p.is_symlink() for p in found):
            raise ValueError("This person's folder holds links to files somewhere else. Remove those first.")
        if any(d.is_dir() and not os.access(d, os.W_OK) for d in (folder, *found)):
            raise ValueError("This person's folder cannot be changed, so the card cannot move.")
        return [p for p in found if p.is_file()]

    def hide(self, pid: int, notes: dict, main: bytes, progress: Progress) -> int:
        """Encrypt everything about a person into a card. Returns how many of their files could not be erased."""
        files = self.check(pid)
        p = self.db.one("SELECT * FROM people WHERE id=?", (pid,))
        folder = self.learner.person_dir(pid)
        heads = self.db.all("SELECT * FROM heads WHERE person_id=? ORDER BY version", (pid,))
        models = {h["version"]: self.paths.heads / h["file"] for h in heads}
        if shutil.disk_usage(self.vault.root).free < sum(f.stat().st_size for f in files) + ROOM:
            raise ValueError("There is not enough free space to encrypt the reference photos.")
        made: list[dict] = []

        def shut(path: Path, **more) -> dict:
            made.append({**self.vault._seal(path, main), **more})
            return made[-1]

        try:
            refs = []
            for n, f in enumerate(files, 1):
                progress(f"Encrypting reference photos: {n:,} of {len(files):,}", 0.9 * n / len(files))
                refs.append(shut(f, rel=str(f.relative_to(folder))))
            kept = [{**{k: h[k] for k in ("version", "created_at", "auto", "review", "metrics", "labels_used")},
                     "file": shut(models[h["version"]])} for h in heads if models[h["version"]].exists()]
            # What was noted before photos moved out counts too: their answers have left the library by now.
            answers = {(a["path"], a["ref"], a["at"], *a["box"]): a for a in [*notes["answers"], *self.notes(pid)["answers"]]}
            person = {"name": p["name"], "created_at": p["created_at"], "strictness": p["strictness"],
                      "pinned_at": p["pinned_at"], "refs": refs, "heads": kept, "answers": list(answers.values())}
            spare = self.vault.keep_person(p["name"], person, notes["face"], main)
        except BaseException:
            for f in made:
                self.vault._file(f["id"]).unlink(missing_ok=True)
            raise
        for f in spare:
            self.vault._file(f["id"]).unlink(missing_ok=True)
        left = 0
        for f in files:
            try:
                seal.wipe(f)
            except OSError:
                left += 1
        for d in sorted((d for d in [folder, *folder.rglob("*")] if d.is_dir()), key=lambda d: -len(d.parts)):
            try:
                d.rmdir()                                  # succeeds only when empty
            except OSError:
                pass
        self._forget(pid, p["name"], folder, files, list(models.values()))
        progress("Matching faces", 0.95)
        self.learner.match()
        self.library.cluster(progress)
        return left

    def _forget(self, pid: int, name: str, folder: Path, files: list[Path], models: list[Path]) -> None:
        prefix = str(folder) + "/"
        self.db.conn.execute("PRAGMA secure_delete=ON")
        try:
            for r in self.db.all("SELECT id FROM photos WHERE kind='reference' AND substr(path,1,?)=?", (len(prefix), prefix)):
                self.vault.trash._forget(r["id"])
            with self.db.tx() as c:
                c.execute("DELETE FROM people WHERE id=?", (pid,))
                c.execute("DELETE FROM activity WHERE kind='train' AND title=?", (f"Learning {name}",))
                for b in c.execute("SELECT id, people FROM batches").fetchall():
                    if name in (names := json.loads(b["people"])):
                        c.execute("UPDATE batches SET people=? WHERE id=?", (json.dumps([x for x in names if x != name]), b["id"]))
        finally:
            self.db.conn.execute("PRAGMA secure_delete=OFF")
            self.db.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        for m in models:
            if m.exists():
                seal.wipe(m)
        for f in files:
            drop_previews(f)

    # and back

    def can_return(self, album: str, main: bytes) -> None:
        person = self.vault.person(album, main)
        if person and self.db.one("SELECT 1 FROM people WHERE name=?", (clean_name(person["name"]),)):
            raise ValueError(f"There is someone called “{person['name']}” in People already. Rename one of the two first.")

    def show(self, album: str, main: bytes, progress: Progress) -> bool:
        """Put a hidden person back in People. Their photos go back separately, and should go first."""
        person = self.vault.person(album, main)
        if person is None:
            return False
        self.can_return(album, main)
        name = clean_name(person["name"])
        if shutil.disk_usage(self.paths.people).free < sum(f["size"] for f in person["refs"]) + ROOM:
            raise ValueError("There is not enough free space for the reference photos.")
        folder, part = self.paths.people / name, self.paths.people / f".{uuid.uuid4().hex}"
        if folder.exists() and any(folder.iterdir()):
            raise ValueError(f"The folder {folder} is in the way.")
        models: list[Path] = []
        try:
            part.mkdir()
            for n, f in enumerate(person["refs"], 1):
                progress(f"Putting reference photos back: {n:,} of {len(person['refs']):,}", 0.5 * n / len(person["refs"]))
                dst = part / f["rel"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():                           # two photos met here when a card was made twice
                    dst = dst.with_name(f"{dst.stem} {f['id'][:6]}{dst.suffix}")
                self.vault.unseal(f, dst, main)
            with self.db.tx() as c:
                pid = c.execute("INSERT INTO people(name, created_at, strictness, pinned_at) VALUES (?,?,?,?)",
                                (name, person["created_at"], person["strictness"], person["pinned_at"])).lastrowid
                for h in person["heads"]:
                    models.append(self.paths.heads / f"{pid}-v{h['version']}.pt")
                    self.vault.unseal(h["file"], models[-1], main)
                    c.execute("""INSERT INTO heads(person_id,version,created_at,file,auto,review,metrics,labels_used)
                                 VALUES (?,?,?,?,?,?,?,?)""", (pid, h["version"], h["created_at"], models[-1].name, h["auto"],
                                                               h["review"], h["metrics"], h["labels_used"]))
                if folder.exists():
                    folder.rmdir()
                part.rename(folder)
        except BaseException:
            shutil.rmtree(part, ignore_errors=True)        # ours alone; the vault still has everything
            for m in models:
                m.unlink(missing_ok=True)
            raise
        # Everything is on disk again, so the card can let go of it.
        for f in self.vault.drop_person(album, main):
            self.vault._file(f["id"]).unlink(missing_ok=True)
        self.library.index(list(walk_images(folder)), "reference", progress)
        self._answer(pid, folder, person["answers"])
        self.learner.pick_reference_faces(pid)
        progress("Matching faces", 0.95)
        self.learner.match()
        self.library.cluster(progress)
        return True

    def _answer(self, pid: int, folder: Path, answers: list[dict]) -> None:
        """Give the answers back to the same faces in the same photos, where those are here again."""
        faces: dict[str, list[sqlite3.Row]] = {}
        with self.db.tx() as c:
            for a in answers:
                path = str(folder / a["path"]) if a["ref"] else a["path"]
                if path not in faces:
                    faces[path] = c.execute("SELECT f.* FROM faces f JOIN photos p ON p.id=f.photo_id WHERE p.path=?",
                                            (path,)).fetchall()
                f = next((f for f in faces[path] if f["at"] == a["at"]
                          and all(abs(f[k] - b) < NEAR for k, b in zip(CORNERS, a["box"], strict=True))), None)
                if f is None or (a["value"] == 1 and c.execute("SELECT 1 FROM labels WHERE face_id=? AND value=1", (f["id"],)).fetchone()):
                    continue                               # not here, or somebody else's by now
                c.execute("INSERT OR IGNORE INTO labels VALUES (?,?,?,?,?)", (pid, f["id"], a["value"], a["source"], a["when"]))
