"""A locked place for private photos. Files, previews, names, dates and album names are all encrypted on disk.

Moving a photo in follows one rule: the original goes only after its encrypted copy has been written, read back,
decrypted and found identical. After that everything the library knew about it goes too: previews, face pictures,
descriptions, text and file names. The main key exists only in memory, and only while the vault is open."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import shutil
import sqlite3
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

from . import seal
from .config import Paths
from .db import Database
from .library import Cancelled, Library, is_video
from .sorter import Neighbours, Progress, Sorter, reserve
from .trash import Stopped, Trash
from .vision import encode_jpeg, load_image, shrink
from .weights import sha256

log = logging.getLogger("visagefolio.vault")
IDLE = 300                                           # seconds without use until the vault locks itself
ROOM = 200 << 20                                     # disk space that must stay free
SHORTEST = 8                                         # characters in a password
SCHEMA = """
CREATE TABLE IF NOT EXISTS keys (slot TEXT PRIMARY KEY, wrapped TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS items (id TEXT PRIMARY KEY, meta BLOB NOT NULL, thumb BLOB);
"""
CARDS = "CREATE TABLE IF NOT EXISTS cards (id TEXT PRIMARY KEY, meta BLOB NOT NULL, face BLOB)"    # vaults made before 1.8 lack it


class Locked(Exception):
    """The vault is not open for whoever asked."""


def album_name(raw: str) -> str:
    name = " ".join(raw.split())[:80]
    if not name:
        raise ValueError("Give the album a name.")
    return name


def drop_previews(path: Path) -> None:
    """Remove the pictures of this file that the desktop's file manager keeps for itself."""
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "thumbnails"
    if not base.is_dir():
        return
    for safe in ("/!$&'()*+,:=@~", "/!$&'()*+,;:=@~", "/"):         # file managers do not agree on what to escape
        name = hashlib.md5(f"file://{quote(str(path), safe=safe)}".encode(), usedforsecurity=False).hexdigest() + ".png"
        for size in ("normal", "large", "x-large", "xx-large"):
            (base / size / name).unlink(missing_ok=True)


class Vault:
    def __init__(self, db: Database, paths: Paths, trash: Trash, sorter: Sorter, library: Library) -> None:
        self.db, self.trash, self.sorter, self.library = db, trash, sorter, library
        self.root = paths.home / "vault"
        self._lock = threading.RLock()
        self._main: bytes | None = None
        self._token = ""
        self._items: dict[str, dict] = {}
        self._cards: dict[str, dict] = {}                    # albums that stay when empty, and hidden people; by id
        self._timer: threading.Timer | None = None
        self.waiting: dict[str, list[int]] = {}              # photos of each move that has not ended, by the job's key

    # storage

    @contextmanager
    def _store(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            c = sqlite3.connect(self.root / "vault.db", timeout=30)
            try:
                c.execute("PRAGMA synchronous=FULL")       # an original is erased on the strength of what is written here
                with c:
                    yield c
            finally:
                c.close()

    def _file(self, name: str) -> Path:
        return self.root / "files" / name[:2] / name

    @property
    def exists(self) -> bool:
        return (self.root / "vault.db").is_file()

    @property
    def unlocked(self) -> bool:
        return self._main is not None

    # opening and locking

    def create(self, password: str) -> tuple[str, str]:
        """Make the vault. Returns what opens it for this browser, and the recovery code, which is never shown again."""
        self._check(password)
        with self._lock:
            if self.exists:
                raise ValueError("There is a vault already.")
            main, code = os.urandom(32), seal.new_code()
            wrapped = [("password", seal.wrap(main, password, "password")), ("code", seal.wrap(main, code, "code"))]
            (self.root / "files").mkdir(parents=True, exist_ok=True)
            os.chmod(self.root, 0o700)
            new = self.root / "new.db"
            new.unlink(missing_ok=True)
            c = sqlite3.connect(new)
            with c:
                c.executescript(SCHEMA)
                c.executemany("INSERT INTO keys VALUES (?,?)", wrapped)
            c.close()
            os.replace(new, self.root / "vault.db")
            return self._enter(main), code

    @staticmethod
    def _check(password: str) -> None:
        if len(password) < SHORTEST:
            raise ValueError(f"Use at least {SHORTEST} characters for the password.")

    def _try(self, slot: str, secret: str) -> bytes | None:
        with self._lock:                                   # one guess at a time
            if not self.exists:
                raise ValueError("There is no vault yet.")
            with self._store() as c:
                stored = c.execute("SELECT wrapped FROM keys WHERE slot=?", (slot,)).fetchone()[0]
            return seal.unwrap(stored, secret, slot)

    def open(self, password: str) -> str:
        main = self._try("password", password)
        if main is None:
            raise ValueError("That password is not right.")
        return self._enter(main)

    def recover(self, code: str, password: str) -> str:
        self._check(password)
        main = self._try("code", seal.plain_code(code))
        if main is None:
            raise ValueError("That recovery code is not right.")
        self._set_password(main, password)
        return self._enter(main)

    def change_password(self, old: str, new: str) -> None:
        self._check(new)
        main = self._try("password", old)
        if main is None:
            raise ValueError("The current password is not right.")
        self._set_password(main, new)

    def _set_password(self, main: bytes, password: str) -> None:
        wrapped = seal.wrap(main, password, "password")
        with self._store() as c:
            c.execute("UPDATE keys SET wrapped=? WHERE slot='password'", (wrapped,))

    def _enter(self, main: bytes) -> str:
        with self._lock:
            with self._store() as c:
                c.execute(CARDS)
                rows = c.execute("SELECT id, meta FROM items").fetchall()
            self._cards = self._read_cards(main)
            self._items = {i: json.loads(seal.opened(main, m, f"meta {i}")) for i, m in rows}
            self._main, self._token = main, secrets.token_urlsafe(32)
            self.touch()
            return self._token

    def lock(self) -> None:
        with self._lock:
            self._main, self._token, self._items, self._cards = None, "", {}, {}
            if self._timer:
                self._timer.cancel()
                self._timer = None

    def touch(self) -> None:
        """Somebody is using it: start counting again."""
        with self._lock:
            if self._timer:
                self._timer.cancel()
            self._timer = threading.Timer(IDLE, self.lock)
            self._timer.daemon = True
            self._timer.start()

    def is_open(self, token: str | None) -> bool:
        with self._lock:
            return self._main is not None and bool(token) and hmac.compare_digest(str(token).encode(), self._token.encode())

    def key(self, token: str | None) -> bytes:
        with self._lock:
            if not self.is_open(token):
                raise Locked
            self.touch()
            return self._main

    # what is inside

    def overview(self) -> dict:
        with self._lock:
            albums: dict[str, dict] = {}

            def album(name: str) -> dict:
                return albums.setdefault(name, {"name": name, "count": 0, "videos": 0, "covers": [], "card": None, "person": False})

            for i, card in self._cards.items():
                album(card["name"]).update(card=i, person="person" in card)
            for m in self.items():
                a = album(m["album"])
                a["count"] += 1
                a["videos"] += m["d"] is not None
                if len(a["covers"]) < 4:
                    a["covers"].append(m["id"])
            return {"albums": sorted(albums.values(), key=lambda a: a["name"].casefold()), "total": len(self._items),
                    "bytes": sum(f["size"] for m in self._items.values() for f in m["files"])}

    def items(self, album: str | None = None) -> list[dict]:
        with self._lock:
            found = [{"id": i, "name": m["files"][0]["name"], "album": m["album"], "t": m["taken"], "w": m["w"], "h": m["h"],
                      "d": m["d"], "size": m["files"][0]["size"], "path": m["path"], "more": len(m["files"]) - 1}
                     for i, m in self._items.items() if album is None or m["album"] == album]
        return sorted(found, key=lambda m: (-(m["t"] or 0), m["name"]))

    def meta(self, item: str) -> dict:
        with self._lock:
            return self._items[item]

    def thumb(self, item: str, main: bytes) -> bytes | None:
        self.meta(item)
        with self._store() as c:
            row = c.execute("SELECT thumb FROM items WHERE id=?", (item,)).fetchone()
        return seal.opened(main, row[0], f"thumb {item}") if row and row[0] else None

    def content(self, item: str, main: bytes) -> seal.Sealed:
        f = self.meta(item)["files"][0]
        return seal.Sealed(self._file(f["id"]), main, f["id"], f["size"])

    def _write(self, main: bytes, changed: dict[str, dict]) -> None:
        with self._store() as c:
            c.executemany("UPDATE items SET meta=? WHERE id=?",
                          [(seal.shut(main, json.dumps(m).encode(), f"meta {i}"), i) for i, m in changed.items()])
            self._items.update(changed)

    def set_album(self, ids: Sequence[str], album: str, main: bytes) -> int:
        album = album_name(album)
        with self._lock:
            changed = {i: {**self._items[i], "album": album} for i in ids if i in self._items}
            self._write(main, changed)
        return len(changed)

    def rename_album(self, old: str, new: str, main: bytes) -> int:
        """Give an album or a person another name. A name that is taken joins the two."""
        new = album_name(new)
        with self._lock:
            i, there = self._card(old), self._card(new)
            if i and i != there:
                card, other = self._cards[i], self._cards.get(there, {})
                if "person" in card and "person" in other:
                    raise ValueError(f"“{new}” is someone else. Two people cannot share a card.")
                if "person" in other:
                    self._drop_card(i)
                else:
                    joins = there or any(m["album"] == new for m in self._items.values())
                    if "person" in card and not joins:     # joining an album does not change who somebody is
                        card = {**card, "person": {**card["person"], "name": new}}
                    self._save_card(i, {**card, "name": new}, main)
                    if there:
                        self._drop_card(there)
            return self.set_album([i for i, m in self._items.items() if m["album"] == old], new, main)

    # cards: albums that stay when they are empty, and people hidden from the People page

    def _read_cards(self, main: bytes) -> dict[str, dict]:
        with self._store() as c:
            rows = c.execute("SELECT id, meta FROM cards").fetchall()
        return {i: json.loads(seal.opened(main, m, f"card {i}")) for i, m in rows}

    def _card(self, name: str) -> str | None:
        return next((i for i, c in self._cards.items() if c["name"] == name), None)

    def _save_card(self, card: str, meta: dict, main: bytes, face: bytes | None = None) -> None:
        with self._store() as c:
            c.execute("INSERT OR IGNORE INTO cards VALUES (?,x'',NULL)", (card,))
            c.execute("UPDATE cards SET meta=? WHERE id=?", (seal.shut(main, json.dumps(meta).encode(), f"card {card}"), card))
            if face:
                c.execute("UPDATE cards SET face=? WHERE id=?", (seal.shut(main, face, f"face {card}"), card))
        if self._main is not None:
            self._cards[card] = meta

    def _drop_card(self, card: str) -> None:
        with self._store() as c:
            c.execute("DELETE FROM cards WHERE id=?", (card,))
        self._cards.pop(card, None)

    def new_album(self, name: str, main: bytes) -> str:
        name = album_name(name)
        with self._lock:
            if any(a["name"].casefold() == name.casefold() for a in self.overview()["albums"]):
                raise ValueError(f"There is already a card called “{name}”.")
            self._save_card(uuid.uuid4().hex, {"name": name, "added": time.time()}, main)
        return name

    def remove_album(self, name: str) -> None:
        """Only an album that holds nothing can go; photos and people have their own way out."""
        with self._lock:
            i = self._card(name)
            if any(m["album"] == name for m in self._items.values()) or (i and "person" in self._cards[i]):
                raise ValueError("Take everything out of this card first.")
            if i:
                self._drop_card(i)

    def face(self, card: str, main: bytes) -> bytes | None:
        with self._store() as c:
            row = c.execute("SELECT face FROM cards WHERE id=?", (card,)).fetchone()
        return seal.opened(main, row[0], f"face {card}") if row and row[0] else None

    def person(self, album: str, main: bytes) -> dict | None:
        """The hidden person on this card. Read from disk, because the vault may have locked while a job runs."""
        return next((c["person"] for c in self._read_cards(main).values() if c["name"] == album and "person" in c), None)

    def inside(self, album: str, main: bytes) -> list[str]:
        """Every photo of this album, also read from disk."""
        with self._store() as c:
            rows = c.execute("SELECT id, meta FROM items").fetchall()
        return [i for i, m in rows if json.loads(seal.opened(main, m, f"meta {i}"))["album"] == album]

    def keep_person(self, name: str, person: dict, face: bytes | None, main: bytes) -> list[dict]:
        """Store a person on the card with their name. Returns sealed files that are not needed, for the caller to delete."""
        with self._lock:
            cards = self._read_cards(main)
            i = next((i for i, c in cards.items() if c["name"] == name), None)
            card = cards.get(i) or {"name": name, "added": time.time()}
            spare = []
            if old := card.get("person"):                  # an earlier move was cut short, or the name came back
                have = {(f["rel"], f["sha"]) for f in old["refs"]}
                spare = [f for f in person["refs"] if (f["rel"], f["sha"]) in have]
                if person["heads"]:
                    spare += [h["file"] for h in old["heads"]]
                person = {**person, "heads": person["heads"] or old["heads"], "answers": [*person["answers"], *old["answers"]],
                          "refs": old["refs"] + [f for f in person["refs"] if (f["rel"], f["sha"]) not in have]}
            self._save_card(i or uuid.uuid4().hex, {**card, "person": person}, main, face)
        return spare

    def drop_person(self, album: str, main: bytes) -> list[dict]:
        """Take the person off a card. Returns their sealed files. A card without photos goes too."""
        with self._lock:
            i, card = next((i, c) for i, c in self._read_cards(main).items() if c["name"] == album and "person" in c)
            person = card.pop("person")
            if self.inside(album, main):
                self._save_card(i, card, main)
                with self._store() as c:
                    c.execute("UPDATE cards SET face=NULL WHERE id=?", (i,))
            else:
                self._drop_card(i)
        return [*person["refs"], *(h["file"] for h in person["heads"])]

    # moving photos in

    def mark(self, ids: Sequence[int]) -> list[int]:
        """Take photos off the page now. put() moves them when its turn comes, and release() undoes this."""
        out = []
        with self.db.tx() as c:
            for i in dict.fromkeys(ids):
                if c.execute("""UPDATE photos SET status='vault' WHERE id=? AND kind='library'
                                AND status IN ('ok','tiny')""", (i,)).rowcount:
                    out.append(i)
        return out

    def release(self, ids: Sequence[int] | None = None) -> None:
        """Photos that were marked but not moved return to the library. One whose original is already gone was safely
        inside when the app stopped, so what is left of it in the library goes now."""
        rows = self.db.all("SELECT id, path FROM photos WHERE status='vault'")
        wanted = None if ids is None else set(ids)
        back = []
        for r in rows:
            if wanted is not None and r["id"] not in wanted:
                continue
            p = Path(r["path"])
            if p.exists() or not p.parent.is_dir():        # an unplugged drive proves nothing
                back.append(r["id"])
            else:
                self._forget(r["id"], [p])
        self.trash._keep(back, "vault")

    def around(self, ids: Sequence[int]) -> dict:
        """How many identical files, and how many other versions, these photos have elsewhere."""
        return {"same": sum(len(v) for v in self._same_size(ids).values()), "versions": len(self.versions(ids))}

    def versions(self, ids: Sequence[int]) -> list[int]:
        """The same pictures in another size or quality, as the last search for duplicates found them."""
        mine = set(ids)
        found: set[int] = set()
        for i in mine:
            found |= {r[0] for r in self.db.all(
                """SELECT t.photo_id FROM twins t JOIN photos p ON p.id=t.photo_id AND p.status='ok' WHERE t.kind='low'
                   AND t.grp IN (SELECT grp FROM twins WHERE kind='low' AND photo_id=?)""", (i,))}
        return sorted(found - mine)

    def _same_size(self, ids: Sequence[int]) -> dict[int, list[tuple[int | None, str]]]:
        """Files that may be copies of these photos: the same number of bytes, and the same measurements where known."""
        mine, shapes, paths = set(ids), defaultdict(set), set()
        for i in mine:
            if r := self.db.one("SELECT size, width, height, path FROM photos WHERE id=?", (i,)):
                shapes[r["size"]].add((r["width"], r["height"]))
                paths.add(r["path"])
        found: dict[int, list] = defaultdict(list)
        for r in self.db.all("SELECT id, path, size, width, height FROM photos WHERE status<>'missing'"):
            if r["size"] in shapes and r["id"] not in mine and (r["width"] is None or (r["width"], r["height"]) in shapes[r["size"]]):
                found[r["size"]].append((r["id"], r["path"]))
                paths.add(r["path"])
        for r in self.db.all("SELECT dst, size FROM moves WHERE action='copy' AND state='done'"):
            if r["size"] in shapes and r["dst"] not in paths and os.path.exists(r["dst"]):
                found[r["size"]].append((None, r["dst"]))
        return found

    def put(self, ids: Sequence[int], album: str, copies: bool, main: bytes, progress: Progress, stopped: Stopped) -> dict:
        ids, done, failed, erased, left, why = list(dict.fromkeys(ids)), 0, 0, 0, 0, ""
        likely = self._same_size(ids) if copies else {}
        near = Neighbours()
        self.db.conn.execute("PRAGMA secure_delete=ON")    # blank what the database deletes, too
        try:
            for n, i in enumerate(ids, 1):
                if stopped():
                    raise Cancelled
                r = self.db.one("SELECT * FROM photos WHERE id=? AND status='vault'", (i,))
                if not r:
                    continue                               # it was deleted while this waited for its turn
                try:
                    digest, kept = self._take(r, album, near, main)
                    left += kept
                    done += 1
                except (OSError, sqlite3.Error) as e:
                    log.warning("A photo could not be moved into the vault: %s", type(e).__name__)
                    failed, why = failed + 1, getattr(e, "strerror", None) or str(e)
                    self.trash._keep([i], "vault")
                    continue
                for other, path in likely.get(r["size"], []):
                    p = Path(path)
                    try:
                        if p.is_symlink() or not p.is_file() or sha256(p) != digest:
                            continue
                        seal.wipe(p)
                    except OSError:
                        left += 1
                        continue
                    self._forget(other, [p])
                    erased += 1
                progress(f"Moving photos into the vault: {n:,} of {len(ids):,}", n / len(ids))
        finally:
            self.release(ids)
            self.db.conn.execute("PRAGMA secure_delete=OFF")
            self.db.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return {"done": done, "failed": failed, "erased": erased, "left": left, "why": why}

    def _take(self, r: sqlite3.Row, album: str, near: Neighbours, main: bytes) -> tuple[str, int]:
        """One photo with the files that belong to it. Returns its digest and how many of those files had to stay."""
        src = Path(r["path"])
        if src.is_symlink():
            raise OSError("This is a link to a photo somewhere else.")
        if not os.access(src.parent, os.W_OK):
            raise PermissionError("The original could not be erased.")
        found = [src, *(p for p in near.of(src) if not p.is_symlink())]
        if shutil.disk_usage(self.root).free < sum(p.stat().st_size for p in found) + ROOM:
            raise ValueError("There is not enough free space to encrypt the next photo. The rest stayed in your library.")
        item, files = uuid.uuid4().hex, []
        try:
            for p in found:
                files.append(self._seal(p, main))
            meta = {"path": str(src), "album": album, "taken": r["taken_at"] if r["taken_how"] else None, "w": r["width"],
                    "h": r["height"], "d": r["duration"], "files": files, "added": time.time(), **self._ties(r["id"])}
            thumb = self._thumb(r)
            with self._store() as c:
                c.execute("INSERT INTO items VALUES (?,?,?)", (item, seal.shut(main, json.dumps(meta).encode(), f"meta {item}"),
                                                               thumb and seal.shut(main, thumb, f"thumb {item}")))
            try:
                seal.wipe(src)
            except OSError:
                if src.exists():                           # nothing was harmed, so nothing has happened
                    with self._store() as c:
                        c.execute("DELETE FROM items WHERE id=?", (item,))
                    raise
        except BaseException:
            if src.exists():
                for f in files:
                    self._file(f["id"]).unlink(missing_ok=True)
            raise
        with self._lock:
            if self._main is not None:
                self._items[item] = meta
        left = 0
        for p in found[1:]:
            try:
                seal.wipe(p)
            except OSError:
                left += 1
        self._forget(r["id"], found)
        return files[0]["sha"], left

    def _seal(self, src: Path, main: bytes) -> dict:
        """Encrypt one file, then prove that the copy decrypts to exactly what is still on disk."""
        name, before = uuid.uuid4().hex, src.stat()
        end = self._file(name)
        end.parent.mkdir(parents=True, exist_ok=True)
        part = end.with_suffix(".part")
        try:
            with src.open("rb") as f:
                digest, size = seal.seal(f, part, main, name)
            after = src.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or size != after.st_size:
                raise OSError("The photo changed while it was being encrypted.")
            if seal.Sealed(part, main, name, size).digest() != digest:
                raise seal.Damaged("The encrypted copy did not match the original.")
            os.replace(part, end)
        finally:
            part.unlink(missing_ok=True)
        return {"id": name, "name": src.name, "size": size, "sha": digest, "mtime": before.st_mtime}

    def _thumb(self, r: sqlite3.Row) -> bytes | None:
        t = self.library.thumb_path(r["id"])
        try:
            if t.exists():
                return t.read_bytes()
            p = Path(r["path"])
            if is_video(p):
                from .video import frame_at
                return encode_jpeg(frame_at(p, (r["duration"] or 0) / 3, 1024), 84)
            return encode_jpeg(shrink(load_image(p, 1024).rgb, 480), 84)
        except (OSError, ValueError):
            return None

    def _ties(self, photo: int) -> dict:
        """What you did with a photo in the library, so that it can come back the same."""
        spot = self.db.one("SELECT place FROM spots WHERE photo_id=? AND how='you'", (photo,))
        return {"fav": bool(self.db.one("SELECT 1 FROM favourites WHERE photo_id=?", (photo,))),
                "albums": [a[0] for a in self.db.all("""SELECT a.name FROM albums a JOIN album_photos x ON x.album_id=a.id
                                                        WHERE x.photo_id=?""", (photo,))],
                **({"place": spot["place"]} if spot else {})}

    def _forget(self, photo: int | None, paths: Sequence[Path]) -> None:
        """Remove every trace of files that are now encrypted: rows, previews, face pictures and names in the history."""
        touched: set[int] = set()
        with self.db.tx() as c:
            for p in map(str, paths):
                rows = c.execute("SELECT id, batch_id, action, src, dst FROM moves WHERE src=? OR dst=?", (p, p)).fetchall()
                for m in rows:
                    touched.add(m["batch_id"])
                    if m["action"] == "copy" and m["dst"] != p:      # that copy is still there, and can still be undone
                        c.execute("UPDATE moves SET src='' WHERE id=?", (m["id"],))
                    else:
                        c.execute("""UPDATE moves SET src='', dst='', error=NULL,
                                     state=CASE WHEN state='done' THEN 'erased' ELSE state END WHERE id=?""", (m["id"],))
            c.execute("""UPDATE moves SET src='', dst='', error=NULL, state=CASE WHEN state='done' THEN 'erased' ELSE state END
                         WHERE photo_id=? AND action='move'""", (photo,))
            ids = {photo} | {r[0] for p in paths for r in c.execute("SELECT id FROM photos WHERE path=?", (str(p),))}
        for i in ids - {None}:
            self.trash._forget(i)
        for b in touched:
            self.sorter.settle(b)
        for p in paths:
            drop_previews(p)

    # and out again

    def restore(self, ids: Sequence[str], main: bytes, progress: Progress, stopped: Stopped) -> tuple[dict, dict[str, dict]]:
        """Decrypt photos back to where they came from. Returns the tally and what was tied to each restored file."""
        roots = [r["path"] for r in self.db.all("SELECT path FROM folders")]
        back: dict[str, dict] = {}
        kept = 0
        for n, i in enumerate(ids, 1):
            if stopped():
                break
            m = self._load(i, main)
            if m is None:
                continue
            try:
                back[str(self._put_back(m, roots, main))] = m
            except OSError as e:
                log.warning("A photo stayed in the vault: %s", type(e).__name__)
                kept += 1
                continue
            self._remove(i, m)
            progress(f"Taking photos out of the vault: {n:,} of {len(ids):,}", 0.5 * n / len(ids))
        return {"restored": len(back), "kept": kept}, back

    def _load(self, item: str, main: bytes) -> dict | None:
        with self._store() as c:
            row = c.execute("SELECT meta FROM items WHERE id=?", (item,)).fetchone()
        return json.loads(seal.opened(main, row[0], f"meta {item}")) if row else None

    def unseal(self, f: dict, dst: Path, main: bytes) -> None:
        """Decrypt one file to disk. It appears under its name only when it is complete and right."""
        tmp = dst.with_name(f".{dst.name}.part")
        try:
            h = hashlib.sha256()
            with tmp.open("wb") as out:
                for piece in seal.Sealed(self._file(f["id"]), main, f["id"], f["size"]).read():
                    h.update(piece)
                    out.write(piece)
                out.flush()
                os.fsync(out.fileno())
            if h.hexdigest() != f["sha"]:
                raise seal.Damaged("A file in the vault is damaged.")
            os.utime(tmp, (f["mtime"], f["mtime"]))
            os.replace(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)

    def _put_back(self, m: dict, roots: list[str], main: bytes) -> Path:
        src = Path(m["path"])
        home = next((r for r in roots if str(src).startswith(r.rstrip("/") + "/")), None)
        # A drive that is not plugged in must not get a new folder in its place.
        if not (Path(home) if home else src.parent).is_dir():
            raise OSError("The folder it came from is not there.")
        src.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(src.parent).free < sum(f["size"] for f in m["files"]) + ROOM:
            raise OSError("There is not enough free space.")
        made: list[Path] = []
        try:
            for f in m["files"]:
                name = f["name"]
                if made and made[0].name != src.name:      # the photo needed a new name, so its companions follow
                    first, whole = made[0], name.startswith(src.name)
                    name = first.name + name[len(src.name):] if whole else first.stem + name[len(src.stem):]
                dst = reserve(src.parent, name)
                made.append(dst)
                self.unseal(f, dst, main)
        except BaseException:
            for p in made:                                 # ours alone: reserve() made them a moment ago
                p.unlink(missing_ok=True)
            raise
        return made[0]

    def _remove(self, item: str, m: dict) -> None:
        with self._store() as c:
            c.execute("DELETE FROM items WHERE id=?", (item,))
            self._items.pop(item, None)
        for f in m["files"]:
            self._file(f["id"]).unlink(missing_ok=True)

    def erase(self, ids: Sequence[str], main: bytes, progress: Progress, stopped: Callable[[], bool]) -> dict:
        done = freed = 0
        for n, i in enumerate(ids, 1):
            if stopped():
                raise Cancelled
            if m := self._load(i, main):
                self._remove(i, m)
                done, freed = done + 1, freed + sum(f["size"] for f in m["files"])
            progress(f"Deleting photos from the vault: {n:,} of {len(ids):,}", n / len(ids))
        return {"done": done, "bytes": freed}
