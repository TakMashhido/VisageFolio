"""File safety: nothing overwritten, nothing lost, whatever goes wrong."""

import os
import time
from pathlib import Path

import pytest

from visagefolio import sorter as sorter_module
from visagefolio.db import Database
from visagefolio.sorter import Sorter, companions, reserve, transfer


@pytest.fixture
def world(tmp_path):
    db = Database(tmp_path / "t.db")
    pid = db.run("INSERT INTO people(name, created_at) VALUES ('Asha', 0)")
    src = tmp_path / "in"
    src.mkdir()
    for i in range(3):
        f = src / f"p{i}.jpg"
        f.write_bytes(os.urandom(500 + i))
        ph = db.run("INSERT INTO photos(path,size,mtime,indexed_at) VALUES (?,?,?,0)", (str(f), f.stat().st_size, f.stat().st_mtime))
        fa = db.run("INSERT INTO faces(photo_id, emb) VALUES (?, x'00')", (ph,))
        db.run("INSERT INTO matches VALUES (?,?,1,1,'match')", (pid, fa))
    return db, Sorter(db), pid, src, tmp_path / "out"


def go(s, pid, mode, out):
    return s.run([pid], mode, str(out), lambda *_: None, lambda: False)


def test_never_overwrites(world):
    _, s, pid, src, out = world
    (out / "Asha").mkdir(parents=True)
    (out / "Asha/p0.jpg").write_bytes(b"precious")
    original = (src / "p0.jpg").read_bytes()
    assert go(s, pid, "move", out)["done"] == 3
    assert (out / "Asha/p0.jpg").read_bytes() == b"precious"
    assert (out / "Asha/p0 (2).jpg").read_bytes() == original


def test_companions_travel_and_return(world):
    _, s, pid, src, out = world
    for name in ("p0.xmp", "p0.CR2", "p0.jpg.json", "p00.xmp", "notes.txt"):
        (src / name).write_bytes(name.encode())
    assert [c.name for c in companions(src / "p0.jpg")] == ["p0.CR2", "p0.jpg.json", "p0.xmp"]
    batch = go(s, pid, "move", out)["batch"]
    assert {"p0.CR2", "p0.jpg.json", "p0.xmp"} <= {f.name for f in (out / "Asha").iterdir()}
    assert {f.name for f in src.iterdir()} == {"p00.xmp", "notes.txt"}
    s.undo(batch, lambda *_: None)
    assert len(list(src.iterdir())) == 8 and (src / "p0.jpg.json").read_bytes() == b"p0.jpg.json"


def test_across_disks_verifies_before_deleting(world, monkeypatch):
    _, s, pid, src, out = world
    real = Path.stat

    def other_disk(self, **k):
        st = real(self, **k)
        if out in [self, *self.parents]:
            return os.stat_result([*st[:2], st.st_dev + 1, *st[3:]], {"st_mtime": st.st_mtime})
        return st

    monkeypatch.setattr(Path, "stat", other_disk)
    data = {f.name: f.read_bytes() for f in src.iterdir()}
    monkeypatch.setattr(sorter_module, "sha256", lambda p: str(p))              # every copy looks corrupt
    r = go(s, pid, "move", out)
    assert r["failed"] == 3 and {f.name: f.read_bytes() for f in src.iterdir()} == data
    assert not list((out / "Asha").iterdir())
    monkeypatch.undo()
    monkeypatch.setattr(Path, "stat", other_disk)
    assert go(s, pid, "move", out)["done"] == 3 and not list(src.iterdir())
    assert {f.name: f.read_bytes() for f in (out / "Asha").iterdir()} == data


def test_undo_keeps_edited_copies(world):
    _, s, pid, src, out = world
    batch = go(s, pid, "copy", out)["batch"]
    assert len(list(src.iterdir())) == 3
    edited = out / "Asha/p1.jpg"
    edited.write_bytes(b"retouched")
    assert s.undo(batch, lambda *_: None) == {"restored": 2, "kept": 1}
    assert edited.read_bytes() == b"retouched"


@pytest.mark.parametrize("stage", ["before", "after"])
def test_crash_recovery(world, stage):
    db, s, _, src, out = world
    f = src / "p0.jpg"
    data, size = f.read_bytes(), f.stat().st_size
    (out / "Asha").mkdir(parents=True)
    dst = reserve(out / "Asha", "p0.jpg")
    b = db.run("INSERT INTO batches(created_at,mode,dest,people) VALUES (0,'move',?,'[]')", (str(out),))
    db.run("INSERT INTO moves(batch_id,photo_id,action,src,dst,size,mtime,state) VALUES (?,1,'move',?,?,?,?,'pending')",
           (b, str(f), str(dst), size, time.time()))
    if stage == "after":
        transfer(f, dst, keep_source=False)
    s.recover()
    where = dst if stage == "after" else f
    assert where.read_bytes() == data and db.value("SELECT path FROM photos WHERE id=1") == str(where)
    assert dst.exists() == (stage == "after")
    assert db.value("SELECT state FROM moves") == ("done" if stage == "after" else "failed")
