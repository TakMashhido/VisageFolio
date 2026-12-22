"""Deleting, restoring and erasing. These handle people's only copy of a photo, so every way out is checked."""

from pathlib import Path

import pytest
from test_app import ok, settle, teach
from test_explore import find

from visagefolio.library import Cancelled


@pytest.fixture
def bin_(client, album):
    ok(client.post("/api/folders", json={"path": str(album)}), 201)
    settle(client)
    return client


def path(c, i):
    return c.service.db.value("SELECT path FROM photos WHERE id=?", (i,))


def delete(c, ids):
    ok(c.post("/api/photos/trash", json={"ids": ids}))
    settle(c)


def test_delete_and_restore(bin_, album):
    items = find(bin_)["items"]
    ids, before = [i["id"] for i in items[:3]], sorted(p for p in album.rglob("*") if p.is_file())
    was = {i: (path(bin_, i), Path(path(bin_, i)).read_bytes()) for i in ids}
    ok(bin_.post("/api/photos/favourite", json={"ids": ids[:1]}))
    delete(bin_, ids)
    assert find(bin_)["total"] == len(items) - 3 and find(bin_, state="trash")["total"] == 3
    assert len([p for p in album.rglob("*") if p.is_file()]) == len(before) - 3
    t = ok(bin_.get("/api/trash"))
    assert t["total"] == 3 == ok(bin_.get("/api/status"))["trash"] and t["bytes"] == sum(len(b) for _, b in was.values())
    assert ok(bin_.get(f"/api/photos/{ids[0]}"))["trash"] and bin_.get(f"/api/photos/{ids[0]}/thumb").status_code == 200
    assert not ok(bin_.get("/api/batches"))                    # the trash has its own page
    ok(bin_.post("/api/scan"))                                 # a scan neither loses nor revives them
    settle(bin_)
    assert find(bin_, state="trash")["total"] == 3
    ok(bin_.post("/api/trash/restore", json={"ids": ids[:1]}))
    settle(bin_)
    assert find(bin_, state="trash")["total"] == 2 and find(bin_, fav=True)["total"] == 1
    ok(bin_.post("/api/trash/restore", json={"all": True}))
    settle(bin_)
    assert sorted(p for p in album.rglob("*") if p.is_file()) == before and find(bin_)["total"] == len(items)
    assert all((path(bin_, i), Path(path(bin_, i)).read_bytes()) == was[i] for i in ids)
    assert not list(bin_.service.trash.folder.iterdir())


def test_restoring_never_overwrites(bin_):
    i = find(bin_)["items"][0]["id"]
    old = path(bin_, i)
    delete(bin_, [i])
    Path(old).write_text("something new")
    ok(bin_.post("/api/trash/restore", json={"ids": [i]}))
    settle(bin_)
    assert Path(old).read_text() == "something new" and "(2)" in path(bin_, i)


def test_erasing_takes_only_what_was_chosen(bin_, refs):
    pid = teach(bin_, "Asha", refs)
    ids = [i["id"] for i in find(bin_)["items"][:3]]
    delete(bin_, ids)
    files = {i: path(bin_, i) for i in ids}
    db = bin_.service.db
    assert bin_.post("/api/trash/erase", json={}).status_code == 400          # nothing chosen is not everything
    ok(bin_.post("/api/trash/erase", json={"ids": [ids[0], find(bin_)["items"][0]["id"]]}))        # one is not in the trash
    settle(bin_)
    left = find(bin_)["total"]
    assert not bin_.service.paths.home.joinpath(files[ids[0]]).exists() and find(bin_, state="trash")["total"] == 2
    assert not db.all("SELECT 1 FROM faces WHERE photo_id=?", (ids[0],)) and bin_.get(f"/api/photos/{ids[0]}").status_code == 404
    ok(bin_.post("/api/trash/erase", json={"all": True}))
    settle(bin_)
    assert ok(bin_.get("/api/trash"))["total"] == 0 and find(bin_)["total"] == left
    assert not list(bin_.service.trash.folder.iterdir())
    assert ok(bin_.get(f"/api/people/{pid}"))["matched"] >= 0


def test_files_outside_the_trash_are_never_erased(bin_, tmp_path):
    a, b = (i["id"] for i in find(bin_)["items"][:2])
    delete(bin_, [a, b])
    db, precious = bin_.service.db, tmp_path / "precious.jpg"
    precious.write_bytes(b"x" * 50)
    link = bin_.service.trash.folder / "link"
    link.symlink_to(tmp_path)
    db.run("UPDATE photos SET path=? WHERE id=?", (str(precious), a))
    db.run("UPDATE photos SET path=? WHERE id=?", (str(link / "precious.jpg"), b))
    got = bin_.service.trash
    got.collect = lambda *_: None
    assert got.erase([a, b], lambda *_: None, lambda: False)["failed"] == 2 and precious.exists()


def test_deleting_carries_on_after_an_interruption(bin_):
    ids = [i["id"] for i in find(bin_)["items"][:3]]
    trash = bin_.service.trash
    assert trash.mark(ids) == 3 and trash.mark(ids) == 0 and len(trash.waiting()) == 3
    with pytest.raises(Cancelled):
        trash.collect(lambda *_: None, lambda: len(trash.waiting()) == 2)
    assert find(bin_, state="trash")["total"] == 3 and len(trash.waiting()) == 2
    left = trash.waiting()[0]["id"]
    assert trash.restore([left], lambda *_: None) == {"restored": 1, "kept": 0}      # its file never moved
    assert trash.collect(lambda *_: None, lambda: False)["done"] == 1 and not trash.waiting()


def test_a_file_that_cannot_move_stays_in_the_library(bin_, monkeypatch):
    i = find(bin_)["items"][0]["id"]

    def refuse(*_, **__):
        raise PermissionError("no")
    monkeypatch.setattr("visagefolio.sorter.transfer", refuse)
    bin_.service.trash.mark([i])
    assert bin_.service.trash.collect(lambda *_: None, lambda: False)["failed"] == 1
    assert i in [x["id"] for x in find(bin_)["items"]] and bin_.get(f"/api/photos/{i}/full").status_code == 200


def test_restoring_waits_for_an_unplugged_drive(bin_, album):
    i = find(bin_)["items"][0]["id"]
    delete(bin_, [i])
    away = album.rename(album.with_name("away"))
    assert bin_.service.trash.restore(None, lambda *_: None) == {"restored": 0, "kept": 1} and not album.exists()
    away.rename(album)
    assert bin_.service.trash.restore(None, lambda *_: None)["restored"] == 1
