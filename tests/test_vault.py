"""The vault holds people's only copy of a photo, so what matters is that nothing is lost, nothing is left readable on
disk, and nothing opens without the password."""

import hashlib
import io
import os
import sqlite3
import threading
import time
import zipfile
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pytest
from conftest import make_photo
from fastapi.testclient import TestClient
from PIL import Image
from test_app import ok, settle, teach
from test_explore import find

from visagefolio import seal, vault
from visagefolio.api import create_app
from visagefolio.library import Cancelled

PASS = "correct horse"


@pytest.fixture(autouse=True)
def quick(monkeypatch, tmp_path):
    monkeypatch.setattr(seal, "COST", {"iterations": 1, "lanes": 1, "memory_cost": 64})
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "desktop"))


@pytest.fixture
def safe(client, album):
    ok(client.post("/api/folders", json={"path": str(album)}), 201)
    settle(client)
    client.code = ok(client.post("/api/vault/create", json={"password": PASS}))["code"]
    return client


def ids(c):
    return {i["name"]: i["id"] for i in find(c)["items"]}


def where(c, i):
    return Path(c.service.db.value("SELECT path FROM photos WHERE id=?", (i,)))


def add(c, photos, album="Private", **more):
    ok(c.post("/api/vault/add", json={"ids": photos, "album": album, **more}))
    c.service.jobs.wait_idle(60)
    j = next(j for j in ok(c.get("/api/jobs")) if j["kind"] == "vault")
    assert j["state"] == "done", j
    return j["result"]


def everything(root):
    return b"".join(p.read_bytes() for p in Path(root).rglob("*") if p.is_file())


# --- the encryption itself

@pytest.mark.parametrize("size", [0, 1, 99, 100, 101, 200, 250])
def test_sealed_files_read_back_from_any_point(tmp_path, monkeypatch, size):
    monkeypatch.setattr(seal, "PIECE", 100)
    data, key = os.urandom(size), os.urandom(32)
    assert seal.seal(io.BytesIO(data), tmp_path / "x", key, "x")[1] == size
    s = seal.Sealed(tmp_path / "x", key, "x", size)
    assert b"".join(s.read()) == data
    for a in range(0, size, 37):
        for b in range(a + 1, size + 1, 41):
            assert b"".join(s.read(a, b)) == data[a:b]


def test_any_change_is_noticed(tmp_path, monkeypatch):
    monkeypatch.setattr(seal, "PIECE", 100)
    data, key, f = os.urandom(300), os.urandom(32), tmp_path / "x"
    seal.seal(io.BytesIO(data), f, key, "x")
    good, block = f.read_bytes(), 116
    head, a, b, c = good[:36], *(good[36 + i * block:36 + (i + 1) * block] for i in range(3))
    for bad, size in ((head + b + a + c, 300), (head + a + b, 200), (good[:50] + bytes([good[50] ^ 1]) + good[51:], 300),
                      (bytes(36) + good[36:], 300), (good[:-1], 300)):
        f.write_bytes(bad)
        with pytest.raises(seal.Damaged):
            seal.Sealed(f, key, "x", size).digest()
    f.write_bytes(good)
    for k, name in ((os.urandom(32), "x"), (key, "y")):          # another key, or a file passed off as another
        with pytest.raises(seal.Damaged):
            seal.Sealed(f, k, name, 300).digest()


def test_wipe_blanks_the_file_but_not_its_other_name(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"secret" * 1000)
    keep = a.open("rb")
    seal.wipe(a)
    assert not a.exists() and keep.read() == bytes(6000)
    a.write_bytes(b"secret")
    os.link(a, b)
    seal.wipe(a)
    assert not a.exists() and b.read_bytes() == b"secret"


# --- in and out

def test_nothing_readable_is_left_behind(safe, album, tmp_path):
    photo = make_photo(album / "trip" / "beach day.png", "asha", seed=5)
    rgb = np.asarray(Image.open(photo)).copy()
    rgb[130:] = np.random.default_rng(3).integers(0, 255, rgb[130:].shape)       # like no other photo here
    Image.fromarray(rgb).save(photo)
    side = album / "trip" / "beach day.CR2"
    side.write_bytes(b"RAW-TWIN-CONTENT" * 50)
    ok(safe.post("/api/scan"))
    settle(safe)
    i = ids(safe)["beach day.png"]
    safe.service.db.run("INSERT INTO words VALUES (?,?,?,0)", (i, "Hidden words " * 3, "hidden words"))
    src = where(safe, i)
    data = src.read_bytes()
    safe.get(f"/api/photos/{i}/thumb")
    faces = [r[0] for r in safe.service.db.all("SELECT id FROM faces WHERE photo_id=?", (i,))]
    assert faces and safe.get(f"/api/faces/{faces[0]}/thumb").status_code == 200
    shot = tmp_path / "desktop" / "thumbnails" / "large" / (hashlib.md5(f"file://{quote(str(src))}".encode()).hexdigest() + ".png")
    shot.parent.mkdir(parents=True)
    shot.write_bytes(b"x")
    assert add(safe, [i], "Very Private Album") == {"done": 1, "failed": 0, "erased": 0, "left": 0, "why": "", "card": None}
    assert not src.exists() and not side.exists() and not shot.exists()
    for table, column in (("faces", "id"), ("crops", "face_id"), ("matches", "face_id"), ("labels", "face_id")):
        assert not safe.service.db.one(f"SELECT 1 FROM {table} WHERE {column}=?", (faces[0],))
    home = everything(safe.service.paths.home) + everything(album)
    middle = len(data) // 2
    for trace in (data[middle:middle + 40], data[-60:-20], b"RAW-TWIN", b"beach day", b"Very Private", b"Hidden words"):
        assert trace not in home, trace
    assert safe.get(f"/api/photos/{i}").status_code == 404 and safe.get(f"/api/photos/{i}/thumb").status_code == 404
    assert "beach day.png" not in ids(safe)
    ok(safe.post("/api/scan"))
    settle(safe)
    assert "beach day.png" not in ids(safe)
    item = ok(safe.get("/api/vault/items"))[0]
    assert item["name"] == "beach day.png" and item["album"] == "Very Private Album" and item["more"] == 1
    r = safe.get(f"/api/vault/items/{item['id']}/view")
    assert r.content == data and r.headers["cache-control"] == "no-store" and r.headers["content-type"] == "image/png"
    assert safe.get(f"/api/vault/items/{item['id']}/thumb").content[:2] == b"\xff\xd8"


def test_photos_come_back_as_they_were(safe, album):
    side = album / "a1.jpg.json"
    side.write_text("{}")
    i = ids(safe)["a1.jpg"]
    src = where(safe, i)
    os.utime(src, (1_500_000_000, 1_500_000_000))
    data = src.read_bytes()
    ok(safe.post("/api/photos/favourite", json={"ids": [i]}))
    ok(safe.post("/api/albums", json={"name": "Best", "ids": [i]}), 201)
    add(safe, [i])
    assert find(safe, fav=True)["total"] == 0 and not side.exists()
    item = ok(safe.get("/api/vault/items"))[0]["id"]
    ok(safe.post("/api/vault/restore", json={"ids": [item]}))
    settle(safe)
    assert src.read_bytes() == data and abs(src.stat().st_mtime - 1_500_000_000) < 1 and side.read_text() == "{}"
    assert ok(safe.get("/api/vault"))["total"] == 0 and not list((safe.service.vault.root / "files").rglob("*.*"))
    assert not [p for p in (safe.service.vault.root / "files").rglob("*") if p.is_file()]
    new = ids(safe)["a1.jpg"]
    d = ok(safe.get(f"/api/photos/{new}"))
    assert d["fav"] and [a["name"] for a in d["albums"]] == ["Best"] and d["faces"]


def test_a_taken_name_is_not_overwritten(safe, album):
    side = album / "a2.xmp"
    side.write_text("edits")
    i = ids(safe)["a2.jpg"]
    src = where(safe, i)
    data = src.read_bytes()
    add(safe, [i])
    src.write_bytes(b"something else")
    ok(safe.post("/api/vault/restore", json={"ids": [ok(safe.get("/api/vault/items"))[0]["id"]]}))
    safe.service.jobs.wait_idle(60)
    assert src.read_bytes() == b"something else" and (album / "a2 (2).jpg").read_bytes() == data
    assert (album / "a2 (2).xmp").read_text() == "edits"


def test_an_unplugged_drive_keeps_photos_in_the_vault(safe, album, tmp_path):
    add(safe, [ids(safe)["a3.jpg"]])
    album.rename(tmp_path / "gone")
    item = ok(safe.get("/api/vault/items"))[0]["id"]
    ok(safe.post("/api/vault/restore", json={"ids": [item]}))
    settle(safe)
    j = next(j for j in ok(safe.get("/api/jobs")) if j["kind"] == "unvault")
    assert j["result"]["kept"] == 1 and not album.exists() and ok(safe.get("/api/vault"))["total"] == 1


# --- when things go wrong

def test_the_original_stays_if_the_copy_does_not_match(safe, monkeypatch):
    i = ids(safe)["a4.jpg"]
    src = where(safe, i)
    data = src.read_bytes()
    monkeypatch.setattr(seal.Sealed, "digest", lambda _: "something else")
    r = add(safe, [i])
    assert r["done"] == 0 and r["failed"] == 1 and "did not match" in r["why"]
    assert src.read_bytes() == data and "a4.jpg" in ids(safe) and ok(safe.get("/api/vault"))["total"] == 0
    assert not [p for p in (safe.service.vault.root / "files").rglob("*") if p.is_file()]


def test_the_original_stays_if_it_cannot_be_erased(safe, monkeypatch):
    i = ids(safe)["a4.jpg"]
    src = where(safe, i)

    def refuse(_):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(vault.seal, "wipe", refuse)
    r = add(safe, [i])
    assert r["failed"] == 1 and src.exists() and "a4.jpg" in ids(safe) and ok(safe.get("/api/vault"))["total"] == 0
    assert not [p for p in (safe.service.vault.root / "files").rglob("*") if p.is_file()]


def test_a_full_disk_stops_before_anything_is_lost(safe, monkeypatch):
    two = [ids(safe)[n] for n in ("a4.jpg", "a5.jpg")]
    paths = [where(safe, i) for i in two]
    monkeypatch.setattr(vault.shutil, "disk_usage", lambda _: type("D", (), {"free": 0}))
    ok(safe.post("/api/vault/add", json={"ids": two, "album": "x"}))
    safe.service.jobs.wait_idle(60)
    j = next(j for j in ok(safe.get("/api/jobs")) if j["kind"] == "vault")
    assert j["state"] == "failed" and "free space" in j["error"]
    assert all(p.exists() for p in paths) and {"a4.jpg", "a5.jpg"} <= set(ids(safe))


def test_stopping_and_crashing(safe):
    s, all_ids = safe.service, ids(safe)
    a, b, c = (all_ids[n] for n in ("a4.jpg", "a5.jpg", "a6.jpg"))
    key = s.vault._main
    marked, turns = s.vault.mark([a, b]), iter([False, True])
    assert marked == [a, b] and "a4.jpg" not in ids(safe)
    with pytest.raises(Cancelled):
        s.vault.put(marked, "x", False, key, lambda *_: None, lambda: next(turns))
    assert "a4.jpg" not in ids(safe) and "a5.jpg" in ids(safe)            # one is in, the other is back
    gone = where(safe, c)
    s.vault.mark([b, c])
    gone.unlink()
    s.vault.release()                                                    # as on the next start
    assert "a5.jpg" in ids(safe) and s.db.one("SELECT 1 FROM photos WHERE id=?", (c,)) is None


def test_a_waiting_job_can_be_cancelled(safe):
    go, i = threading.Event(), ids(safe)["a7.jpg"]
    safe.service.jobs.submit("scan", "Busy", lambda _: go.wait(10))
    j = ok(safe.post("/api/vault/add", json={"ids": [i], "album": "x"}))
    assert "a7.jpg" not in ids(safe)
    assert ok(safe.post(f"/api/jobs/{j['id']}/cancel"))["ok"]
    go.set()
    safe.service.jobs.wait_idle(10)
    assert "a7.jpg" in ids(safe) and where(safe, i).exists()


def test_a_link_is_left_alone(safe, album, tmp_path):
    real = make_photo(tmp_path / "elsewhere.jpg", "asha", seed=77)
    os.symlink(real, album / "link.jpg")
    ok(safe.post("/api/scan"))
    settle(safe)
    if "link.jpg" in ids(safe):
        assert add(safe, [ids(safe)["link.jpg"]])["failed"] == 1
    assert real.exists()


# --- copies

def test_identical_copies_go_too_when_asked(safe, album, tmp_path):
    src = album / "a8.jpg"
    twin, near = album / "trip" / "a8 copy.jpg", album / "trip" / "other.jpg"
    twin.write_bytes(src.read_bytes())
    changed = bytearray(src.read_bytes())
    changed[-3] ^= 1
    near.write_bytes(changed)                                            # the same size, but another file
    ok(safe.post("/api/scan"))
    settle(safe)
    i = ids(safe)["a8.jpg"]
    ok(safe.post("/api/photos/file", json={"ids": [i], "mode": "copy", "dest": str(tmp_path / "sorted")}))
    settle(safe)
    filed = [p for p in (tmp_path / "sorted").rglob("*") if p.is_file()]
    assert len(filed) == 1 and ok(safe.post("/api/vault/around", json={"ids": [i]}))["same"] == 3
    assert add(safe, [i])["erased"] == 2
    assert not twin.exists() and not filed[0].exists() and near.exists() and "other.jpg" in ids(safe)


def test_copies_stay_unless_asked(safe, album):
    twin = album / "trip" / "a8 copy.jpg"
    twin.write_bytes((album / "a8.jpg").read_bytes())
    ok(safe.post("/api/scan"))
    settle(safe)
    assert add(safe, [ids(safe)["a8.jpg"]], copies=False)["erased"] == 0 and twin.exists()


# --- who gets in

def test_locked_means_locked(safe, monkeypatch):
    add(safe, [ids(safe)["a9.jpg"]])
    item = ok(safe.get("/api/vault/items"))[0]["id"]
    with TestClient(create_app(safe.service, autostart=False), headers={"X-VisageFolio": "1"}) as other:     # no cookie
        assert ok(other.get("/api/vault")) == {"exists": True, "open": False}
        assert all(j["kind"] != "vault" for j in ok(other.get("/api/jobs")))
        for url in ("", f"/{item}/thumb", f"/{item}/view", f"/{item}/download"):
            assert other.get("/api/vault/items" + url).status_code == 423
        for url in ("restore", "erase", "download"):
            assert other.post(f"/api/vault/{url}", json={"ids": [item]}).status_code == 423
        assert other.post("/api/vault/add", json={"ids": [1], "album": "x"}).status_code == 423
        for wrong in ("wrong password", PASS + " ", PASS.upper()):
            assert other.post("/api/vault/open", json={"password": wrong}).status_code == 400
        assert ok(safe.get("/api/vault"))["open"]
        ok(other.post("/api/vault/open", json={"password": PASS}))
        assert len(ok(other.get("/api/vault/items"))) == 1
    assert "vault" not in str(ok(safe.get("/api/activity"))).lower()     # never written down
    assert safe.get("/api/vault/items").status_code == 423               # closing the app locks it
    s = safe.service.vault
    assert s._main is None and s._items == {}


def test_it_locks_itself(safe, monkeypatch):
    monkeypatch.setattr(vault, "IDLE", 0.15)
    ok(safe.post("/api/vault/touch"))
    assert ok(safe.get("/api/vault"))["open"]
    time.sleep(0.4)
    assert not ok(safe.get("/api/vault"))["open"] and safe.service.vault._main is None


def test_password_change_and_recovery(safe):
    add(safe, [ids(safe)["a9.jpg"]])
    assert safe.post("/api/vault/password", json={"old": "nope", "password": "another one"}).status_code == 400
    assert safe.post("/api/vault/password", json={"old": PASS, "password": "short"}).status_code == 400
    ok(safe.post("/api/vault/password", json={"old": PASS, "password": "another one"}))
    ok(safe.post("/api/vault/lock"))
    assert safe.post("/api/vault/open", json={"password": PASS}).status_code == 400
    ok(safe.post("/api/vault/open", json={"password": "another one"}))
    ok(safe.post("/api/vault/lock"))
    assert safe.post("/api/vault/recover", json={"code": "AAAA-" * 5 + "AAAA", "password": "third one"}).status_code == 400
    typed = safe.code.lower().replace("-", " ")
    ok(safe.post("/api/vault/recover", json={"code": typed, "password": "third one"}))
    assert len(ok(safe.get("/api/vault/items"))) == 1
    assert safe.post("/api/vault/create", json={"password": "over again"}).status_code == 400
    raw = (safe.service.vault.root / "vault.db").read_bytes()
    assert PASS.encode() not in raw and safe.code.encode() not in raw and b"a9.jpg" not in raw


def test_albums_and_erasing(safe):
    some = ids(safe)
    add(safe, [some["a1.jpg"], some["a2.jpg"]], "  One   two ")
    add(safe, [some["b1.jpg"]], "Other")
    assert [(a["name"], a["count"]) for a in ok(safe.get("/api/vault"))["albums"]] == [("One two", 2), ("Other", 1)]
    assert ok(safe.post("/api/vault/rename", json={"old": "One two", "new": "Other"}))["changed"] == 2
    items = ok(safe.get("/api/vault/items", params={"album": "Other"}))
    assert len(items) == 3
    ok(safe.post("/api/vault/erase", json={"ids": [items[0]["id"]]}))
    settle(safe)
    ok(safe.post("/api/vault/lock"))
    ok(safe.post("/api/vault/open", json={"password": PASS}))            # what was changed was also stored
    assert [(a["name"], a["count"]) for a in ok(safe.get("/api/vault"))["albums"]] == [("Other", 2)]
    assert len([p for p in (safe.service.vault.root / "files").rglob("*") if p.is_file()]) == 2


def test_video_can_be_played_from_any_point(safe, monkeypatch):
    monkeypatch.setattr(seal, "PIECE", 1000)
    add(safe, [ids(safe)["a9.jpg"]])
    item = ok(safe.get("/api/vault/items"))[0]
    url, whole = f"/api/vault/items/{item['id']}/view", None
    whole = safe.get(url).content
    r = safe.get(url, headers={"Range": "bytes=990-2010"})
    assert r.status_code == 206 and r.content == whole[990:2011] and r.headers["content-range"] == f"bytes 990-2010/{len(whole)}"
    assert safe.get(url, headers={"Range": "bytes=-5"}).content == whole[-5:]
    assert safe.get(url, headers={"Range": "bytes=100-"}).content == whole[100:]
    assert safe.get(url, headers={"Range": f"bytes={len(whole)}-"}).status_code == 416


# --- downloads

def unzip(r):
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert z.testzip() is None
    return {n: z.read(n) for n in z.namelist()}


def test_downloads(safe, album):
    (album / "trip" / "a1.jpg").write_bytes(make_photo(album / "x" / "a1.jpg", "bela", seed=5).read_bytes())
    old = album / "c1.jpg"
    os.utime(old, (0, 0))                                                # older than ZIP files can say
    ok(safe.post("/api/scan"))
    settle(safe)
    items = find(safe)["items"]
    one = safe.get(f"/api/photos/{items[0]['id']}/download")
    assert one.content == where(safe, items[0]["id"]).read_bytes() and items[0]["name"] in one.headers["content-disposition"]
    where(safe, ids(safe)["c2.jpg"]).unlink()
    t = ok(safe.post("/api/photos/download", json={"ids": [i["id"] for i in items]}))
    assert t["missing"] == 1 and t["count"] == len(items) - 1
    files = unzip(safe.get(f"/api/download/{t['ticket']}"))
    assert len(files) == t["count"] and {"a1.jpg", "a1 (2).jpg", "a1 (3).jpg"} <= set(files)
    assert sorted(files.values()) == sorted(p.read_bytes() for p in album.rglob("*.jpg"))
    assert safe.get(f"/api/download/{t['ticket']}").status_code == 404   # once only
    assert safe.post("/api/photos/download", json={"ids": [10**9]}).status_code == 400


def test_downloads_from_the_vault(safe):
    some = ids(safe)
    want = {n: where(safe, some[n]).read_bytes() for n in ("a1.jpg", "b1.jpg")}
    add(safe, [some[n] for n in want])
    items = ok(safe.get("/api/vault/items"))
    assert safe.get(f"/api/vault/items/{items[0]['id']}/download").content == want[items[0]["name"]]
    t = ok(safe.post("/api/vault/download", json={"ids": [i["id"] for i in items]}))
    assert unzip(safe.get(f"/api/vault/download/{t['ticket']}")) == want


def test_a_long_download_goes_on_after_locking(safe):
    from visagefolio.download import Entry, zipped
    some = ids(safe)
    want = {n: where(safe, some[n]).read_bytes() for n in ("a1.jpg", "b1.jpg")}
    add(safe, [some[n] for n in want])
    v = safe.service.vault
    entries = [Entry(m["name"], m["size"], 0, v.content(m["id"], v._main).read) for m in v.items()]
    stream = zipped(entries)
    got = next(stream)
    v.lock()
    z = zipfile.ZipFile(io.BytesIO(got + b"".join(stream)))
    assert {n: z.read(n) for n in z.namelist()} == want


def test_the_store_is_an_ordinary_database_of_noise(safe):
    add(safe, [ids(safe)["a1.jpg"]], "Holiday")
    c = sqlite3.connect(safe.service.vault.root / "vault.db")
    meta, thumb = c.execute("SELECT meta, thumb FROM items").fetchone()
    assert b"Holiday" not in meta and b"\xff\xd8\xff" not in thumb[:20]


def test_a_whole_person_or_album_goes_in_at_once(safe, tmp_path):
    """The page sends every id that fits. The person stays, the album is remembered, and all of it comes back."""
    pid = teach(safe, "Asha", [make_photo(tmp_path / "refs" / f"{i}.jpg", "asha", seed=900 + i) for i in range(6)])
    ok(safe.patch(f"/api/people/{pid}", json={"pinned": True}))
    alone = ok(safe.get("/api/photos/ids", params={"person": pid, "state": "match", "company": "alone"}))["ids"]
    every = ok(safe.get("/api/photos/ids", params={"person": pid, "state": "match"}))["ids"]
    assert (len(alone), len(every)) == (17, 20)
    ok(safe.post("/api/albums", json={"name": "Best", "kind": "photo", "ids": alone[:4]}), 201)
    assert add(safe, alone, "Asha")["done"] == 17
    me = ok(safe.get(f"/api/people/{pid}"))
    assert me["matched"] == 3 and me["pinned"] and me["references"] == 6
    assert ok(safe.get("/api/facets"))["albums"][0]["count"] == 0
    assert not safe.service.vault.waiting
    inside = [i["id"] for i in ok(safe.get("/api/vault/items", params={"album": "Asha"}))]
    ok(safe.post("/api/vault/restore", json={"ids": inside}))
    settle(safe)
    assert ok(safe.get(f"/api/people/{pid}"))["matched"] == 20
    assert ok(safe.get("/api/facets"))["albums"][0]["count"] == 4


def test_the_list_of_a_big_move_is_not_sent_around(safe):
    go = threading.Event()
    safe.service.jobs.submit("scan", "Busy", lambda _: go.wait(10))
    some = list(ids(safe).values())
    j = ok(safe.post("/api/vault/add", json={"ids": some, "album": "x"}))
    assert len(j["key"]) == 32 and len(safe.service.vault.waiting[j["key"]]) == len(some)
    ok(safe.post(f"/api/jobs/{j['id']}/cancel"))
    go.set()
    safe.service.jobs.wait_idle(10)
    assert len(ids(safe)) == len(some) and not safe.service.vault.waiting


# --- cards: people who are hidden, and albums made by hand

NAME = "Ashalata Quill"


def person(c, tmp_path, name=NAME):
    return teach(c, name, [make_photo(tmp_path / "refs" / f"{i}.jpg", "asha", seed=900 + i) for i in range(6)])


def theirs(c, pid):
    return ok(c.get("/api/photos/ids", params={"person": pid, "state": "match"}))["ids"]


def cards(c):
    return {a["name"]: a for a in ok(c.get("/api/vault"))["albums"]}


def back(c, name):
    ok(c.post("/api/vault/cards/restore", json={"name": name}))
    settle(c)


def test_a_person_goes_in_with_their_card_and_comes_back_the_same(safe, tmp_path):
    pid, svc = person(safe, tmp_path), safe.service
    ok(safe.patch(f"/api/people/{pid}", json={"pinned": True, "strictness": 0.5}))
    faces = [c["face_id"] for c in ok(safe.get(f"/api/people/{pid}/review"))["cards"]]
    ok(safe.post(f"/api/people/{pid}/labels", json={"labels": [{"face_id": faces[0], "value": 0}, {"face_id": faces[1], "value": 1}]}))
    assert safe.get(f"/api/faces/{ok(safe.get(f'/api/people/{pid}'))['cover']}/thumb").status_code == 200
    before = ok(safe.get(f"/api/people/{pid}"))
    refs = {p.name: p.read_bytes() for p in (svc.paths.people / NAME).iterdir()}
    result = add(safe, theirs(safe, pid), NAME, person=pid)
    assert result["card"] and result["done"] == 19 and not result["refs_left"]
    # The card is in the vault, and nowhere else.
    assert ok(safe.get("/api/people")) == [] and not (svc.paths.people / NAME).exists() and not list(svc.paths.heads.iterdir())
    card = cards(safe)[NAME]
    assert card["person"] and card["count"] == 19
    assert safe.get(f"/api/vault/cards/{card['card']}/face").content[:2] == b"\xff\xd8"
    left = everything(svc.paths.home)
    assert NAME.encode() not in left and NAME.encode("utf-16-le") not in left
    assert not any(data in left for data in refs.values())
    assert not any(NAME in j["title"] for j in ok(safe.get("/api/jobs")) + ok(safe.get("/api/activity")))
    # And all of it comes back: photos, references, model, pin, answers.
    back(safe, NAME)
    after = ok(safe.get("/api/people"))[0]
    same = ("name", "matched", "references", "waiting", "pinned", "strictness", "model", "new_answers", "unsure")
    assert {k: after[k] for k in same} == {k: before[k] for k in same}
    assert {p.name: p.read_bytes() for p in (svc.paths.people / NAME).iterdir()} == refs
    said = svc.db.all("SELECT value FROM labels WHERE source='review' ORDER BY value")
    assert [r["value"] for r in said] == [0, 1]
    assert not cards(safe) and not [p for p in (svc.vault.root / "files").rglob("*") if p.is_file()]
    ok(safe.post(f"/api/people/{after['id']}/train"))
    settle(safe)
    assert ok(safe.get(f"/api/people/{after['id']}"))["model"]["version"] == 2


def test_a_card_can_follow_photos_that_went_first(safe, tmp_path):
    pid = person(safe, tmp_path)
    add(safe, theirs(safe, pid), NAME)
    assert not cards(safe)[NAME]["person"] and len(ok(safe.get("/api/people"))) == 1
    assert add(safe, [], NAME, person=pid)["card"]
    assert cards(safe)[NAME]["person"] and cards(safe)[NAME]["count"] == 20 and ok(safe.get("/api/people")) == []
    assert safe.post("/api/vault/add", json={"ids": [], "album": "Nothing"}).status_code == 400
    assert safe.post("/api/vault/add", json={"ids": [], "album": NAME, "person": pid}).status_code == 404


def test_the_card_stays_while_a_photo_had_to(safe, tmp_path, monkeypatch):
    pid = person(safe, tmp_path)
    real, first = seal.wipe, where(safe, theirs(safe, pid)[0])
    monkeypatch.setattr(seal, "wipe", lambda p: (_ for _ in ()).throw(OSError("no")) if p == first else real(p))
    result = add(safe, theirs(safe, pid), NAME, person=pid)
    assert result["failed"] == 1 and result["card"] is False
    assert ok(safe.get(f"/api/people/{pid}"))["references"] == 6 and not cards(safe)[NAME]["person"]


def test_a_move_cut_short_loses_no_reference_photo(safe, tmp_path, monkeypatch):
    """The card is written, some originals are gone, and the app dies. The next try joins the two halves."""
    pid, svc = person(safe, tmp_path), safe.service
    refs = {p.name: p.read_bytes() for p in (svc.paths.people / NAME).iterdir()}
    with monkeypatch.context() as m:
        real, count = seal.wipe, iter(range(99))

        def dies(p):
            if next(count) == 3:
                raise KeyboardInterrupt
            real(p)
        m.setattr(seal, "wipe", dies)
        with pytest.raises(KeyboardInterrupt):
            svc.cards.hide(pid, svc.cards.notes(pid), svc.vault._main, lambda *_: None)
    assert ok(safe.get(f"/api/people/{pid}"))["references"] == 3 and cards(safe)[NAME]["person"]
    assert safe.post("/api/vault/cards/restore", json={"name": NAME}).status_code == 400
    assert add(safe, [], NAME, person=pid)["card"]
    back(safe, NAME)
    assert {p.name: p.read_bytes() for p in (svc.paths.people / NAME).iterdir()} == refs
    assert ok(safe.get("/api/people"))[0]["model"] and not [p for p in (svc.vault.root / "files").rglob("*") if p.is_file()]


def test_a_full_disk_leaves_the_person_in_the_vault(safe, tmp_path, monkeypatch):
    pid, svc = person(safe, tmp_path), safe.service
    add(safe, [], NAME, person=pid)
    real = svc.vault.unseal
    monkeypatch.setattr(svc.vault, "unseal", lambda f, dst, main: (_ for _ in ()).throw(OSError("full")) if f["name"].endswith(".pt") else real(f, dst, main))
    ok(safe.post("/api/vault/cards/restore", json={"name": NAME}))
    svc.jobs.wait_idle(60)
    assert ok(safe.get("/api/people")) == [] and not list(svc.paths.people.iterdir()) and not list(svc.paths.heads.iterdir())
    monkeypatch.undo()
    assert cards(safe)[NAME]["person"]


def test_links_keep_a_person_out(safe, tmp_path):
    pid = person(safe, tmp_path)
    (safe.service.paths.people / NAME / "elsewhere.jpg").symlink_to(tmp_path / "refs" / "0.jpg")
    assert safe.post("/api/vault/add", json={"ids": theirs(safe, pid), "album": NAME, "person": pid}).status_code == 400
    assert len(theirs(safe, pid)) == 20


def test_albums_made_by_hand_in_the_vault(safe):
    ok(safe.post("/api/vault/cards", json={"name": " Goa   trip "}), 201)
    assert safe.post("/api/vault/cards", json={"name": "goa trip"}).status_code == 400
    assert cards(safe)["Goa trip"]["count"] == 0
    photos = list(ids(safe).values())
    add(safe, photos[:2], "Goa trip")
    assert cards(safe)["Goa trip"]["count"] == 2 and len(cards(safe)) == 1
    assert safe.post("/api/vault/cards/delete", json={"name": "Goa trip"}).status_code == 400
    ok(safe.post("/api/vault/rename", json={"old": "Goa trip", "new": "Beach"}))
    assert list(cards(safe)) == ["Beach"]
    # An empty album stays until it is deleted; it survives locking, too.
    inside = [i["id"] for i in ok(safe.get("/api/vault/items"))]
    ok(safe.post("/api/vault/restore", json={"ids": inside}))
    settle(safe)
    ok(safe.post("/api/vault/lock"))
    assert safe.post("/api/vault/cards", json={"name": "X"}).status_code == 423
    ok(safe.post("/api/vault/open", json={"password": PASS}))
    assert cards(safe)["Beach"]["count"] == 0
    add(safe, list(ids(safe).values())[:3], "Beach")
    back(safe, "Beach")
    assert not cards(safe) and len(ids(safe)) == len(photos)


def test_joining_cards(safe, tmp_path):
    """Photos that went into another album first can join the person, whichever of the two gets the new name."""
    pid = person(safe, tmp_path)
    add(safe, theirs(safe, pid), "Secret")
    add(safe, [], NAME, person=pid)
    ok(safe.post("/api/vault/rename", json={"old": "Secret", "new": NAME}))
    assert list(cards(safe)) == [NAME] and cards(safe)[NAME]["person"] and cards(safe)[NAME]["count"] == 20
    ok(safe.post("/api/vault/rename", json={"old": NAME, "new": "A. Quill"}))
    back(safe, "A. Quill")
    assert ok(safe.get("/api/people"))[0]["name"] == "A. Quill" and ok(safe.get("/api/people"))[0]["matched"] == 20


def test_a_vault_from_an_older_version_opens(safe):
    ok(safe.post("/api/vault/lock"))
    with sqlite3.connect(safe.service.vault.root / "vault.db") as c:
        c.execute("DROP TABLE cards") if c.execute("SELECT 1 FROM sqlite_master WHERE name='cards'").fetchone() else None
    ok(safe.post("/api/vault/open", json={"password": PASS}))
    assert cards(safe) == {}
