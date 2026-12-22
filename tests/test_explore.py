"""Search, collections, albums, duplicates, bulk actions and folder layouts."""

import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from conftest import PEOPLE, make_photo
from test_app import ok, settle, teach

from visagefolio.explore import span
from visagefolio.scenes import DIM, Scenes

RED, GREEN, BLUE = (PEOPLE[k] for k in ("asha", "bela", "chitra"))
WORDS = {"red": RED, "green": GREEN, "blue": BLUE}


def seen(rgb, grain=0.0):
    """A direction for a colour, plus a little of the picture's own character."""
    v = np.zeros(DIM, np.float32)
    v[:3] = np.asarray(rgb, np.float32) / 255
    v[3] = 0.4
    if grain:
        v[4:40] = np.random.default_rng(int(grain * 1e6) % 2**32).normal(size=36) * 0.03
    return v / np.linalg.norm(v)


class FakeScenes:
    def images(self, squares):
        return np.stack([seen(np.clip(s.reshape(-1, 3).astype(int) - 128, 0, None).mean(0) * 12, s.mean()) for s in squares])

    def texts(self, phrases):
        return np.stack([seen(next((c for w, c in WORDS.items() if w in p), (90, 90, 90))) for p in phrases])

    def rest(self):
        pass


@pytest.fixture
def smart(client, album, monkeypatch):
    monkeypatch.setattr(Scenes, "ready", property(lambda _: True))
    monkeypatch.setattr("visagefolio.api.ensure_scene_model", lambda *_: None)
    client.service.scenes._make = FakeScenes
    ok(client.post("/api/folders", json={"path": str(album)}), 201)
    settle(client)
    return client


def find(c, **q):
    return ok(c.get("/api/photos", params=q))


def names(r):
    return {i["name"] for i in r["items"]}


def test_every_photo_is_described_once(smart):
    assert ok(smart.get("/api/status"))["search"] == {"ready": True, "done": 39, "total": 39}
    ok(smart.post("/api/search/start"))
    settle(smart)
    assert ok(smart.get("/api/jobs"))[0]["result"] == {"read": 0}


def test_search_by_words(smart):
    got = [i["name"] for i in find(smart, q="blue")["items"]]
    assert set(got[:5]) == {f"c{i}.jpg" for i in range(5)}
    assert find(smart, q="photos of blue")["understood"]["text"] == "blue"


def test_says_when_nothing_is_close(smart, monkeypatch):
    assert find(smart, q="blue")["close"]
    monkeypatch.setattr("visagefolio.scenes.PLAUSIBLE", 2.0)
    smart.service.explorer._found.clear()
    r = find(smart, q="blue")
    assert not r["close"] and r["total"] == 12 and r["items"][0]["name"].startswith("c")


def test_search_mixes_person_date_and_words(smart, refs, album):
    teach(smart, "Asha Roy", refs)
    r = find(smart, q="Asha's photos")
    assert r["total"] == 20 and r["understood"]["people"][0]["name"] == "Asha Roy" and r["understood"]["text"] == ""
    assert find(smart, q=f"asha {datetime.now().year}")["total"] == 20
    assert find(smart, q="asha 2001")["total"] == 0
    r = find(smart, q="asha green")
    assert names(r) >= {"ab0.jpg", "ab1.jpg", "ab2.jpg"} and not any(n.startswith("b") for n in names(r))


def test_search_by_file_name_and_odd_input(smart):
    assert find(smart, q="none2")["items"][0]["name"] == "none2.jpg"
    for q in ("%", "_", "'; DROP TABLE photos --", "(((", "\\", "🙂", "   "):
        find(smart, q=q)
    assert find(smart)["total"] == 39


def test_dates_in_words(service):
    now = datetime(2026, 12, 29, 15)
    u = lambda s: service.explorer.understand(s, now)[0]
    assert (u("beach in june 2024").year, u("beach in june 2024").month, u("beach in june 2024").text) == (2024, 6, "beach")
    assert (u("last month").year, u("last month").month) == (2026, 11)
    assert (u("last year").year, u("last year").text) == (2025, "")
    assert u("photos i may like").month is None and u("in may").month == 5 and u("may 2023").month == 5
    assert u("yesterday").start == datetime(2026, 12, 28).timestamp()
    assert u("favourite sunsets").fav and u("favorite sunsets").text == "sunsets"
    assert span(2024, 12) == (datetime(2024, 12, 1).timestamp(), datetime(2025, 1, 1).timestamp())


def test_names_do_not_match_inside_words(service):
    for n in ("Ann", "Ann Lee", "Bob"):
        service.db.run("INSERT INTO people(name, created_at) VALUES (?, 0)", (n,))
    q = service.explorer.understand
    assert q("annual planning")[0].people == []
    assert len(q("ann lee at home")[0].people) == 1
    assert len(q("ann and bob")[0].people) == 2


def test_filters_combine(smart, refs, album, tmp_path):
    asha = teach(smart, "Asha", refs)
    bela = teach(smart, "Bela", [make_photo(tmp_path / "br" / f"{i}.jpg", "bela", seed=700 + i) for i in range(6)])
    assert find(smart, person=[asha, bela])["total"] == 3
    assert find(smart, person=[asha, bela], any_of=True)["total"] == 30
    assert find(smart, person=[asha], company="alone")["total"] == 17
    assert find(smart, person=[asha], company="together")["total"] == 3
    story = ok(smart.get(f"/api/people/{asha}/story"))
    assert story["total"] == 20 and story["alone"] == 17
    assert story["together"] == [{"id": bela, "name": "Bela", "count": 3}]


@pytest.fixture
def distinct(monkeypatch):
    """The test photos differ only in one corner, too little for a real fingerprint."""
    monkeypatch.setattr("visagefolio.scenes.fingerprint", lambda rgb: rgb[:4, :4].tobytes()[:32].ljust(32))


def test_similar(distinct, smart):
    one = next(i for i in find(smart)["items"] if i["name"] == "c0.jpg")
    got = ok(smart.get(f"/api/photos/{one['id']}/similar", params={"limit": 4}))
    assert {g["name"] for g in got} == {f"c{i}.jpg" for i in range(1, 5)}
    assert ok(smart.get("/api/photos/999999/similar")) == []


def test_favourites_and_albums(smart):
    ids = [i["id"] for i in find(smart)["items"][:5]]
    ok(smart.post("/api/photos/favourite", json={"ids": ids}))
    ok(smart.post("/api/photos/favourite", json={"ids": ids[:2], "on": False}))
    assert {i["id"] for i in find(smart, fav=True)["items"]} == set(ids[2:])
    a = ok(smart.post("/api/albums", json={"name": "Goa trip", "ids": ids}), 201)
    assert a["added"] == 5 and ok(smart.post("/api/albums", json={"name": "goa TRIP", "ids": ids}), 201) ["added"] == 0
    ok(smart.post(f"/api/albums/{a['id']}/remove", json={"ids": ids[:1]}))
    assert find(smart, album=a["id"])["total"] == 4
    assert ok(smart.get("/api/facets"))["albums"][0]["count"] == 4
    ok(smart.delete(f"/api/albums/{a['id']}"))
    assert find(smart)["total"] == 39


def test_albums_made_by_hand(smart):
    """An album holds what it was made for, has the cover you choose, and never takes over one that is there."""
    db, ids = smart.service.db, [i["id"] for i in find(smart)["items"][:6]]
    db.run("UPDATE photos SET duration=12 WHERE id IN (?,?)", ids[:2])
    a = ok(smart.post("/api/albums", json={"name": "Prints", "kind": "photo"}), 201)
    assert ok(smart.post(f"/api/albums/{a['id']}/add", json={"ids": ids})) == {"added": 4, "skipped": 2, "kind": "photo"}
    v = ok(smart.post("/api/albums", json={"name": "Clips", "kind": "video", "ids": ids}), 201)
    assert (v["added"], v["skipped"]) == (2, 4)
    assert smart.post("/api/albums", json={"name": "clips", "kind": "all"}).status_code == 400
    both = ok(smart.post("/api/albums", json={"name": "Both", "ids": ids}), 201)
    assert (both["added"], both["skipped"]) == (6, 0)
    ok(smart.patch(f"/api/albums/{a['id']}", json={"cover": ids[3]}))
    assert smart.patch(f"/api/albums/{a['id']}", json={"cover": ids[0]}).status_code == 400
    got = {x["name"]: x for x in ok(smart.get("/api/facets"))["albums"]}
    assert got["Prints"]["covers"] == [ids[3]] and (got["Both"]["count"], got["Both"]["videos"], got["Both"]["kind"]) == (6, 2, "all")
    ok(smart.post(f"/api/albums/{a['id']}/remove", json={"ids": [ids[3]]}))       # a cover that left the album is not shown
    assert ids[3] not in next(x for x in ok(smart.get("/api/facets"))["albums"] if x["name"] == "Prints")["covers"]
    assert smart.post("/api/albums/999/add", json={"ids": ids}).status_code == 404
    db.run("UPDATE photos SET duration=90 WHERE id=?", (ids[1],))
    assert [i["id"] for i in find(smart, media="video", sort="long")["items"]] == [ids[1], ids[0]]


def test_everything_that_fits(smart, tmp_path):
    """The ids behind a whole page are the same photos the page shows, however many there are."""
    asha = teach(smart, "Asha", [make_photo(tmp_path / "ar" / f"{i}.jpg", "asha", seed=900 + i) for i in range(6)])
    for q in ({}, {"person": asha, "state": "match"}, {"person": asha, "state": "match", "company": "alone"}, {"q": "trip"}):
        shown, all_ = find(smart, limit=500, **q), ok(smart.get("/api/photos/ids", params=q))
        assert set(all_["ids"]) == {i["id"] for i in shown["items"]} and len(all_["ids"]) == shown["total"] and all_["bytes"] > 0


def test_pinned_people_come_first(client):
    who = {n: ok(client.post("/api/people", json={"name": n}), 201)["id"] for n in ("Asha", "Bela", "Chitra", "Dipa")}
    names = lambda: [p["name"] for p in ok(client.get("/api/people"))]
    assert ok(client.patch(f"/api/people/{who['Dipa']}", json={"pinned": True}))["pinned"]
    ok(client.patch(f"/api/people/{who['Bela']}", json={"pinned": True}))
    ok(client.patch(f"/api/people/{who['Dipa']}", json={"pinned": True}))
    assert names() == ["Dipa", "Bela", "Asha", "Chitra"]
    ok(client.patch(f"/api/people/{who['Dipa']}", json={"name": "Diya"}))     # other changes leave the pin alone
    assert names()[0] == "Diya"
    assert not ok(client.patch(f"/api/people/{who['Dipa']}", json={"pinned": False}))["pinned"]
    assert names() == ["Bela", "Asha", "Chitra", "Diya"]


def test_memories(distinct, smart):
    db = smart.service.db
    ids = [i["id"] for i in find(smart)["items"][:8]]
    last_year = datetime(2025, 12, 29, 12).timestamp()
    for i in ids[:4]:
        db.run("UPDATE photos SET taken_at=? WHERE id=?", (last_year, i))
    db.run("UPDATE scenes SET tag='Screenshots' WHERE photo_id=?", (ids[0],))
    home = smart.service.explorer.home(datetime(2026, 12, 29, 9))
    m = home["memories"][0]
    assert m["year"] == 2025 and m["ago"] == 1 and m["exact"]
    assert {i["id"] for i in m["items"]} <= set(ids[1:4]) and m["items"]
    smart.service.explorer.home(datetime(2024, 2, 29))              # no such day in most years


def duplicates(c, album):
    shutil.copy2(album / "a0.jpg", album / "a0 (1).jpg")
    shutil.copy2(album / "a0.jpg", album / "trip" / "a0.jpg")
    ok(c.post("/api/scan"))
    settle(c)
    ok(c.post("/api/twins/find"))
    settle(c)
    return ok(c.get("/api/twins"))


def test_exact_copies_are_set_aside_and_return(smart, album):
    twins = duplicates(smart, album)
    assert twins["copy"]["groups"] == 1 and twins["copy"]["extra"] == 2
    group = ok(smart.get("/api/twins/copy"))["groups"][0]["photos"]
    assert group[0]["keep"] and group[0]["name"] == "a0.jpg" and "(1)" not in group[0]["name"]
    extra = next(p for p in group if not p["keep"])
    ok(smart.post("/api/photos/favourite", json={"ids": [extra["id"]]}))
    before = {str(f): f.read_bytes() for f in album.rglob("*.jpg")}
    ok(smart.post("/api/twins/aside"))
    settle(smart)
    assert len(list(album.rglob("*.jpg"))) == 39 and find(smart)["total"] == 39
    assert len(list(Path(twins["folder"]).rglob("*.jpg"))) == 2
    assert find(smart, fav=True)["items"][0]["id"] == group[0]["id"]       # the mark moved to the one that stays
    assert ok(smart.get("/api/twins"))["copy"]["extra"] == 0
    ok(smart.post("/api/scan"))
    settle(smart)
    batch = ok(smart.get("/api/batches"))[0]
    assert batch["mode"] == "aside" and batch["done"] == 2
    ok(smart.post(f"/api/batches/{batch['id']}/undo"))
    settle(smart)
    assert {str(f): f.read_bytes() for f in album.rglob("*.jpg")} == before and find(smart)["total"] == 41


def test_a_copy_edited_since_is_left_alone(smart, album):
    duplicates(smart, album)
    group = ok(smart.get("/api/twins/copy"))["groups"][0]["photos"]
    edited = Path(next(p for p in group if not p["keep"])["path"])
    raw = bytearray(edited.read_bytes())
    raw[len(raw) // 3] ^= 1
    edited.write_bytes(raw)
    ok(smart.post("/api/twins/aside"))
    settle(smart)
    assert edited.read_bytes() == bytes(raw)


def test_look_alikes_need_both_signals(smart, album):
    from PIL import Image

    rng = np.random.default_rng(5)
    scene = np.kron(rng.integers(0, 255, (12, 16, 3), np.uint8), np.ones((40, 40, 1), np.uint8))
    Image.fromarray(scene).save(album / "big.png")
    Image.fromarray(scene).resize((320, 240)).save(album / "small.jpg", quality=60)
    Image.fromarray(scene[::-1, ::-1].copy()).save(album / "turned.png")        # same colours, different picture
    ok(smart.post("/api/scan"))
    settle(smart)
    ids = {i["name"]: i["id"] for i in find(smart)["items"]}
    got = smart.service.scenes.look_alikes([ids["big.png"], ids["small.jpg"], ids["turned.png"]])
    assert [sorted(g) for g in got] == [sorted([ids["big.png"], ids["small.jpg"]])]
    ok(smart.post("/api/twins/find"))
    settle(smart)
    groups = ok(smart.get("/api/twins/alike"))["groups"]
    mine = next(g for g in groups if any(p["name"] == "big.png" for p in g["photos"]))
    assert mine["photos"][0]["name"] == "big.png" and mine["photos"][0]["keep"]           # the sharper one stays


def test_setting_chosen_photos_aside(smart):
    ids = [i["id"] for i in find(smart)["items"][:3]]
    ok(smart.post("/api/photos/aside", json={"ids": ids}))
    settle(smart)
    assert find(smart)["total"] == 36
    ok(smart.post(f"/api/batches/{ok(smart.get('/api/batches'))[0]['id']}/undo"))
    settle(smart)
    assert find(smart)["total"] == 39


def test_filing_chosen_photos(smart, tmp_path):
    ids = [i["id"] for i in find(smart)["items"][:3]]
    ok(smart.post("/api/photos/file", json={"ids": ids, "mode": "copy", "dest": str(tmp_path / "picked")}))
    settle(smart)
    assert len(list((tmp_path / "picked").iterdir())) == 3 and find(smart)["total"] == 39
    assert smart.post("/api/photos/file", json={"ids": ids, "mode": "burn", "dest": "/x"}).status_code == 422


def test_rejecting_many_at_once(smart, refs):
    pid = teach(smart, "Asha", refs)
    ids = [i["id"] for i in find(smart, person=[pid])["items"][:4]]
    assert ok(smart.post("/api/photos/label", json={"ids": ids, "person": pid, "value": 0}))["changed"] == 4
    assert find(smart, person=[pid])["total"] == 16


def test_year_folders(smart, refs, tmp_path):
    pid = teach(smart, "Asha", refs)
    db, dest = smart.service.db, tmp_path / "out"
    ids = [i["id"] for i in find(smart, person=[pid])["items"]]
    for n, i in enumerate(ids):
        db.run("UPDATE photos SET taken_at=? WHERE id=?", (datetime(2023 + n % 2, 3, 5).timestamp(), i))
    body = {"people": [pid], "mode": "move", "dest": str(dest), "layout": "year"}
    ok(smart.post("/api/sort", json=body))
    settle(smart)
    assert {d.name: len(list(d.iterdir())) for d in (dest / "Asha").iterdir()} == {"2023": 10, "2024": 10}
    assert ok(smart.post("/api/sort/preview", json=body))["total"] == 0                     # already where they belong
    plan = ok(smart.post("/api/sort/preview", json={**body, "mode": "copy", "layout": "person"}))
    assert plan["total"] == 0 and plan["already"] == 20                                    # never a second copy
    ok(smart.post("/api/sort", json={**body, "layout": "month"}))                          # rearranged in place
    settle(smart)
    assert len(list((dest / "Asha" / "2023" / "03 March").iterdir())) == 10
    assert ok(smart.get("/api/status"))["layout"] == "month"
    for b in ok(smart.get("/api/batches")):
        ok(smart.post(f"/api/batches/{b['id']}/undo"))
        settle(smart)
    assert not (dest / "Asha").exists()
    assert smart.post("/api/sort", json={**body, "layout": "moon"}).status_code == 400


def test_changed_photo_is_described_again(smart, album):
    db = smart.service.db
    pid = next(i["id"] for i in find(smart)["items"] if i["name"] == "c1.jpg")
    before = db.value("SELECT emb FROM scenes WHERE photo_id=?", (pid,))
    time.sleep(0.01)
    make_photo(album / "c1.jpg", "bela", seed=1234, size=(420, 200))
    ok(smart.post("/api/scan"))
    settle(smart)
    assert db.value("SELECT emb FROM scenes WHERE photo_id=?", (pid,)) != before


def test_person_filter_reads_the_matches_once(smart):
    """Checking photo by photo looks the same on a small library and takes minutes on a large one."""
    from visagefolio.explore import MATCHED
    plan = [r[3] for r in smart.service.db.all(f"EXPLAIN QUERY PLAN SELECT p.id FROM photos p WHERE {MATCHED}", (1, "match"))]
    assert not any("CORRELATED" in line for line in plan), plan
