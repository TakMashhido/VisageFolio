"""The whole journey through the HTTP API: add folder, teach a face, review, sort, undo."""

import io
from pathlib import Path

from conftest import make_photo
from fastapi.testclient import TestClient

from visagefolio.api import create_app


def ok(r, code=200):
    assert r.status_code == code, r.text
    return r.json()


def settle(c):
    c.service.jobs.wait_idle(60)
    bad = [j for j in ok(c.get("/api/jobs")) if j["state"] == "failed"]
    assert not bad, bad


def teach(c, name, files):
    pid = ok(c.post("/api/people", json={"name": name}), 201)["id"]
    ok(c.post(f"/api/people/{pid}/photos", files=[("files", (Path(f).name, Path(f).read_bytes())) for f in files]))
    assert not c.service.jobs.busy()                         # adding photos never starts training
    ok(c.post(f"/api/people/{pid}/train"))
    settle(c)
    return pid


def test_full_journey(client, album, refs, tmp_path):
    ok(client.post("/api/folders", json={"path": str(album)}), 201)
    settle(client)
    assert ok(client.get("/api/status"))["photos"] == 39
    groups = ok(client.get("/api/groups"))
    assert [g["photos"] for g in groups] == [20, 13, 5]

    pid = teach(client, "Asha", refs)
    p = ok(client.get(f"/api/people/{pid}"))
    assert p["model"]["validated"] and p["model"]["photos"] == 6
    assert p["matched"] == 20 and p["model"]["recall"] == 1 and p["model"]["false_accept"] == 0
    assert (Path(p["folder"]) / "r0.jpg").exists()

    before = {f.name: f.read_bytes() for f in album.rglob("*.jpg")}
    dest = tmp_path / "out"
    body = {"people": [pid], "mode": "move", "dest": str(dest)}
    plan = ok(client.post("/api/sort/preview", json=body))
    assert plan["moves"] == 20 and plan["copies"] == 0 and not dest.exists()
    ok(client.post("/api/sort", json=body))
    settle(client)
    moved = {f.name: f.read_bytes() for f in (dest / "Asha").iterdir()}
    assert len(moved) == 20 and all(before[k] == v for k, v in moved.items())
    assert not list(album.glob("a*.jpg"))
    assert ok(client.post("/api/sort/preview", json=body))["total"] == 0

    # A rescan must not lose the moved photos or their matches.
    ok(client.post("/api/scan"))
    settle(client)
    assert ok(client.get(f"/api/people/{pid}"))["matched"] == 20

    batch = ok(client.get("/api/batches"))[0]
    assert batch["done"] == 20
    ok(client.post(f"/api/batches/{batch['id']}/undo"))
    settle(client)
    assert {f.name: f.read_bytes() for f in album.rglob("*.jpg")} == before and not dest.exists()


def test_two_people_in_one_photo(client, album, refs, tmp_path):
    ok(client.post("/api/folders", json={"path": str(album)}), 201)
    settle(client)
    asha = teach(client, "Asha", refs)
    bela = teach(client, "Bela", [make_photo(tmp_path / f"rb{i}.jpg", "bela", seed=700 + i) for i in range(5)])
    plan = ok(client.post("/api/sort/preview", json={"people": [asha, bela], "mode": "move", "dest": str(tmp_path / "o")}))
    assert (plan["moves"], plan["copies"]) == (30, 3)
    ok(client.post("/api/sort", json={"people": [asha, bela], "mode": "move", "dest": str(tmp_path / "o")}))
    settle(client)
    assert len(list((tmp_path / "o/Asha").iterdir())) == 20 and len(list((tmp_path / "o/Bela").iterdir())) == 13
    # The copies this app made are not mistaken for new photos.
    ok(client.post("/api/folders", json={"path": str(tmp_path / "o")}), 201)
    settle(client)
    assert ok(client.get("/api/status"))["photos"] == 39


def test_group_reference_photos_find_the_right_face(client, tmp_path):
    files = [make_photo(tmp_path / f"g{i}.jpg", other, "asha", seed=i) for i, other in enumerate(["bela", "chitra", "dipa", "bela"])]
    files += [make_photo(tmp_path / f"wrong{i}.jpg", "dipa", seed=50 + i) for i in range(1)]
    pid = teach(client, "Asha", files)
    t = ok(client.get(f"/api/people/{pid}"))["training"]
    assert sum(x["value"] == 1 for x in t) == 4
    assert sum(x["value"] == -1 for x in t) == 1             # the photo that shows someone else becomes a question
    assert ok(client.get(f"/api/people/{pid}/review"))["cards"][0]["why"] == "reference"


def test_answers_stick_and_teach(client, album, refs):
    ok(client.post("/api/folders", json={"path": str(album)}), 201)
    settle(client)
    pid = teach(client, "Asha", refs)
    cards = ok(client.get(f"/api/people/{pid}/review"))["cards"]
    assert cards and all(c["why"] in ("doubt", "new-look", "check") for c in cards)
    no, yes = cards[0]["face_id"], cards[1]["face_id"]
    p = ok(client.post(f"/api/people/{pid}/labels", json={"labels": [{"face_id": no, "value": 0}, {"face_id": yes, "value": 1}]}))
    assert p["matched"] == 19 and p["new_answers"] == 2
    assert not {no, yes} & {c["face_id"] for c in ok(client.get(f"/api/people/{pid}/review"))["cards"]}
    ok(client.post(f"/api/people/{pid}/train"))
    settle(client)
    p = ok(client.get(f"/api/people/{pid}"))
    assert p["model"]["version"] == 2 and p["new_answers"] == 0 and p["model"]["photos"] == 7
    row = client.service.db.one("SELECT 1 FROM matches WHERE face_id=? AND person_id=?", (no, pid))
    assert row is None                                       # a "no" is never overruled by the model


def test_name_a_group(client, album):
    ok(client.post("/api/folders", json={"path": str(album)}), 201)
    settle(client)
    g = ok(client.get("/api/groups"))[0]
    pid = ok(client.post(f"/api/groups/{g['id']}/name", json={"name": "Asha"}))["person"]["id"]
    settle(client)
    assert ok(client.get(f"/api/people/{pid}"))["matched"] == 20
    assert len(ok(client.get("/api/groups"))) == 2


def test_folder_named_by_hand(client, refs):
    home = client.service.paths.people / "Rupa Sen"
    home.mkdir()
    for f in refs:
        (home / f.name).write_bytes(f.read_bytes())
    p = ok(client.get("/api/people"))[0]
    assert p["name"] == "Rupa Sen" and p["references"] == 6
    ok(client.post(f"/api/people/{p['id']}/train"))
    settle(client)
    ok(client.patch(f"/api/people/{p['id']}", json={"name": "Rupa"}))
    d = ok(client.get(f"/api/people/{p['id']}"))
    assert d["folder"].endswith("People/Rupa") and Path(d["folder"], "r0.jpg").exists() and d["coverage"]["photos"] == 6
    ok(client.delete(f"/api/people/{p['id']}"))
    kept = list(client.service.paths.home.glob("Removed people/*/*.jpg"))
    assert len(kept) == 6 and ok(client.get("/api/people")) == []


def test_nothing_trains_until_asked(client, refs):
    pid = ok(client.post("/api/people", json={"name": "Mita"}), 201)["id"]
    for f in refs[:3]:
        ok(client.post(f"/api/people/{pid}/photos", files=[("files", (f.name, f.read_bytes()))]))
    (client.service.paths.people / "Mita" / "by_hand.jpg").write_bytes(refs[3].read_bytes())
    p = ok(client.get(f"/api/people/{pid}"))
    assert (p["references"], p["waiting"], p["model"]) == (4, 4, None)
    assert ok(client.get("/api/jobs")) == []
    ok(client.post(f"/api/people/{pid}/train"))
    settle(client)
    p = ok(client.get(f"/api/people/{pid}"))
    assert p["waiting"] == 0 and p["model"]["version"] == 1 and p["model"]["photos"] == 4


def test_train_everyone_with_new_photos(client, refs, tmp_path):
    root = client.service.paths.people
    for name in ("Mita", "Rupa", "Empty"):
        (root / name).mkdir()
    for f in refs[:3]:
        (root / "Mita" / f.name).write_bytes(f.read_bytes())
        make_photo(root / "Rupa" / f.name, "bela", seed=int(f.stem[1:]))
    assert "no folder" in client.post("/api/train", json={"name": "Nobody"}).json()["detail"]
    assert [j["title"] for j in ok(client.post("/api/train", json={"name": "rupa"}))] == ["Learning Rupa"]
    settle(client)
    assert [j["title"] for j in ok(client.post("/api/train", json={}))] == ["Learning Mita"]
    settle(client)
    assert ok(client.post("/api/train", json={})) == []


def test_an_interrupted_scan_carries_on_at_the_next_start(client, tmp_path):
    svc = client.service
    lib = tmp_path / "lib"
    lib.mkdir()
    make_photo(lib / "a.jpg", "bela", seed=1)
    svc.library.add_folder(str(lib))                         # added, but the app died before the scan finished
    with TestClient(create_app(svc, autostart=True), headers={"X-VisageFolio": "1"}):
        svc.jobs.wait_idle(60)
        assert svc.db.value("SELECT COUNT(*) FROM photos WHERE kind='library' AND status='ok'") == 1
        assert svc.db.value("SELECT scanned_at FROM folders") is not None


def test_other_websites_cannot_drive_the_app(client):
    assert client.post("/api/scan", headers={"X-VisageFolio": ""}).status_code == 403
    assert client.get("/api/status", headers={"Host": "evil.example"}).status_code == 403
    assert client.get("/api/status", headers={"Host": "127.0.0.1:8765"}).status_code == 200


def test_bad_input_is_explained(client, tmp_path, album):
    assert "not a folder" in client.post("/api/folders", json={"path": str(tmp_path / "nope")}).json()["detail"]
    ok(client.post("/api/folders", json={"path": str(album)}), 201)
    assert "already covered" in client.post("/api/folders", json={"path": str(album / "trip")}).json()["detail"]
    assert client.post("/api/folders", json={"path": str(client.service.paths.home)}).status_code == 400
    assert client.post("/api/people", json={"name": " ../ "}).status_code == 400
    pid = ok(client.post("/api/people", json={"name": "../../etc/x"}), 201)["id"]
    assert Path(ok(client.get(f"/api/people/{pid}"))["folder"]).parent == client.service.paths.people
    r = ok(client.post(f"/api/people/{pid}/photos", files=[("files", ("../../evil.sh", io.BytesIO(b"x")))]))
    assert r["saved"] == 0 and r["refused"] == ["evil.sh"]
    settle_no_check = client.service.jobs.wait_idle
    settle_no_check(30)
    assert client.get("/api/photos/9999/full").status_code == 404
    assert client.post("/api/open", json={"path": "/etc"}).status_code == 400


def test_unreadable_changed_and_deleted_files(client, album):
    (album / "broken.jpg").write_bytes(b"not a photo")
    ok(client.post("/api/folders", json={"path": str(album)}), 201)
    settle(client)
    s = ok(client.get("/api/status"))
    assert s["photos"] == 39 and s["unreadable"] == 1
    (album / "c0.jpg").unlink()
    make_photo(album / "none0.jpg", "chitra", "dipa", seed=5)
    ok(client.post("/api/scan"))
    settle(client)
    assert ok(client.get("/api/status"))["photos"] == 38
    row = client.service.db.one("SELECT id FROM photos WHERE path=?", (str(album.resolve() / "none0.jpg"),))
    assert len(ok(client.get(f"/api/photos/{row['id']}"))["faces"]) == 2
    assert client.get(f"/api/photos/{row['id']}/thumb").headers["content-type"] == "image/jpeg"
