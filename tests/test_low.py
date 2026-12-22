"""Lower-quality copies and the three ways to delete. The file that stays must always be the better one."""

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter
from test_app import ok, settle
from test_explore import FakeScenes, find

from visagefolio.scenes import Scenes


def picture(seed, size=(1600, 1200)):
    """Something with shapes, shading and fine detail, as a photo has."""
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(0, 255, (9, 12, 3), np.uint8)).resize(size, Image.Resampling.BICUBIC)
    grain = Image.fromarray(rng.integers(0, 60, (size[1], size[0], 3), np.uint8)).filter(ImageFilter.GaussianBlur(0.7))
    return Image.fromarray(np.clip(np.asarray(small, np.int16) + np.asarray(grain, np.int16) - 30, 0, 255).astype(np.uint8))


def camera(when):
    e = Image.Exif()
    e.get_ifd(0x8769)[0x9003] = when
    return e


@pytest.fixture
def shelf(client, tmp_path, monkeypatch):
    monkeypatch.setattr(Scenes, "ready", property(lambda _: True))
    monkeypatch.setattr("visagefolio.api.ensure_scene_model", lambda *_: None)
    client.service.scenes._make = FakeScenes
    root = tmp_path / "shelf"
    root.mkdir()

    def look():
        if not ok(client.get("/api/folders")):
            ok(client.post("/api/folders", json={"path": str(root)}), 201)
        else:
            ok(client.post("/api/scan"))
        settle(client)
        ok(client.post("/api/twins/find"))
        settle(client)
        return {Path(p["path"]).name: p["keep"] for g in ok(client.get("/api/twins/low"))["groups"] for p in g["photos"]}
    client.root, client.look = root, look
    return client


def ids(c):
    return {i["name"]: i["id"] for i in find(c)["items"]}


def test_smaller_and_squeezed_copies_are_found(shelf):
    p = picture(1)
    p.save(shelf.root / "original.jpg", quality=95)
    p.resize((800, 600)).save(shelf.root / "half.jpg", quality=80)
    p.resize((320, 240)).save(shelf.root / "tiny.jpg", quality=60)
    p.save(shelf.root / "squeezed.jpg", quality=35)
    picture(2).save(shelf.root / "other.jpg", quality=90)
    assert shelf.look() == {"original.jpg": True, "half.jpg": False, "tiny.jpg": False, "squeezed.jpg": False}
    got = ok(shelf.get("/api/twins"))["low"]
    assert got["groups"] == 1 and got["extra"] == 3
    assert got["bytes"] == sum((shelf.root / f).stat().st_size for f in ("half.jpg", "tiny.jpg", "squeezed.jpg"))


def test_two_moments_are_two_photos(shelf):
    p = picture(3)
    p.save(shelf.root / "one.jpg", quality=95, exif=camera("2024:03:05 10:00:00"))
    p.resize((800, 600)).save(shelf.root / "two.jpg", quality=80, exif=camera("2024:03:05 10:00:09"))
    assert shelf.look() == {}


def test_an_enlarged_copy_never_replaces_the_original(shelf):
    p = picture(4, (800, 600))
    p.save(shelf.root / "original.jpg", quality=95, exif=camera("2024:03:05 10:00:00"))
    p.resize((1600, 1200), Image.Resampling.BICUBIC).save(shelf.root / "blown up.jpg", quality=70)
    assert not any(k == "original.jpg" and not keep for k, keep in shelf.look().items())


def test_a_squeezed_file_with_a_date_does_not_replace_a_finer_one_without(shelf):
    p = picture(6)
    p.save(shelf.root / "squeezed.jpg", quality=40, exif=camera("2024:03:05 10:00:00"))
    p.save(shelf.root / "fine.jpg", quality=95)
    assert shelf.look() == {}


def library(c):
    p = picture(5)
    p.save(c.root / "original.jpg", quality=95)
    p.resize((800, 600)).save(c.root / "low.jpg", quality=80)
    p.resize((640, 480)).save(c.root / "lower.jpg", quality=80)
    assert c.look()["original.jpg"]
    return ids(c)


@pytest.mark.parametrize("how", ["app", "trash", "erase"])
def test_clearing_low_quality(shelf, how):
    was = library(shelf)
    best = (shelf.root / "original.jpg").read_bytes()
    ok(shelf.post("/api/photos/favourite", json={"ids": [was["low.jpg"]]}))
    ok(shelf.post("/api/twins/clear", json={"kind": "low", "how": how}))
    settle(shelf)
    assert (shelf.root / "original.jpg").read_bytes() == best
    assert set(ids(shelf)) == {"original.jpg"} and find(shelf, fav=True)["total"] == 1        # the heart moved over
    assert (shelf.root / "low.jpg").exists() == (how == "app")
    assert find(shelf, state="hidden")["total"] == (2 if how == "app" else 0)
    assert ok(shelf.get("/api/trash"))["total"] == (2 if how == "trash" else 0)
    ok(shelf.post("/api/scan"))
    settle(shelf)
    assert set(ids(shelf)) == {"original.jpg"}                                                # and a scan keeps it so


def test_sparing_one(shelf):
    was = library(shelf)
    ok(shelf.post("/api/twins/spare", json={"id": was["low.jpg"], "keep": True}))
    assert shelf.look() == {"original.jpg": True, "low.jpg": True, "lower.jpg": False}         # remembered next time
    ok(shelf.post("/api/twins/clear", json={"kind": "low", "how": "erase"}))
    settle(shelf)
    assert sorted(p.name for p in shelf.root.iterdir()) == ["low.jpg", "original.jpg"]


@pytest.mark.parametrize("harm", ["changed", "gone"])
def test_nothing_goes_when_the_better_one_is_lost(shelf, harm):
    library(shelf)
    best = shelf.root / "original.jpg"
    if harm == "gone":
        best.unlink()
    else:
        picture(9).save(best, quality=50)
    ok(shelf.post("/api/twins/clear", json={"kind": "low", "how": "erase"}))
    settle(shelf)
    assert (shelf.root / "low.jpg").exists() and (shelf.root / "lower.jpg").exists()


def test_clearing_only_the_chosen(shelf):
    was = library(shelf)
    ok(shelf.post("/api/twins/clear", json={"kind": "low", "how": "trash", "ids": [was["lower.jpg"], was["original.jpg"]]}))
    settle(shelf)
    assert set(ids(shelf)) == {"original.jpg", "low.jpg"}
    assert shelf.post("/api/twins/clear", json={"kind": "alike", "how": "erase"}).status_code == 422
    assert shelf.post("/api/twins/clear", json={"kind": "low", "how": "burn"}).status_code == 422


def test_removed_from_the_app_only(shelf):
    was = library(shelf)
    ok(shelf.post("/api/photos/hide", json={"ids": [was["original.jpg"]]}))
    assert "original.jpg" not in ids(shelf) and (shelf.root / "original.jpg").exists()
    assert ok(shelf.get("/api/status"))["hidden"] == 1 and ok(shelf.get(f"/api/photos/{was['original.jpg']}"))["hidden"]
    ok(shelf.post("/api/scan"))
    settle(shelf)
    assert "original.jpg" not in ids(shelf)
    ok(shelf.post("/api/photos/unhide", json={"all": True}))
    assert ids(shelf) == was


def test_deleting_for_good_straight_away(shelf):
    was = library(shelf)
    ok(shelf.post("/api/photos/erase", json={"ids": [was["low.jpg"]]}))
    settle(shelf)
    assert not (shelf.root / "low.jpg").exists() and set(ids(shelf)) == {"original.jpg", "lower.jpg"}
    assert ok(shelf.get("/api/trash"))["total"] == 0
    assert len(list(shelf.root.iterdir())) == 2


def test_names_given_to_faces_move_to_the_better_copy(client, album):
    from conftest import make_photo

    from visagefolio.twins import overlap
    make_photo(album / "again.jpg", "asha", seed=0)
    ok(client.post("/api/folders", json={"path": str(album)}), 201)
    settle(client)
    db, one = client.service.db, ids(client)
    pid = ok(client.post("/api/people", json={"name": "Asha"}), 201)["id"]
    face = db.value("SELECT id FROM faces WHERE photo_id=?", (one["again.jpg"],))
    ok(client.post(f"/api/people/{pid}/labels", json={"labels": [{"face_id": face, "value": 1}]}))
    client.service.twins._inherit(one["again.jpg"], one["a0.jpg"])
    assert db.value("SELECT COUNT(*) FROM labels l JOIN faces f ON f.id=l.face_id WHERE f.photo_id=?", (one["a0.jpg"],)) == 1
    box = {"x1": 0, "y1": 0, "x2": 10, "y2": 10}
    assert overlap(box, box) == 1 and overlap(box, {"x1": 20, "y1": 0, "x2": 30, "y2": 10}) == 0


def test_reading_back_what_was_saved():
    """The camera's own date survives being written by this helper, or the tests above prove nothing."""
    from visagefolio.stamps import in_file
    b = io.BytesIO()
    picture(1, (80, 60)).save(b, "jpeg", exif=camera("2024:03:05 10:00:00"))
    assert in_file(Image.open(b)) is not None


def test_files_removed_elsewhere_are_not_offered_again(shelf):
    for n in (1, 2, 3):
        p = picture(n)
        p.save(shelf.root / f"big{n}.jpg", quality=95)
        p.resize((640, 480)).save(shelf.root / f"small{n}.jpg", quality=70)
    assert len(shelf.look()) == 6
    (shelf.root / "big1.jpg").unlink()                    # the better one: the small one is the last copy now
    (shelf.root / "small2.jpg").unlink()
    ok(shelf.post("/api/twins/clear", json={"kind": "low", "how": "erase"}))
    settle(shelf)
    r = next(j for j in ok(shelf.get("/api/jobs")) if j["kind"] == "clear")["result"]
    assert (r["done"], r["gone"], r["failed"]) == (1, 2, 0)
    assert {p.name for p in shelf.root.iterdir()} == {"small1.jpg", "big2.jpg", "big3.jpg"} == set(ids(shelf))
    assert ok(shelf.get("/api/twins"))["low"]["extra"] == 0


def test_copies_are_not_offered_once_the_best_one_is_gone(shelf):
    """The copies were only compared with the best file, so without it none of them may be called the worse one."""
    p = picture(5)
    p.save(shelf.root / "best.jpg", quality=95)
    p.resize((800, 600)).save(shelf.root / "half.jpg", quality=80)
    p.resize((640, 480)).save(shelf.root / "small.jpg", quality=70)
    was = {k: v for k, v in shelf.look().items()}
    assert was == {"best.jpg": 1, "half.jpg": 0, "small.jpg": 0}
    i = ids(shelf)
    ok(shelf.post("/api/twins/spare", json={"id": i["small.jpg"], "keep": True}))       # keeping one does not make it the best
    ok(shelf.post("/api/photos/hide", json={"ids": [i["best.jpg"]]}))
    assert ok(shelf.get("/api/twins/low")) == {"total": 0, "groups": []}
    assert ok(shelf.get("/api/twins"))["low"] == {"groups": 0, "extra": 0, "bytes": 0}
    ok(shelf.post("/api/twins/clear", json={"kind": "low", "how": "erase"}))
    settle(shelf)
    assert (shelf.root / "half.jpg").exists() and (shelf.root / "small.jpg").exists()
    ok(shelf.post("/api/twins/find"))                                                   # the next check judges them anew
    settle(shelf)
    g = ok(shelf.get("/api/twins/low"))["groups"]
    assert [(x["name"], x["keep"]) for x in g[0]["photos"]] == [("half.jpg", 1), ("small.jpg", 1)]
