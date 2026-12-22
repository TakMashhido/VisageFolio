"""Videos, text inside photos, photo questions, and the clean-up lists."""

import shutil
import time
from types import SimpleNamespace

import av
import numpy as np
import pytest
from conftest import make_photo
from PIL import Image, ImageFilter
from test_app import ok, settle, teach
from test_explore import FakeScenes, find, names

from visagefolio.ask import Asker
from visagefolio.db import Database
from visagefolio.scenes import Scenes, sharpness
from visagefolio.video import Clip, frame_at
from visagefolio.words import Line, Words, in_order, plain


def make_clip(path, *shots, seconds=2, fps=10, key=20, meta=None):
    """A video of still shots, each a tuple of people, shown one after the other."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / "shot.png"
    with av.open(str(path), "w") as box:
        box.metadata.update(meta or {})
        s = box.add_stream("libx264", rate=fps, options={"g": str(key), "crf": "8", "sc_threshold": "0"})
        s.codec_context.width, s.codec_context.height, s.codec_context.pix_fmt = 400, 200, "yuv444p"
        for n, who in enumerate(shots):
            rgb = np.asarray(Image.open(make_photo(tmp, *who, seed=n)).convert("RGB"))
            for _ in range(seconds * fps):
                box.mux(s.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
        box.mux(s.encode())
    tmp.unlink()
    return path


SAID = {}


class FakeText:
    def __init__(self):
        self.said = SAID

    def read(self, rgb):
        return [Line(t, 0.99, np.zeros((4, 2), np.float32)) for c, t in self.said.items() if np.abs(rgb[2, 2].astype(int) - c).sum() < 12]


@pytest.fixture
def media(client, album, refs, monkeypatch):
    monkeypatch.setattr(Scenes, "ready", property(lambda _: True))
    monkeypatch.setattr(Words, "ready", property(lambda _: True))
    monkeypatch.setattr("visagefolio.api.ensure_text_model", lambda *_: None)
    client.service.scenes._make = FakeScenes
    client.service.words._make = FakeText
    client.service.words.make_room = lambda: None         # the stand-in models take no graphics memory
    make_clip(album / "party.mp4", ("asha",), ("asha", "bela"), (), meta={"creation_time": "2023-05-06T07:08:09Z"})
    teach(client, "Asha", refs)
    ok(client.post("/api/folders", json={"path": str(album)}), 201)
    settle(client)
    return client


def test_frames_are_spread_over_the_clip(tmp_path):
    p = make_clip(tmp_path / "a.mp4", ("asha",), ("bela",), seconds=3, key=300)      # one complete picture in 6 seconds
    with Clip(p) as c:
        at = sorted(t for t, _ in c.frames())
        assert abs(c.duration - 6) < 0.2
    assert len(at) >= 3 and at[0] < 0.2 and at[-1] > 3
    assert frame_at(p, 1)[90, 50].argmax() == 0 and frame_at(p, 5)[90, 50].argmax() == 1


def test_damaged_and_silent_files(tmp_path):
    p = tmp_path / "x.mp4"
    p.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="damaged"):
        Clip(p)


def test_video_gets_one_face_per_person(media):
    v = find(media, media="video")
    assert names(v) == {"party.mp4"} and 5.5 < v["items"][0]["d"] < 6.5
    d = ok(media.get(f"/api/photos/{v['items'][0]['id']}"))
    assert len(d["faces"]) == 2
    asha = next(f for f in d["faces"] if f["state"] == "match")
    assert asha["name"] == "Asha" and 0 <= asha["at"] < 4
    assert d["t"] == pytest.approx(1683356889)
    assert "party.mp4" not in names(find(media, media="photo"))
    assert ok(media.get("/api/status"))["videos"] == 1


def test_video_can_be_watched(media):
    i = find(media, media="video")["items"][0]["id"]
    r = media.get(f"/api/photos/{i}/video", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100 and r.headers["content-type"] == "video/mp4"
    face = ok(media.get(f"/api/photos/{i}"))["faces"][0]["id"]
    for u in (f"/api/photos/{i}/full", f"/api/photos/{i}/full?face={face}", f"/api/photos/{i}/thumb", f"/api/faces/{face}/thumb"):
        assert media.get(u).headers["content-type"] == "image/jpeg"
    if shutil.which("ffmpeg"):
        assert media.get(f"/api/photos/{i}/video?convert=true").status_code == 200
    photo = find(media, media="photo")["items"][0]["id"]
    assert media.get(f"/api/photos/{photo}/video").status_code == 404


def test_videos_are_sorted_when_asked(media, tmp_path):
    pid = ok(media.get("/api/people"))[0]["id"]
    body = {"people": [pid], "mode": "move", "dest": str(tmp_path / "out")}
    every, photos = (ok(media.post("/api/sort/preview", json={**body, "videos": v})) for v in (True, False))
    assert every["videos"] == 1 and photos["videos"] == 0 and every["total"] == photos["total"] + 1


def test_live_photo_clip_stays_with_its_photo(client, tmp_path):
    root = tmp_path / "live"
    make_photo(root / "IMG_1.jpg", "asha")
    make_clip(root / "IMG_1.mov", ("asha",))
    make_clip(root / "IMG_2.mov", ("asha",))
    ok(client.post("/api/folders", json={"path": str(root)}), 201)
    settle(client)
    assert names(find(client)) == {"IMG_1.jpg", "IMG_2.mov"}


def test_text_is_found(media, album, monkeypatch):
    colour = np.asarray(Image.open(album / "none0.jpg").convert("RGB"))[2, 2].astype(int)
    monkeypatch.setitem(SAID, tuple(colour), "Café invoice\nTOTAL 450.75")
    media.service.db.run("DELETE FROM words")
    ok(media.post("/api/text/start"))
    settle(media)
    assert ok(media.get("/api/jobs"))[0]["result"]["found"] >= 1
    r = find(media, q="cafe invoice")
    assert r["items"][0]["name"] == "none0.jpg" and r["inside"] >= 1
    assert "none0.jpg" in names(find(media, q="450.75", inside="true"))
    assert find(media, q="voice", inside="true")["total"] == 0               # "invoice" is not "voice"
    assert ok(media.get(f"/api/photos/{r['items'][0]['id']}"))["text"].startswith("Café")
    make_photo(album / "none0.jpg", seed=999, size=(420, 200))                  # a changed file is read again
    SAID.clear()
    ok(media.post("/api/scan"))
    settle(media)
    assert find(media, q="cafe invoice", inside="true")["total"] == 0


def test_plain_and_reading_order():
    assert plain("  CAFÉ\nMünchner ") == "cafe munchner"
    assert plain("टिकट") == "टिकट"

    def box(x, y):
        return np.float32([[x, y], [x + 50, y], [x + 50, y + 20], [x, y + 20]])
    lines = [Line("d", 1, box(0, 80)), Line("b", 1, box(100, 3)), Line("a", 1, box(0, 0)), Line("c", 1, box(0, 40))]
    assert [x.text for x in in_order(lines)] == ["a", "b", "c", "d"]


def test_tiny_images_stay_out(media, album):
    before = find(media)["total"]
    for i in range(3):
        make_photo(album / f"icon{i}.png", seed=i, size=(9, 9))
    ok(media.post("/api/scan"))
    settle(media)
    assert find(media)["total"] == before and find(media, pile="tiny")["total"] == 3
    ok(media.post("/api/tiny/aside"))
    settle(media)
    assert not list(album.glob("icon*")) and ok(media.get("/api/status"))["tiny"] == 0
    ok(media.post(f"/api/batches/{ok(media.get('/api/batches'))[0]['id']}/undo"))
    settle(media)
    assert len(list(album.glob("icon*"))) == 3 and find(media)["total"] == before and find(media, pile="tiny")["total"] == 3


def test_blurry_and_large(media, monkeypatch):
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 255, (6, 8, 3), np.uint8)).resize((640, 480), Image.NEAREST)
    crisp, dark, soft = np.asarray(im), np.asarray(im) // 3, np.asarray(im.filter(ImageFilter.GaussianBlur(9)))
    assert sharpness(crisp) > 0.6 and sharpness(dark) > 0.6 and sharpness(soft) < 0.4
    db = media.service.db
    i = db.value("SELECT id FROM photos WHERE path LIKE '%/a0.jpg'")
    db.run("UPDATE scenes SET sharp=0.9, tag='Portraits'")
    db.run("UPDATE scenes SET sharp=0.1 WHERE photo_id=?", (i,))
    assert names(find(media, pile="blurry")) == {"a0.jpg"}
    db.run("UPDATE scenes SET tag='Screenshots' WHERE photo_id=?", (i,))
    assert find(media, pile="blurry")["total"] == 0
    monkeypatch.setattr("visagefolio.explore.LARGE", 1)
    sizes = [x["s"] for x in find(media, pile="large")["items"]]
    assert sizes == sorted(sizes, reverse=True) and len(sizes) == 40


def test_questions(media, monkeypatch):
    svc = media.service
    i = find(media, media="photo", person=ok(media.get("/api/people"))[0]["id"])["items"][0]["id"]
    assert "Turn on" in media.post(f"/api/photos/{i}/ask", json={"question": "What is this?"}).json()["detail"]
    got = {}

    def answer(rgb, question, people, faces):
        got.update(question=question, people=people, faces=faces)
        yield "A grey "
        yield "wall."
    svc.asker = SimpleNamespace(ready=True, answer=answer, rest_later=lambda: None)
    assert media.post(f"/api/photos/{i}/ask", json={"question": " What is this? "}).text == "A grey wall."
    assert got["question"] == "What is this?" and got["people"][0].startswith("Asha ") and got["faces"]
    monkeypatch.setattr(svc.jobs, "running", lambda: SimpleNamespace(kind="scan"))
    assert "busy" in media.post(f"/api/photos/{i}/ask", json={"question": "Hm?"}).json()["detail"]


def test_reading_text_steps_aside_for_a_question(media):
    svc = media.service
    svc.db.run("DELETE FROM words")
    seen = []

    class Slow(FakeText):
        def __init__(self):
            super().__init__()
            seen.append("load")

        def read(self, rgb):
            time.sleep(0.03)
            return []
    svc.words._make = Slow
    svc.words.make_room = lambda: seen.append("room")
    svc.start_words()
    while svc.jobs.running() is None:
        time.sleep(0.01)
    assert svc.free_card() and svc.words.away.is_set()
    assert "paused" in ok(media.get("/api/jobs"))[0]["message"]
    svc.asker._drop()                                # the model has given the card back
    settle(media)
    assert seen == ["room", "load", "room", "load"] and svc.words.progress()["done"] == svc.words.progress()["total"]


def test_videos_and_text_can_be_switched_off(media, album):
    ok(media.patch("/api/settings", json={"videos": False, "auto_text": False}))
    make_clip(album / "later.mp4", ("asha",))
    make_photo(album / "later.jpg", "asha", seed=77)
    ok(media.post("/api/scan"))
    settle(media)
    s = ok(media.get("/api/status"))
    assert s["videos"] == 1 and s["text"]["total"] - s["text"]["done"] == 1 and not s["text"]["auto"]
    ok(media.patch("/api/settings", json={"videos": True, "auto_text": True}))
    settle(media)
    s = ok(media.get("/api/status"))
    assert s["text"]["total"] == s["text"]["done"]                                     # carries on as soon as it is on again
    ok(media.post("/api/scan"))
    settle(media)
    assert ok(media.get("/api/status"))["videos"] == 2


def test_question_model_frees_the_card_before_others_carry_on(tmp_path):
    order = []
    a = Asker(tmp_path, lambda: order.append("room"), lambda: order.append("done"))
    a._model = object()
    a.rest()
    assert a._model is None and order == ["room", "done"]
    a.rest()                                         # nothing loaded, but whoever waits must still be told
    assert order == ["room", "done", "done"]


def test_unreadable_text_is_tried_again(media, monkeypatch):
    svc = media.service
    svc.db.run("DELETE FROM words WHERE photo_id IN (SELECT photo_id FROM words LIMIT 3)")

    class Broken:
        def read(self, rgb):
            raise RuntimeError("out of memory")
    monkeypatch.setattr(svc.words, "_make", Broken)
    left = svc.words.progress()
    svc.start_words()
    settle(media)
    assert left["total"] - left["done"] == 3 and svc.words.progress() == left


def test_reading_stops_after_the_photo_in_hand(media, album, monkeypatch):
    svc = media.service
    for i in range(9):
        make_photo(album / f"more{i}.jpg", seed=100 + i)
    ok(media.patch("/api/settings", json={"auto_text": False}))
    ok(media.post("/api/scan"))
    settle(media)
    left = svc.words.progress()["total"] - svc.words.progress()["done"]
    seen = []

    class Slow:
        def read(self, rgb):
            seen.append(1)
            if len(seen) == 2:
                svc.jobs.cancel(job.id)
            return []
    monkeypatch.setattr(svc.words, "_make", Slow)
    with svc.jobs._wake:                             # so the job is known before it starts
        job = svc.start_words()
    settle(media)
    p = svc.words.progress()
    assert job.state == "cancelled" and len(seen) == 2 and p["total"] - p["done"] == left - 2 > 0
    svc.start_words()
    settle(media)
    assert svc.words.progress()["done"] == p["total"]


def test_older_database_gains_the_new_columns(tmp_path):
    p = tmp_path / "old.db"
    db = Database(p)
    db.run("ALTER TABLE photos DROP COLUMN duration")
    db.run("ALTER TABLE faces DROP COLUMN at")
    db.run("INSERT INTO photos(path,kind,size,mtime,width,height,taken_at,status,indexed_at) VALUES ('/a.png','library',9,1,9,9,1,'ok',1)")
    db.run("INSERT INTO photos(path,kind,size,mtime,width,height,taken_at,status,indexed_at) VALUES ('/b.png','library',9,1,900,9,1,'ok',1)")
    again = Database(p)
    assert [r["status"] for r in again.all("SELECT status, duration FROM photos ORDER BY path")] == ["tiny", "ok"]
    assert again.all("SELECT at FROM faces") == []
