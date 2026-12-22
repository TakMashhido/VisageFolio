"""The activity list, time estimates, and saved settings."""

import json
import threading
import time

import numpy as np
import pytest
from conftest import make_photo
from test_app import ok, settle, teach

from visagefolio import cli, heads, prefs
from visagefolio import jobs as jobs_module
from visagefolio.api import create_app
from visagefolio.db import unpack
from visagefolio.jobs import Job
from visagefolio.library import Cancelled


def test_steps_and_time_left(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(jobs_module.time, "time", lambda: now[0])
    j = Job(1, "scan", "", "Scanning", lambda _: None)
    j.report("Looking for photos: 1,200 found", 0)
    now[0] += 10
    j.report("Watching videos: 1 of 1,001 (…)", 0.001)
    assert j.left is None                            # one count says nothing about speed
    now[0] += 50
    j.report("Watching videos: 101 of 1,001 (…)", 0.1)
    assert j.left == pytest.approx(450)
    j.report("Paused", 0.1)
    now[0] += 500
    j.report("Watching videos: 101 of 1,001 (…)", 0.1)
    now[0] += 50
    j.report("Watching videos: 201 of 1,001 (…)", 0.2)
    assert j.left == pytest.approx(400)              # the pause does not count as slowness
    looking, watching, paused = j.public()["steps"]
    assert looking["seconds"] == 10 and paused["seconds"] == 500
    assert watching == {"name": "Watching videos", "done": 201, "total": 1001, "current": True, "seconds": 100}
    j.close()
    assert j.left is None and not any(s["current"] for s in j.public()["steps"])


def test_finished_jobs_are_kept(client, album):
    ok(client.post("/api/folders", json={"path": str(album)}), 201)
    settle(client)

    def broken(job):
        job.report("Trying", 0.5)
        raise ValueError("Not today.")
    client.service.jobs.submit("sort", "Moving photos", broken)
    client.service.jobs.wait_idle()
    failed, scan = ok(client.get("/api/activity"))[:2]
    assert (failed["state"], failed["error"], failed["steps"][0]["name"]) == ("failed", "Not today.", "Trying")
    assert scan["kind"] == "scan" and scan["state"] == "done" and scan["result"]["indexed"] > 0
    assert scan["finished_at"] >= scan["started_at"] and any(s["name"] == "Analysing photos" for s in scan["steps"])
    ok(client.delete("/api/activity"))
    assert ok(client.get("/api/activity")) == []


def test_background_work_steps_aside(service):
    order, going = [], threading.Event()

    def slow(job):
        order.append("reading")
        going.set()
        while order.count("reading") == 1:
            if job.stop.is_set():
                raise Cancelled
            time.sleep(0.005)
    words = service.jobs.submit("words", "Reading", slow, background=True)
    assert going.wait(5)
    service.jobs.submit("train", "Learning", lambda _: order.append("train"))
    service.jobs.submit("twins", "Looking", lambda _: order.append("twins"))
    service.jobs.wait_idle(10)
    assert order[0] == "reading" and order[-1] == "reading" and sorted(order[1:-1]) == ["train", "twins"]
    assert words.state == "done"
    assert [r["kind"] for r in service.db.all("SELECT kind FROM activity ORDER BY id")] == ["train", "twins", "words"]


def test_background_work_can_still_be_stopped(service):
    going = threading.Event()

    def slow(job):
        going.set()
        job.stop.wait(5)
        raise Cancelled
    words = service.jobs.submit("words", "Reading", slow, background=True)
    assert going.wait(5) and service.jobs.cancel(words.id)
    service.jobs.submit("train", "Learning", lambda _: None)
    service.jobs.wait_idle(10)
    assert words.state == "cancelled"


def test_every_doubt_is_asked_about(client, tmp_path, refs):
    for i in range(30):
        make_photo(tmp_path / "many" / f"{i}.jpg", "asha", seed=500 + i)
    pid = teach(client, "Asha", refs)
    ok(client.post("/api/folders", json={"path": str(tmp_path / "many")}), 201)
    settle(client)
    client.service.db.run("UPDATE matches SET state='unsure', conf=0.5 WHERE person_id=?", (pid,))
    seen, left = set(), []
    while True:
        got = ok(client.get(f"/api/people/{pid}/review?limit=8&doubts=true"))
        left.append(got["left"])
        if not got["cards"]:
            break
        faces = {c["face_id"] for c in got["cards"]}
        assert not faces & seen
        seen |= faces
        ok(client.post(f"/api/people/{pid}/labels", json={"labels": [{"face_id": f, "value": 1} for f in faces]}))
    assert left == [30, 22, 14, 6, 0] and len(seen) == 30


def test_a_slip_is_asked_again_and_does_not_raise_the_bar(client, tmp_path, refs):
    for i in range(16):
        make_photo(tmp_path / "many" / f"{i}.jpg", "asha", seed=700 + i)
    pid = teach(client, "Asha", refs)
    ok(client.post("/api/folders", json={"path": str(tmp_path / "many")}), 201)
    settle(client)
    learner, db = client.service.learner, client.service.db
    rows = db.all("SELECT f.id, f.emb FROM faces f JOIN photos p ON p.id=f.photo_id WHERE p.kind='library'")
    x = unpack([r["emb"] for r in rows])
    ids = [rows[i]["id"] for i in np.argsort(-(x @ x.mean(0)))]        # the most typical face first
    answers = [{"face_id": f, "value": 1} for f in ids[1:]] + [{"face_id": ids[0], "value": 0}]
    ok(client.post(f"/api/people/{pid}/labels", json={"labels": answers}))

    def known_strangers():
        return learner.train_set(pid, lambda *_: None)[0].hard
    assert len(known_strangers()) == 0
    again = [c for c in ok(client.get(f"/api/people/{pid}/review?doubts=true"))["cards"] if c["why"] == "again"]
    assert [c["face_id"] for c in again] == [ids[0]]
    ok(client.post(f"/api/people/{pid}/labels", json={"labels": [{"face_id": ids[0], "value": 0}]}))
    assert len(known_strangers()) == 1 and not learner.slips(pid)      # said twice: it counts now
    ok(client.post(f"/api/people/{pid}/labels", json={"labels": [{"face_id": ids[0], "value": 1}]}))
    assert len(known_strangers()) == 0


def test_doubts_in_a_photo_already_found_are_not_asked(client, tmp_path, refs):
    make_photo(tmp_path / "many" / "a.jpg", "asha", seed=900)
    pid = teach(client, "Asha", refs)
    ok(client.post("/api/folders", json={"path": str(tmp_path / "many")}), 201)
    settle(client)
    db = client.service.db
    face = db.one("SELECT f.* FROM faces f JOIN photos p ON p.id=f.photo_id WHERE p.kind='library'")
    keys = [k for k in dict(face) if k != "id"]
    with db.tx() as c:
        c.execute(f"INSERT INTO faces({','.join(keys)}) VALUES ({','.join('?' * len(keys))})", [face[k] for k in keys])
    client.service.learner.match()
    assert sorted(r["state"] for r in db.all("SELECT state FROM matches WHERE person_id=?", (pid,))) == ["match", "repeat"]
    assert ok(client.get(f"/api/people/{pid}/review?doubts=true")) == {"left": 0, "cards": []}
    assert ok(client.get(f"/api/people/{pid}"))["unsure"] == 0


def test_answers_show_where_doubts_end():
    pos, neg, hard = np.linspace(1.5, 8, 60), np.full(20000, -6.0), np.full(30, -0.5)
    assert heads._operating_points(pos, neg, hard) == (1.0, -2.0)              # nothing known yet: ask widely
    assert heads._operating_points(pos, neg, hard, answers=40) == (1.0, 0.0)
    tough = np.append(pos, [-0.8, -0.9])
    assert heads._operating_points(tough, neg, hard, answers=40)[1] < -1.5     # faces like these were theirs


def test_only_recent_jobs_are_kept(service, monkeypatch):
    monkeypatch.setattr("visagefolio.api.KEEP_ACTIVITY", 3)
    for i in range(5):
        service.jobs.submit("read", f"Job {i}", lambda _: None, key=str(i))
    service.jobs.wait_idle()
    assert [r["title"] for r in service.db.all("SELECT title FROM activity ORDER BY id")] == ["Job 2", "Job 3", "Job 4"]


def test_settings_are_saved_and_checked(client, tmp_path):
    s = ok(client.get("/api/settings"))
    assert (s["videos"], s["scan_on_start"], s["mode"], s["ask_minutes"]) == (True, False, "move", 2)
    s = ok(client.patch("/api/settings", json={"videos": False, "mode": "copy", "ask_minutes": 5, "dest": str(tmp_path / "Sorted")}))
    assert s == ok(client.get("/api/settings"))
    assert (s["videos"], s["mode"], s["dest"], s["layout"]) == (False, "copy", str(tmp_path / "Sorted"), "person")
    assert client.service.asker.rest_after == 300
    for bad in ({"mode": "delete"}, {"ask_minutes": 0}, {"dest": "somewhere"}):
        assert client.patch("/api/settings", json=bad).status_code in (400, 422)
    assert ok(client.get("/api/settings")) == s
    client.service.db.set_setting("layout", "moon")                  # a damaged value must not lose the others
    assert prefs.load(client.service.db).mode == "copy" and prefs.load(client.service.db).layout == "person"


@pytest.mark.parametrize("on", [False, True])
def test_scan_on_start(service, album, on):
    from fastapi.testclient import TestClient
    service.library.add_folder(str(album))
    service.db.run("UPDATE folders SET scanned_at=1")
    prefs.save(service.db, {"scan_on_start": on})
    with TestClient(create_app(service), headers={"X-VisageFolio": "1"}):
        service.jobs.wait_idle()
    assert bool(service.db.one("SELECT 1 FROM activity WHERE kind='scan' AND state='done'")) is on


def test_storage_adds_up(client):
    s = ok(client.get("/api/storage"))
    assert s["database"] > 0 and s["home"] == str(client.service.paths.home) and json.dumps(s["models"])


def test_quit_waits_for_work_in_progress(client, monkeypatch):
    sent, go = threading.Event(), threading.Event()
    monkeypatch.setattr("visagefolio.api.os.kill", lambda *_: sent.set())
    svc = client.service
    svc.jobs.submit("sort", "Busy", lambda _: go.wait(20))
    while not svc.jobs.running():
        time.sleep(0.01)
    assert client.post("/api/quit").status_code == 409 and not sent.wait(0.5)
    go.set()
    svc.jobs.wait_idle(20)
    assert client.post("/api/quit").status_code == 200 and sent.wait(5)


def test_menu_entry(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.Path, "home", lambda: tmp_path)
    assert cli.shortcut(None) == 0
    entry = (tmp_path / ".local/share/applications/visagefolio.desktop").read_text()
    assert "Terminal=false" in entry and "Icon=visagefolio\n" in entry and entry.rstrip().endswith("stop")
    assert "<svg" in (tmp_path / ".local/share/icons/hicolor/scalable/apps/visagefolio.svg").read_text()
