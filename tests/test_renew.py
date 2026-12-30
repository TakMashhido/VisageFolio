"""Moving a library from an older face model to the current one."""

import numpy as np
import pytest
from conftest import IDENTITY, PEOPLE, FakeEngine

from visagefolio import renew
from visagefolio.config import EMB_DIM, FACE_MODEL
from visagefolio.db import unpack
from visagefolio.library import Cancelled


class NewEngine(FakeEngine):
    """Describes the same people in a space that has nothing to do with the old one."""

    turn = np.random.default_rng(3).permutation(EMB_DIM)

    def __init__(self, fail_after=None):
        self.batches, self.fail_after = 0, fail_after

    def embed_augmented(self, crops, copies, seed=0):
        return super().embed_augmented(crops, copies, seed)[:, :, self.turn]

    def renew(self, crops, old):
        assert len(crops) == len(old)
        self.batches += 1
        out = []
        for c in crops:
            name = min(PEOPLE, key=lambda n: np.abs(c[50, 50].astype(int) - PEOPLE[n]).sum())
            out.append(IDENTITY[name][self.turn])
        return np.array(out, np.float32)


@pytest.fixture
def learned(service, album, refs):
    pid = service.learner.add_person("Asha")
    folder = service.paths.people / "Asha"
    for r in refs:
        (folder / r.name).write_bytes(r.read_bytes())
    service.library.add_folder(str(album))
    service.start_scan()
    service.start_training(pid)
    service.jobs.wait_idle(120)
    assert found(service) == 20
    service.db.set_setting("faces_by", "adaface+arcface")
    return service


def found(s):
    return s.db.value("SELECT COUNT(DISTINCT f.photo_id) FROM matches m JOIN faces f ON f.id=m.face_id WHERE m.state='match'")


def test_a_new_library_has_nothing_to_renew(service):
    assert not renew.due(service.db)
    assert service.db.setting("faces_by") == FACE_MODEL


def test_a_library_from_before_is_renewed(service):
    service.db.run("INSERT INTO photos(path, kind, status, size, mtime, indexed_at) VALUES ('/x.jpg','library','ok',1,1,1)")
    service.db.run("INSERT INTO faces(photo_id, emb) VALUES (1, zeroblob(2048))")
    assert renew.due(service.db)


def test_everyone_is_found_again_after_the_change(learned):
    s = learned
    versions = s.db.value("SELECT COUNT(*) FROM heads")
    s._engine = NewEngine()
    job = s.jobs.submit("scan", "x", s.renew_faces)
    s.jobs.wait_idle(120)
    assert job.state == "done", job.error
    assert not renew.due(s.db) and found(s) == 20
    assert s.db.value("SELECT COUNT(*) FROM heads") == versions + 1
    assert s.db.value("SELECT COUNT(*) FROM renewed") == 0
    faces = unpack([r["emb"] for r in s.db.all("SELECT emb FROM faces")])
    known = np.array([v[NewEngine.turn] for v in IDENTITY.values()])
    assert ((faces @ known.T).max(1) > 0.99).all()


def test_stopping_half_way_keeps_the_old_matches(learned, monkeypatch):
    s = learned
    monkeypatch.setattr(renew, "BATCH", 5)
    before = s.db.value("SELECT emb FROM faces WHERE id=1")
    engine = NewEngine()
    with pytest.raises(Cancelled):
        renew.renew(s.db, lambda: engine, s.learner.train, lambda *_: None, lambda: engine.batches >= 3)
    kept = s.db.value("SELECT COUNT(*) FROM renewed")
    assert kept == 15 and s.db.value("SELECT emb FROM faces WHERE id=1") == before
    s.learner.match()                                    # an answer given meanwhile must not wipe what is known
    assert found(s) == 20 and renew.due(s.db)
    s._engine = again = NewEngine()
    renew.renew(s.db, s.engine, s.learner.train, lambda *_: None, lambda: False)
    faces = s.db.value("SELECT COUNT(*) FROM faces")
    assert again.batches == -(-(faces - kept) // 5)      # went on from where it was
    s.learner.match()
    assert found(s) == 20


def test_stopping_between_people_does_not_mix_models(learned):
    s = learned
    s._engine = NewEngine()

    def broken(*_):
        raise Cancelled

    with pytest.raises(Cancelled):
        renew.renew(s.db, s.engine, broken, lambda *_: None, lambda: False)
    s.learner.match()                                    # new descriptions, old heads: must change nothing
    assert found(s) == 20 and renew.due(s.db)
    renew.renew(s.db, s.engine, s.learner.train, lambda *_: None, lambda: False)
    s.learner.match()
    assert found(s) == 20 and not renew.due(s.db)


def test_stopped_text_reading_stays_stopped(client, monkeypatch):
    import threading

    from visagefolio import prefs
    s, begun, go = client.service, threading.Event(), threading.Event()

    def read(j):
        begun.set()
        if j.stop.wait(10):
            go.set()
    job = s.jobs.submit("words", "Reading text in photos", read, background=True)
    assert begun.wait(10)
    assert client.post(f"/api/jobs/{job.id}/cancel").json()["ok"]
    s.jobs.wait_idle(10)
    assert go.is_set() and not prefs.load(s.db).auto_text
    monkeypatch.setattr(type(s), "start_words", lambda self: self.jobs.submit("words", "x", lambda j: None))
    client.post("/api/text/start")
    assert prefs.load(s.db).auto_text
