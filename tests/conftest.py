"""Fixtures. A fake engine turns each solid-colour "face" patch into a stable identity vector, so every test
except the ones marked gpu runs in milliseconds without model weights."""

from functools import partial

import numpy as np
import pytest
import torch
from PIL import Image

from visagefolio import heads
from visagefolio.api import Service, create_app
from visagefolio.config import EMB_DIM, Paths
from visagefolio.vision import Face

PEOPLE = {"asha": (250, 0, 0), "bela": (0, 250, 0), "chitra": (0, 0, 250), "dipa": (250, 250, 0)}
_rng = np.random.default_rng(7)
IDENTITY = {k: v / np.linalg.norm(v) for k, v in zip(PEOPLE, _rng.normal(size=(len(PEOPLE), EMB_DIM)), strict=True)}


def make_photo(path, *who, seed=0, size=(400, 200), exif_date=None):
    """A grey photo with one 60px colour patch per person, spaced 100px apart."""
    rng = np.random.default_rng(seed + 1000 * len(who))
    rgb = np.full((size[1], size[0], 3), 128, np.uint8)
    rgb[:8, :8] = rng.integers(0, 255, 3)
    for i, name in enumerate(who):
        rgb[60:120, 20 + 100 * i:80 + 100 * i] = PEOPLE[name]
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(rgb)
    exif = Image.Exif()
    if exif_date:
        exif[0x0132] = exif_date
    img.save(path, quality=98, exif=exif) if path.suffix in (".jpg", ".jpeg") else img.save(path)
    return path


class FakeEngine:
    on_gpu = True

    def analyse(self, images, sizes=()):
        out = []
        for im in images:
            faces = []
            for i in range(im.shape[1] // 100):
                centre = im[90, 50 + 100 * i].astype(int)
                name = min(PEOPLE, key=lambda n: np.abs(centre - PEOPLE[n]).sum())
                if np.abs(centre - PEOPLE[name]).sum() > 60:
                    continue
                noise = np.random.default_rng(int(im[2, 2].astype(int) @ [1, 256, 65536]) + i).normal(size=EMB_DIM)
                e = IDENTITY[name] + 0.6 * noise / np.linalg.norm(noise)
                f = Face(np.array([20 + 100 * i, 60, 80 + 100 * i, 120.0]), np.zeros((5, 2)), 0.9)
                f.crop = np.full((112, 112, 3), PEOPLE[name], np.uint8)
                f.emb, f.quality, f.brightness = e / np.linalg.norm(e), 0.8, 0.5
                faces.append(f)
            out.append(faces)
        return out

    def embed_augmented(self, crops, copies, seed=0):
        rng = np.random.default_rng(seed)
        out = np.empty((len(crops), copies, EMB_DIM), np.float32)
        for i, c in enumerate(crops):
            name = min(PEOPLE, key=lambda n: np.abs(c[50, 50].astype(int) - PEOPLE[n]).sum())
            noise = rng.normal(size=(copies, EMB_DIM))
            e = IDENTITY[name] + 0.7 * noise / np.linalg.norm(noise, axis=1, keepdims=True)
            out[i] = e / np.linalg.norm(e, axis=1, keepdims=True)
        return out


@pytest.fixture(autouse=True)
def short_training(monkeypatch):
    """Without a graphics card a full training takes a minute. These made-up faces need far fewer steps."""
    if not torch.cuda.is_available():
        monkeypatch.setattr(heads, "fit_head", partial(heads.fit_head, steps=60))


@pytest.fixture
def service(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    neg = rng.normal(size=(600, EMB_DIM)).astype(np.float32)
    neg /= np.linalg.norm(neg, axis=1, keepdims=True)
    monkeypatch.setattr("visagefolio.learning.load_cohort", lambda _: (neg, np.arange(600)))
    s = Service(Paths(tmp_path / "home"))
    s._engine = FakeEngine()
    monkeypatch.setattr(Service, "ready", property(lambda _: True))
    monkeypatch.setattr("visagefolio.api.ensure_places", lambda *_: None)          # no test may reach for the network
    yield s
    s.jobs.close()


@pytest.fixture
def client(service):
    from fastapi.testclient import TestClient

    with TestClient(create_app(service, autostart=False), headers={"X-VisageFolio": "1"}) as c:
        c.service = service
        yield c


@pytest.fixture
def album(tmp_path):
    """20 of Asha (3 with Bela), 10 of Bela alone, 5 of Chitra, 4 with nobody."""
    root = tmp_path / "album"
    for i in range(17):
        make_photo(root / f"a{i}.jpg", "asha", seed=i)
    for i in range(3):
        make_photo(root / "trip" / f"ab{i}.jpg", "asha", "bela", seed=100 + i)
    for i in range(10):
        make_photo(root / "trip" / f"b{i}.jpg", "bela", seed=200 + i)
    for i in range(5):
        make_photo(root / f"c{i}.jpg", "chitra", seed=300 + i)
    for i in range(4):
        make_photo(root / f"none{i}.jpg", seed=400 + i)
    return root


@pytest.fixture
def refs(tmp_path):
    return [make_photo(tmp_path / "refs" / f"r{i}.jpg", "asha", seed=900 + i) for i in range(6)]
