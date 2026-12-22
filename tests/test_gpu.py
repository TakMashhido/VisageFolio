"""Checks on the real models. Skipped automatically when the weights or a GPU are missing."""

import numpy as np
import pytest
import torch

from visagefolio.config import Paths
from visagefolio.weights import models_ready

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not (torch.cuda.is_available() and models_ready(Paths().models)), reason="needs GPU and weights"),
]


@pytest.fixture(scope="module")
def engine():
    from visagefolio.vision import VisionEngine

    return VisionEngine(Paths().models)


@pytest.fixture(scope="module")
def lfw():
    """Six photos each of a few people."""
    from visagefolio.cohort import iter_lfw

    archives = [Paths().cohort / "retrieval.zip"]
    if not archives[0].exists():
        pytest.skip("needs the LFW archive")
    out: dict[str, list] = {}
    for name, rgb in iter_lfw(archives):
        out.setdefault(name, []).append(rgb)
        if sum(len(v) >= 6 for v in out.values()) >= 6:
            break
    return {k: v[:6] for k, v in out.items() if len(v) >= 6}


def test_every_model_runs_on_the_gpu(engine):
    assert engine.on_gpu, engine.providers


def test_same_person_beats_strangers(engine, lfw):
    from visagefolio.cohort import main_face

    x, who = [], []
    for name, images in lfw.items():
        for im, faces in zip(images, engine.analyse(images), strict=True):
            x.append(main_face(faces, im.shape).emb)
            who.append(name)
    x, who = np.stack(x), np.array(who)
    sim, same = x @ x.T, who[:, None] == who[None]
    np.fill_diagonal(sim, 1)
    assert np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-3)
    assert sim[~same].max() < 0.35 < np.quantile(sim[same], 0.02)


def test_finds_faces_of_every_size(engine, lfw):
    import cv2

    canvas = np.full((3000, 4000, 3), 90, np.uint8)
    people = [v[0] for v in lfw.values()]
    for im, side, x, y in zip(people, (1800, 500, 220), (100, 2300, 3300), (300, 300, 1800), strict=False):
        canvas[y:y + side, x:x + side] = cv2.resize(im, (side, side), interpolation=cv2.INTER_CUBIC)
    faces = engine.detect(canvas)
    for side, x, y in ((1800, 100, 300), (500, 2300, 300), (220, 3300, 1800)):
        assert any(x < (f.box[0] + f.box[2]) / 2 < x + side and y < (f.box[1] + f.box[3]) / 2 < y + side for f in faces)
