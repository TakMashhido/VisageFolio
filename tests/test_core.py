"""Geometry, augmentation, grouping and the person head."""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from PIL import Image

from visagefolio import heads
from visagefolio.learning import clean_name
from visagefolio.library import group_faces
from visagefolio.vision import TEMPLATE, MemoryGate, align, augment, load_image, similarity, yaw_from_kps


def unit(x):
    return (x / np.linalg.norm(x, axis=-1, keepdims=True)).astype(np.float32)


def cloud(rng, centre, n, spread):
    return unit(centre + spread * unit(rng.normal(size=(n, centre.shape[-1]))))


@pytest.mark.parametrize("scale", [0.4, 1.0, 9.0])
def test_alignment_lands_on_template(scale):
    a = 0.4
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * scale
    kps = (TEMPLATE @ rot.T + 60 * scale + 40).astype(np.float32)
    m = similarity(kps, TEMPLATE)
    assert np.allclose(kps @ m[:, :2].T + m[:, 2], TEMPLATE, atol=0.05)
    img = np.zeros((int(260 * scale) + 90, int(260 * scale) + 90, 3), np.uint8)
    eye = np.round(kps[0]).astype(int)
    tol = 1.5 * max(1, 1 / scale)                  # the marker itself is only placed to the nearest pixel
    r = max(int(8 * scale), 2)
    img[eye[1] - r:eye[1] + r, eye[0] - r:eye[0] + r] = 255
    out = align(img, kps)[..., 0].astype(float)
    ys, xs = np.mgrid[:112, :112]
    assert abs((xs * out).sum() / out.sum() - TEMPLATE[0, 0]) < tol
    assert abs((ys * out).sum() / out.sum() - TEMPLATE[0, 1]) < tol


def test_yaw_sign():
    turned = TEMPLATE.copy()
    turned[2, 0] += 14
    assert abs(yaw_from_kps(TEMPLATE)) < 0.1 < yaw_from_kps(turned)


def test_exif_rotation_is_applied(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6
    exif[0x0132] = "2024:05:06 07:08:09"
    Image.new("RGB", (300, 100)).save(tmp_path / "r.jpg", exif=exif)
    d = load_image(tmp_path / "r.jpg")
    assert d.rgb.shape[:2] == (300, 100) and (d.width, d.height) == (100, 300) and d.taken_at


@pytest.mark.parametrize("ext", ["heic", "png", "webp", "tiff"])
def test_formats(tmp_path, ext):
    Image.new("RGB", (64, 48), (200, 10, 10)).save(tmp_path / f"x.{ext}")
    assert abs(int(load_image(tmp_path / f"x.{ext}").rgb[20, 20, 0]) - 200) < 12


def test_damaged_photos_are_rescued_or_explained(tmp_path):
    Image.effect_noise((400, 300), 80).convert("RGB").save(tmp_path / "ok.png")
    raw = (tmp_path / "ok.png").read_bytes()
    (tmp_path / "cut.png").write_bytes(raw[:len(raw) * 2 // 3])
    assert load_image(tmp_path / "cut.png").rgb.shape == (300, 400, 3)
    for name, data, said in (("a.jpg", b"\xff\xd8\xff", "empty"), ("b.png", b"<svg xmlns='x'>" + b" " * 200, "drawing"),
                             ("c.jpg", bytes(range(256)) * 4, "damaged")):
        (tmp_path / name).write_bytes(data)
        with pytest.raises(ValueError, match=said):
            load_image(tmp_path / name)


def test_enormous_images_take_turns():
    gate, alive, most = MemoryGate(limit=100), [], []

    def work(need):
        with gate.hold(need):
            alive.append(need)
            most.append(sum(alive))
            time.sleep(0.01)
            alive.remove(need)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, [20, 400, 30, 60, 400, 20, 50, 90] * 3))
    assert max(most) == 400 and gate.used == 0          # the giants ran, and always alone


def test_an_image_bigger_than_memory_is_refused():
    gate = MemoryGate()
    with pytest.raises(ValueError, match="too large"), gate.hold(2**50):
        pass
    assert gate.used == 0


def test_augment_is_bounded_and_reproducible():
    x = torch.rand(6, 3, 112, 112) * 2 - 1
    a = augment(x, torch.Generator().manual_seed(1))
    assert a.shape == x.shape and a.abs().max() <= 1 and not torch.allclose(a, x)
    assert torch.equal(a, augment(x, torch.Generator().manual_seed(1)))


def test_grouping_separates_people():
    rng = np.random.default_rng(0)
    centres = unit(rng.normal(size=(3, 256)))
    x = np.vstack([cloud(rng, centres[0], 40, 0.7), cloud(rng, centres[1], 15, 0.7),
                   cloud(rng, centres[2], 2, 0.7), unit(rng.normal(size=(20, 256)))])
    g = group_faces(x)
    assert set(g[:40]) == {0} and set(g[40:55]) == {1} and set(g[55:]) == {-1}


def dataset(rng, hard=0):
    me, twin = unit(rng.normal(size=(2, 256)))
    twin = unit(me * 0.75 + twin)
    base = cloud(rng, me, 14, 0.9)
    pos = np.stack([unit(b + 0.6 * unit(rng.normal(size=(6, 256)))) for b in base])
    pos[:, 0] = base
    neg = unit(rng.normal(size=(1500, 256)))
    hx = cloud(rng, twin, hard, 0.7) if hard else np.empty((0, 256), np.float32)
    ds = heads.TrainSet(pos, np.arange(14), np.ones(14), neg, np.arange(1500), hx, np.arange(hard))
    return ds, cloud(rng, me, 200, 0.9), cloud(rng, twin, 200, 0.7)


def test_head_learns_and_survives_saving(tmp_path):
    ds, mine, _ = dataset(np.random.default_rng(3))
    dev = torch.device("cpu")
    fit = heads.train_person(ds, dev)
    assert fit.metrics["validated"] and fit.auto > fit.review
    assert (heads.score(fit.head, mine, dev) >= fit.auto).mean() > 0.95
    assert (heads.score(fit.head, ds.neg, dev) >= fit.auto).mean() == 0
    heads.save_head(fit, tmp_path / "h.pt")
    again, auto, review = heads.load_head(tmp_path / "h.pt", dev)
    assert (auto, review) == (fit.auto, fit.review)
    assert np.allclose(heads.score(again, mine, dev), heads.score(fit.head, mine, dev), atol=1e-4)


def test_rejections_teach_it_to_tell_siblings_apart():
    ds, mine, sibling = dataset(np.random.default_rng(4), hard=12)
    dev = torch.device("cpu")
    fit = heads.train_person(ds, dev)
    assert (heads.score(fit.head, sibling, dev) >= fit.auto).mean() < 0.02
    assert (heads.score(fit.head, mine, dev) >= fit.auto).mean() > 0.6


def test_one_wrong_reference_photo_does_no_harm():
    rng = np.random.default_rng(5)
    ds, mine, _ = dataset(rng)
    stranger = unit(rng.normal(size=256))
    ds.pos[3] = cloud(rng, stranger, 6, 0.5)
    dev = torch.device("cpu")
    fit = heads.train_person(ds, dev)
    assert fit.metrics["set_aside"] == 1 and fit.metrics["photos"] == 13
    assert (heads.score(fit.head, cloud(rng, stranger, 200, 0.7), dev) >= fit.review).mean() == 0
    assert (heads.score(fit.head, mine, dev) >= fit.auto).mean() > 0.95


def test_a_backed_up_different_look_is_kept():
    rng = np.random.default_rng(6)
    x = np.vstack([cloud(rng, unit(rng.normal(size=256)), 10, 0.6), cloud(rng, unit(rng.normal(size=256)), 4, 0.6)])
    assert heads.agrees_with_the_rest(x, np.arange(14)).all()
    assert heads.agrees_with_the_rest(x[:11], np.arange(11)).tolist() == [True] * 10 + [False]


def test_confidence_reads_the_same_for_everyone():
    c = heads.confidence(np.array([-50.0, 1.0, 5.0, 60.0]), auto=5.0, review=1.0)
    assert np.allclose(c, [0, 0.5, 0.9, 1], atol=1e-3)


@pytest.mark.parametrize(("raw", "clean"), [("  Asha   Rao ", "Asha Rao"), ("a/b\\c", "a b c"), ("..Mia..", "Mia"), ("মিতা", "মিতা")])
def test_names(raw, clean):
    assert clean_name(raw) == clean


@pytest.mark.parametrize("raw", ["", " . ", "///", "con"])
def test_bad_names(raw):
    with pytest.raises(ValueError):
        clean_name(raw)
