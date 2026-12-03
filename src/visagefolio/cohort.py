"""A crowd of strangers. Training needs thousands of "not this person" faces, and accuracy needs a public
test set; both come from Labeled Faces in the Wild, embedded locally on first run."""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .config import EMB_DIM, Paths
from .vision import Face, VisionEngine, align, decode_jpeg, encode_jpeg
from .weights import LFW_URL, download

LFW_SHA = {
    "ingestion": "903ce6443af7ae67eb2dc84d15f112e47fa53e5f52b4c764a919e3026c1cf136",
    "retrieval": "817f775fcc3ae3bba896cd56caf26a06f1475055726698bb4463fcc5bf7bd306",
}
Progress = Callable[[str, float], None]


def cohort_file(paths: Paths) -> Path:
    return paths.cohort / "strangers-lvface.npz"


def lfw_archives(paths: Paths, progress: Progress | None = None) -> list[Path]:
    return [download(LFW_URL.format(part=p), paths.cohort / f"{p}.zip", LFW_SHA[p], progress) for p in LFW_SHA]


def iter_lfw(archives: list[Path]) -> Iterator[tuple[str, np.ndarray]]:
    for a in archives:
        with zipfile.ZipFile(a) as z:
            for name in sorted(n for n in z.namelist() if n.endswith(".jpg")):
                person = re.sub(r"_\d+$", "", Path(name).stem)
                yield person, np.asarray(Image.open(io.BytesIO(z.read(name))).convert("RGB"))


def main_face(faces: list[Face], shape: tuple[int, ...]) -> Face | None:
    """LFW photos are centred on their subject; ignore bystanders."""
    centre = np.array([shape[1], shape[0]]) / 2
    return min(faces, key=lambda f: float(np.linalg.norm((f.box[:2] + f.box[2:]) / 2 - centre)), default=None)


def build_cohort(engine: VisionEngine, paths: Paths, progress: Progress) -> None:
    """One clean and one degraded view of every stranger, so low quality alone never looks like a match."""
    if cohort_file(paths).exists():
        return
    if (before := paths.cohort / "strangers.npz").exists():
        return _rebuild(engine, before, cohort_file(paths), progress)
    archives = lfw_archives(paths, progress)
    total = sum(len(zipfile.ZipFile(a).namelist()) - 1 for a in archives)
    names: list[str] = []
    jpgs: list[bytes] = []
    chunks: list[np.ndarray] = []
    crops: list[np.ndarray] = []

    def flush() -> None:
        if crops:
            chunks.append(engine.embed_augmented(crops, 2, seed=len(names)).astype(np.float16))
            crops.clear()

    for i, (person, rgb) in enumerate(iter_lfw(archives)):
        face = main_face(engine.detect(rgb), rgb.shape)
        if face is None:
            continue
        crops.append(align(rgb, face.kps))
        jpgs.append(encode_jpeg(crops[-1], 94))
        names.append(person)
        if len(crops) == 64:
            flush()
            progress("Studying strangers' faces", i / total)
    flush()
    _store(cohort_file(paths), emb=np.concatenate(chunks), names=np.array(names),
           jpg=np.frombuffer(b"".join(jpgs), np.uint8), jpg_end=np.cumsum([len(j) for j in jpgs]))


def _store(dest: Path, **arrays: np.ndarray) -> None:
    tmp = dest.with_name("strangers.tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(dest)


def _rebuild(engine: VisionEngine, before: Path, dest: Path, progress: Progress) -> None:
    """The same strangers seen by the current face model, from the faces an earlier version cut out."""
    with np.load(before) as d:
        names, data, end = d["names"], d["jpg"], d["jpg_end"]
    chunks = []
    for s in range(0, len(names), 64):
        crops = [decode_jpeg(data[end[i - 1] if i else 0:end[i]].tobytes()) for i in range(s, min(s + 64, len(names)))]
        chunks.append(engine.embed_augmented(crops, 2, seed=s + len(crops)).astype(np.float16))
        progress("Studying strangers' faces", s / len(names))
    _store(dest, emb=np.concatenate(chunks), names=names, jpg=data, jpg_end=end)


def load_strangers(paths: Paths) -> tuple[np.ndarray, np.ndarray]:
    """Unit embeddings (N, 2, D) as [clean, degraded], and each face's identity name."""
    f = cohort_file(paths)
    if not f.exists():
        raise ValueError("Setup is not finished: run “visagefolio setup” first.")
    with np.load(f) as d:
        x = d["emb"].astype(np.float32)
        return x / np.maximum(np.linalg.norm(x, axis=2, keepdims=True), 1e-6), d["names"]


def stranger_crops(paths: Paths, index: np.ndarray) -> list[np.ndarray]:
    """Aligned 112x112 crops, for the benchmark's own reference photos."""
    with np.load(cohort_file(paths)) as d:
        data, end = d["jpg"], d["jpg_end"]
        return [decode_jpeg(data[end[i - 1] if i else 0:end[i]].tobytes()) for i in index]


@lru_cache(maxsize=1)
def _load(path: str) -> tuple[np.ndarray, np.ndarray]:
    x, names = load_strangers(Paths(Path(path)))
    return x.reshape(-1, EMB_DIM), np.repeat(np.unique(names, return_inverse=True)[1], 2)


def load_cohort(paths: Paths) -> tuple[np.ndarray, np.ndarray]:
    """Training view of the strangers: embeddings (2N, D) and identity ids (2N,)."""
    return _load(str(paths.home))
