"""Pixels to identity vectors: decode, detect, align, augment, embed."""

from __future__ import annotations

import logging
import math
import os
import threading
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(300_000_000))       # read once, when cv2 loads

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile, ImageOps
from pillow_heif import register_heif_opener

from .config import DET_SIZES, DET_THRESHOLD, EMB_DIM, EMBED_BATCH, MIN_FACE_PX
from .stamps import in_file
from .weights import load_adaface, model_files

register_heif_opener()
ImageFile.LOAD_TRUNCATED_IMAGES = True               # a photo missing its last rows still shows who is in it
warnings.filterwarnings("ignore", module=r"PIL\.")   # damaged metadata is common and harmless
Image.MAX_IMAGE_PIXELS = None                        # MemoryGate decides, by what this computer can hold
log = logging.getLogger("visagefolio.vision")

# Canonical five-point layout (eyes, nose, mouth corners) both recognisers were trained on.
TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)
MAX_DECODE_SIDE = 4096


@dataclass
class Face:
    box: np.ndarray          # x1, y1, x2, y2 in pixels of the upright image
    kps: np.ndarray          # (5, 2)
    score: float
    crop: np.ndarray | None = None      # 112x112x3 RGB
    emb: np.ndarray | None = None       # (1024,) unit length
    quality: float = 0.0                # 0..1
    yaw: float = 0.0                    # -1 (one profile) .. 0 (frontal) .. 1 (other profile)
    brightness: float = 0.0
    at: float | None = None             # seconds into a video


@dataclass
class Decoded:
    rgb: np.ndarray
    width: int
    height: int
    taken_at: float | None
    duration: float | None = None       # seconds, for a video


# --- image loading --------------------------------------------------------------------------------


def _free_memory() -> int:
    """Bytes this computer can still hand out without swapping."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 4 * 2**30


class MemoryGate:
    """Lets many ordinary photos decode at once, but makes enormous ones take turns."""

    def __init__(self, limit: int = 2 * 2**30) -> None:
        self.limit, self.used = limit, 0
        self._free = threading.Condition()

    @contextmanager
    def hold(self, need: int) -> Iterator[None]:
        with self._free:
            # Something bigger than the whole limit may run, alone.
            self._free.wait_for(lambda: self.used == 0 or self.used + need <= self.limit)
            if need > 100 * 2**20 and need > 0.7 * (free := _free_memory()):
                raise ValueError(f"This image is too large to open safely: it needs {need / 2**30:.0f} GB of memory "
                                 f"and {free / 2**30:.0f} GB is free.")
            self.used += need
        try:
            yield
        finally:
            with self._free:
                self.used -= need
                self._free.notify_all()


GATE = MemoryGate()


def load_image(path: Path, max_side: int = MAX_DECODE_SIDE) -> Decoded:
    """Decode upright RGB. Raises OSError/ValueError when the file is not a readable image."""
    try:
        return _load(path, max_side)
    except (OSError, SyntaxError) as e:
        if isinstance(e, FileNotFoundError | PermissionError):
            raise
        return _salvage(path, max_side, e)


def _load(path: Path, max_side: int) -> Decoded:
    with Image.open(path) as img:                    # reads the header only
        w, h = img.size
        img.draft("RGB", (max_side, max_side))       # lets libjpeg skip work on very large files
        # Four bytes a pixel, and a second full-size copy while transparency or rotation is handled.
        with GATE.hold(img.width * img.height * 4 * 2):
            taken = in_file(img)
            if max(img.size) > max_side:             # shrink first, so every later copy is small
                img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS, reducing_gap=2.0)
            img = ImageOps.exif_transpose(img)
            if (img.width >= img.height) != (w >= h):
                w, h = h, w
            if img.mode in ("RGBA", "LA", "P"):
                rgba = img.convert("RGBA")
                img = Image.new("RGB", rgba.size, (255, 255, 255))
                img.paste(rgba, mask=rgba.getchannel("A"))
            return Decoded(np.asarray(img.convert("RGB")), w, h, taken)


def _salvage(path: Path, max_side: int, reason: Exception) -> Decoded:
    """Second chance for photos with damaged metadata or an unusual layout, using a more forgiving decoder."""
    raw = np.fromfile(path, np.uint8)
    if len(raw) < 100:
        raise ValueError("The file is empty.") from reason
    if raw[:1000].tobytes().lstrip().startswith((b"<svg", b"<?xml", b"<!DOCTYPE", b"<html")):
        raise ValueError("This is a drawing or web page saved with a photo's file name.") from reason
    with GATE.hold(GATE.limit):
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("The file is damaged and cannot be opened.") from reason
        h, w = bgr.shape[:2]
        return Decoded(cv2.cvtColor(shrink(bgr, max_side), cv2.COLOR_BGR2RGB), w, h, None)


# --- geometry -------------------------------------------------------------------------------------


def similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares rotation + uniform scale + shift (Umeyama), as a 2x3 matrix."""
    ms, md = src.mean(0), dst.mean(0)
    s, d = src - ms, dst - md
    u, sv, vt = np.linalg.svd(d.T @ s / len(src))
    sign = np.array([1.0, np.sign(np.linalg.det(u) * np.linalg.det(vt)) or 1.0])
    rot = u @ np.diag(sign) @ vt
    scale = (sv * sign).sum() / max(s.var(0).sum(), 1e-9)
    return np.hstack([scale * rot, (md - scale * rot @ ms)[:, None]]).astype(np.float32)


def align(rgb: np.ndarray, kps: np.ndarray) -> np.ndarray:
    m = similarity(kps, TEMPLATE)
    scale = math.hypot(m[0, 0], m[1, 0])
    if scale < 0.5:
        # A direct warp would skip pixels on large faces and alias; shrink the neighbourhood first.
        k = max(scale * 1.5, 0.02)
        lo = np.floor(kps.min(0) - 90 / scale).astype(int).clip(0)
        hi = np.ceil(kps.max(0) + 90 / scale).astype(int)
        roi = rgb[lo[1]:hi[1], lo[0]:hi[0]]
        small = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        ratio = np.array([small.shape[1] / roi.shape[1], small.shape[0] / roi.shape[0]], np.float32)
        return cv2.warpAffine(small, similarity((kps - lo) * ratio, TEMPLATE), (112, 112))
    return cv2.warpAffine(rgb, m, (112, 112), flags=cv2.INTER_LINEAR)


def yaw_from_kps(kps: np.ndarray) -> float:
    """Signed head turn from how far the nose sits off the midpoint between the eyes."""
    left, right, nose = kps[0], kps[1], kps[2]
    axis = right - left
    span = float(np.linalg.norm(axis))
    if span < 1e-3:
        return 1.0
    along = float((nose - left) @ axis) / span**2
    return float(np.clip((along - 0.5) * 2, -1, 1))


def _nms(boxes: np.ndarray, scores: np.ndarray, thr: float = 0.4) -> list[int]:
    order = scores.argsort()[::-1]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep: list[int] = []
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(int(i))
        lt = np.maximum(boxes[i, :2], boxes[rest, :2])
        rb = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = np.clip(rb - lt, 0, None).prod(1)
        order = rest[inter / (area[i] + area[rest] - inter + 1e-9) <= thr]
    return keep


# --- augmentation ---------------------------------------------------------------------------------


def augment(crops: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Simulate how the same face looks in worse photos. crops: (N, 3, 112, 112) in [-1, 1].

    Each sample draws its own subset of: exposure/contrast/colour shift, low resolution, blur, sensor
    noise, a small misalignment, and an occluding patch (hand, hair, sunglasses, mask).
    """
    n, dev = len(crops), crops.device

    def u(lo: float, hi: float, *shape: int) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(n, *shape, device=dev, generator=gen)

    def on(p: float) -> torch.Tensor:
        return (torch.rand(n, 1, 1, 1, device=dev, generator=gen) < p).float()

    ang, sc = u(-0.12, 0.12), u(0.93, 1.07)
    theta = torch.stack(
        [torch.stack([sc * ang.cos(), -sc * ang.sin(), u(-0.05, 0.05)], 1),
         torch.stack([sc * ang.sin(), sc * ang.cos(), u(-0.05, 0.05)], 1)], 1)
    x = F.grid_sample(crops, F.affine_grid(theta, list(crops.shape), align_corners=False),
                      padding_mode="border", align_corners=False)

    x01 = (x + 1) / 2
    x01 = x01.clamp(1e-4, 1) ** torch.exp(u(-0.6, 0.6, 1, 1, 1))
    x01 = (x01 - 0.5) * u(0.65, 1.3, 1, 1, 1) + 0.5 + u(-0.08, 0.08, 1, 1, 1)
    x01 = x01 * u(0.88, 1.12, 3, 1, 1)
    grey = x01.mean(1, keepdim=True)
    m = on(0.15)
    x = (m * grey + (1 - m) * x01).clamp(0, 1) * 2 - 1

    m = on(0.45)
    side = int(torch.randint(20, 57, (1,), device=dev, generator=gen))
    low = F.interpolate(F.interpolate(x, size=side, mode="area"), size=112, mode="bilinear", align_corners=False)
    x = m * low + (1 - m) * x
    m = on(0.25)
    x = m * F.avg_pool2d(x, 5, 1, 2, count_include_pad=False) + (1 - m) * x
    x = x + on(0.3) * torch.randn(x.shape, device=dev, generator=gen) * 0.08

    ys = torch.arange(112, device=dev).view(1, 1, 112, 1)
    xs = torch.arange(112, device=dev).view(1, 1, 1, 112)
    cy, cx, hh, hw = u(0, 112, 1, 1, 1), u(0, 112, 1, 1, 1), u(8, 24, 1, 1, 1), u(8, 34, 1, 1, 1)
    patch = (((ys - cy).abs() < hh) & ((xs - cx).abs() < hw)).float() * on(0.35)
    return (x * (1 - patch) + u(-1, 1, 1, 1, 1) * patch).clamp(-1, 1)


# --- engine ---------------------------------------------------------------------------------------


class VisionEngine:
    """Owns the GPU models. Calls are serialised, so any thread may use it."""

    def __init__(self, models_dir: Path) -> None:
        import onnxruntime as ort

        # torch is imported first and brings the CUDA runtime; this resolves any library it did not load.
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        files = model_files(models_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda_ok = self.device.type == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers()
        providers: list = ["CPUExecutionProvider"]
        if cuda_ok:
            providers.insert(0, ("CUDAExecutionProvider", {
                "arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC"}))
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.det = ort.InferenceSession(str(files["detector"]), opts, providers=providers)
        self.lv = ort.InferenceSession(str(files["lvface"]), opts, providers=providers)
        self.ada = load_adaface(files["adaface"], self.device)
        self.providers = {"detector": self.det.get_providers()[0], "lvface": self.lv.get_providers()[0]}
        self.on_gpu = self.device.type == "cuda" and all(
            p == "CUDAExecutionProvider" for p in self.providers.values())
        if self.device.type == "cuda" and not self.on_gpu:
            log.warning("ONNX Runtime fell back to the CPU: %s", self.providers)
        self.lock = threading.RLock()

    # detection

    def _detect_at(self, rgb: np.ndarray, size: int, thr: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = rgb.shape[:2]
        scale = size / max(h, w)
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        img = cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interp)
        # Pad only to the next multiple of 32: a 3:2 photo then costs a third less than a square canvas.
        ph, pw = (-img.shape[0]) % 32, (-img.shape[1]) % 32
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT)
        blob = ((img.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]
        out = self.det.run(None, {self.det.get_inputs()[0].name: blob})
        boxes, scores, points = [], [], []
        for i, stride in enumerate((8, 16, 32)):
            s = out[i].reshape(-1)
            idx = np.where(s >= thr)[0]
            if not idx.size:
                continue
            cols = blob.shape[3] // stride
            cell = idx // 2                           # two anchors per cell
            centre = np.stack([cell % cols, cell // cols], 1).astype(np.float32) * stride
            d = out[i + 3].reshape(-1, 4)[idx] * stride
            k = out[i + 6].reshape(-1, 10)[idx].reshape(-1, 5, 2) * stride
            boxes.append(np.hstack([centre - d[:, :2], centre + d[:, 2:]]))
            points.append(centre[:, None] + k)
            scores.append(s[idx])
        if not boxes:
            return np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty((0, 5, 2), np.float32)
        return np.vstack(boxes) / scale, np.concatenate(scores), np.vstack(points) / scale

    def detect(self, rgb: np.ndarray, thr: float = DET_THRESHOLD, sizes: Sequence[int] = ()) -> list[Face]:
        long_side = max(rgb.shape[:2])
        sizes = sizes or [s for s in DET_SIZES if s == DET_SIZES[0] or long_side > DET_SIZES[0] * 1.25]
        with self.lock:
            parts = [self._detect_at(rgb, s, thr) for s in sizes]
        boxes, scores, kps = (np.concatenate(p) for p in zip(*parts, strict=True))
        faces = []
        h, w = rgb.shape[:2]
        for i in _nms(boxes, scores):
            box = np.clip(boxes[i], 0, [w, h, w, h])
            if min(box[2] - box[0], box[3] - box[1]) >= MIN_FACE_PX:
                faces.append(Face(box, kps[i], float(scores[i])))
        return faces

    # embedding

    def to_tensor(self, crops: list[np.ndarray]) -> torch.Tensor:
        t = torch.from_numpy(np.stack(crops)).to(self.device)
        return t.permute(0, 3, 1, 2).float().div_(127.5).sub_(1)

    @torch.inference_mode()
    def embed_tensor(self, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """(N, 3, 112, 112) -> unit vectors (N, 1024) and AdaFace feature norms (N,)."""
        embs, norms = [], []
        with self.lock:
            for part in x.split(EMBED_BATCH):
                both = torch.cat([part, part.flip(3)])               # average with the mirror image
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                    a = self.ada(both.contiguous(memory_format=torch.channels_last))
                a = a.float()
                a = a[: len(part)] + a[len(part):]
                norms.append(a.norm(dim=1).cpu() / 2)
                embs.append(torch.cat([F.normalize(a), self._second(both)], 1).div(math.sqrt(2)).cpu())
        if not embs:
            return np.empty((0, EMB_DIM), np.float32), np.empty(0, np.float32)
        return torch.cat(embs).numpy(), torch.cat(norms).numpy()

    def _second(self, both: torch.Tensor) -> torch.Tensor:
        """LVFace's view of faces that are followed by their mirror images. Sees differently from AdaFace, so they correct each other."""
        r = torch.from_numpy(self.lv.run(None, {self.lv.get_inputs()[0].name: both.cpu().numpy()})[0]).to(self.device)
        return F.normalize(r[: len(r) // 2] + r[len(r) // 2:])

    @torch.inference_mode()
    def renew(self, crops: list[np.ndarray], old: np.ndarray) -> np.ndarray:
        """Descriptions for faces described by an earlier version. AdaFace was part of that too, so its half is kept."""
        x, second = self.to_tensor(crops), []
        with self.lock:
            for part in x.split(EMBED_BATCH):
                second.append(self._second(torch.cat([part, part.flip(3)])))
        first = F.normalize(torch.from_numpy(old[:, :EMB_DIM // 2]).to(self.device))
        return torch.cat([first, torch.cat(second)], 1).div(math.sqrt(2)).cpu().numpy()

    def analyse(self, images: list[np.ndarray], sizes: Sequence[int] = ()) -> list[list[Face]]:
        """Detect and embed every face in a batch of photos."""
        per_image = [self.detect(im, sizes=sizes) for im in images]
        for im, faces in zip(images, per_image, strict=True):
            for f in faces:
                f.crop = align(im, f.kps)
        flat = [f for faces in per_image for f in faces]
        if flat:
            embs, norms = self.embed_tensor(self.to_tensor([f.crop for f in flat]))
            for f, e, n in zip(flat, embs, norms, strict=True):
                grey = cv2.cvtColor(f.crop, cv2.COLOR_RGB2GRAY)
                size = min(f.box[2] - f.box[0], f.box[3] - f.box[1])
                f.emb, f.yaw, f.brightness = e, yaw_from_kps(f.kps), float(grey.mean() / 255)
                f.quality = quality(float(n), float(size), f.score)
        return per_image

    def embed_augmented(self, crops: list[np.ndarray], copies: int, seed: int = 0) -> np.ndarray:
        """(len(crops), copies, 1024). Copy 0 is always the untouched crop."""
        gen = torch.Generator(self.device).manual_seed(seed)
        out = np.empty((len(crops), copies, EMB_DIM), np.float32)
        for s in range(0, len(crops), 64):
            base = self.to_tensor(crops[s:s + 64])
            for c in range(copies):
                out[s:s + 64, c] = self.embed_tensor(base if c == 0 else augment(base, gen))[0]
        return out


def quality(norm: float, size_px: float, det_score: float) -> float:
    """Blend of recogniser confidence, face size and detector confidence, each squashed to 0..1."""
    q_norm = np.clip((norm - 8) / 16, 0, 1)
    q_size = np.clip((size_px - 20) / 90, 0, 1)
    q_det = np.clip((det_score - 0.5) / 0.35, 0, 1)
    return float(0.5 * q_norm + 0.3 * q_size + 0.2 * q_det)


def encode_jpeg(rgb: np.ndarray, q: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


def decode_jpeg(data: bytes) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def shrink(rgb: np.ndarray, side: int) -> np.ndarray:
    k = side / max(rgb.shape[:2])
    return rgb if k >= 1 else cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
