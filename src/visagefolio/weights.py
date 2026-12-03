"""Model weights: verified downloads and the AdaFace IR-101 network definition."""

from __future__ import annotations

import contextlib
import hashlib
import io
import urllib.request
import warnings
import zipfile
from collections.abc import Callable
from pathlib import Path

import torch
from torch import nn

ANTELOPE_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/antelopev2.zip"
ANTELOPE_SHA = "8e182f14fc6e80b3bfa375b33eb6cff7ee05d8ef7633e738d1c89021dcf0c5c5"
ADAFACE_URL = "https://huggingface.co/minchul/cvlface_adaface_ir101_webface12m/resolve/main/model.safetensors"
ADAFACE_SHA = "2ea535a43877bd3de8091903935c783ce335be66a9f8917fae9a7a18ae4bbf56"
LVFACE_URL = ("https://huggingface.co/bytedance-research/LVFace/resolve/b12702ab1f5c721748e054a66dc90e1edd1f0724/"
              "LVFace-B_Glint360K/LVFace-B_Glint360K.onnx")
LVFACE_SHA = "9d834ed8e927fd35b9123b2bf97c40aad05785b1f9ecfb1c4c1f6242d38d1382"
LFW_URL = "https://huggingface.co/datasets/vilsonrodrigues/lfw/resolve/main/lfw_multifaces-{part}.zip"

Progress = Callable[[str, float], None]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, digest: str | None, progress: Progress | None = None, tries: int = 6) -> Path:
    """Resumable download; the file only appears under its final name once its checksum matches."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last: Exception | None = None
    for _ in range(tries):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                resumed = have > 0 and r.status == 206
                total = int(r.headers.get("Content-Length") or 0) + (have if resumed else 0)
                done = have if resumed else 0
                with part.open("ab" if resumed else "wb") as f:
                    while chunk := r.read(1 << 18):
                        f.write(chunk)
                        done += len(chunk)
                        if progress and total:
                            progress(dest.name, done / total)
            if total and part.stat().st_size < total:
                continue
            if digest and sha256(part) != digest:
                part.unlink()
                raise RuntimeError(f"Checksum mismatch for {dest.name}; the partial file was removed.")
            part.replace(dest)
            return dest
        except OSError as e:            # URLError, timeouts and resets are all OSErrors
            last = e
    raise RuntimeError(f"Could not download {dest.name} after {tries} tries: {last}")


def model_files(models: Path) -> dict[str, Path]:
    return {
        "detector": models / "scrfd_10g_bnkps_fp16.onnx",
        "lvface": models / "lvface_b_glint360k_fp16.onnx",
        "adaface": models / "adaface_ir101_webface12m.safetensors",
    }


def models_ready(models: Path) -> bool:
    return all(p.exists() for p in model_files(models).values())


def _half_precision(model: bytes, dest: Path) -> None:
    """Store a 16-bit copy: about 1.7x faster on the GPU with matching output (cosine > 0.99999)."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    # The converter prints graph nodes and warns about clamping tiny constants; neither matters here.
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        converted = convert_float_to_float16(onnx.load_from_string(model), keep_io_types=True)
    tmp = dest.with_suffix(".tmp")
    onnx.save(converted, str(tmp))
    tmp.replace(dest)


def ensure_models(models: Path, progress: Progress | None = None) -> dict[str, Path]:
    files = model_files(models)
    if not files["detector"].exists():
        archive = download(ANTELOPE_URL, models / "dl" / "antelopev2.zip", ANTELOPE_SHA, progress)
        with zipfile.ZipFile(archive) as z:
            _half_precision(z.read(f"antelopev2/{files['detector'].name.replace('_fp16', '')}"), files["detector"])
        archive.unlink()
    if not files["lvface"].exists():
        full = download(LVFACE_URL, models / "dl" / "lvface_b_glint360k.onnx", LVFACE_SHA, progress)
        _half_precision(full.read_bytes(), files["lvface"])
        full.unlink()
    download(ADAFACE_URL, files["adaface"], ADAFACE_SHA, progress)
    return files


# --- AdaFace IR-101 -------------------------------------------------------------------------------
# Re-declared here (rather than loading the hub repo's code) so no remote Python is ever executed.


class _Block(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int) -> None:
        super().__init__()
        self.shortcut_layer = (
            nn.MaxPool2d(1, stride)
            if c_in == c_out
            else nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))
        )
        self.res_layer = nn.Sequential(
            nn.BatchNorm2d(c_in),
            nn.Conv2d(c_in, c_out, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.PReLU(c_out),
            nn.Conv2d(c_out, c_out, 3, stride, 1, bias=False),
            nn.BatchNorm2d(c_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res_layer(x) + self.shortcut_layer(x)


class AdaFaceIR101(nn.Module):
    """112x112 RGB in [-1, 1] -> 512-d feature. The feature's norm tracks image quality."""

    def __init__(self) -> None:
        super().__init__()
        self.input_layer = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.PReLU(64))
        blocks: list[nn.Module] = []
        c_in = 64
        for c_out, n in ((64, 3), (128, 13), (256, 30), (512, 3)):
            for i in range(n):
                blocks.append(_Block(c_in, c_out, 2 if i == 0 else 1))
                c_in = c_out
        self.body = nn.Sequential(*blocks)
        self.output_layer = nn.Sequential(
            nn.BatchNorm2d(512), nn.Dropout(0.4), nn.Flatten(), nn.Linear(512 * 49, 512),
            nn.BatchNorm1d(512, affine=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output_layer(self.body(self.input_layer(x)))


def load_adaface(path: Path, device: torch.device) -> AdaFaceIR101:
    from safetensors.torch import load_file

    state = {k.removeprefix("model.net."): v for k, v in load_file(path).items()}
    net = AdaFaceIR101()
    net.load_state_dict(state, strict=True)
    net.eval().requires_grad_(False)
    return net.to(device, memory_format=torch.channels_last)
