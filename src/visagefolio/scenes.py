"""What a photo shows: SigLIP 2 turns pictures and words into comparable vectors, for search and collections."""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .config import Paths
from .db import Database
from .library import Cancelled
from .vision import load_image, shrink
from .weights import download

log = logging.getLogger("visagefolio.scenes")
Progress = Callable[[str, float], None]

HUB = "https://huggingface.co/google/siglip2-large-patch16-256/resolve/787800c8990e6f058423089178e718139608408c"
WEIGHTS_SHA = "fa34f822f016dbb167d8d0e3a8af99b5e199aa28573360d4295252b9ec418e2a"
TOKENS_SHA = "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322"
DIM, LAYERS, HEADS, SIDE, WORDS = 1024, 24, 16, 256, 64
SCALE, BIAS = 108.1875, -16.34375       # the model's own calibration, from similarity to the odds of a match
PLAUSIBLE = 2e-4                        # real matches score 0.001 and up, absent things far below this

# Each photo gets the one collection it fits best, or none. Every phrase is a separate description.
COLLECTIONS: dict[str, list[str]] = {
    "Screenshots": ["a screenshot of a phone app", "a screenshot of a chat conversation", "a screenshot of a website",
                    "a screenshot of a computer program", "a screenshot of a video game", "a screenshot of social media"],
    "Documents": ["a scanned document", "a photo of a page of printed text", "handwritten notes on paper",
                  "a receipt or bill", "a certificate or identity card", "slides on a projector screen"],
    "Memes and posters": ["a meme with caption text", "a poster with text", "a greeting card with a message", "a logo"],
    "Drawings and art": ["a cartoon or anime drawing", "a painting", "a digital illustration", "a pencil sketch", "a 3D render"],
    "Selfies": ["a selfie of one person", "a mirror selfie", "a selfie of two people"],
    "Portraits": ["a portrait of a person", "a person posing for a photo", "a full body photo of a person standing"],
    "Groups": ["a group photo of many people", "friends together", "a family photo", "a crowd of people"],
    "Celebrations": ["a wedding", "a birthday party with cake", "a festival with lights and decorations",
                     "a religious ceremony", "a concert or stage performance", "fireworks"],
    "Food and drink": ["a plate of food", "a meal on a table", "a dessert", "a cup of coffee or tea", "street food"],
    "Nature": ["a mountain landscape", "a forest with trees", "a field of grass", "a river or lake", "a garden"],
    "Flowers and plants": ["a close-up of a flower", "a potted plant", "leaves"],
    "Beach and sea": ["a beach", "ocean waves", "a boat on the water"],
    "Sky and sunsets": ["a sunset", "clouds in the sky", "the moon at night", "a sunrise"],
    "Cities and buildings": ["a city street", "a tall building", "a temple or monument", "a bridge", "a city at night"],
    "Animals": ["a cat", "a dog", "a bird", "an animal in the wild", "a cow", "an insect", "a fish"],
    "Travel and vehicles": ["a car", "a motorcycle", "a train or railway station", "an airplane", "a road trip"],
    "At home": ["a bedroom", "a living room", "a kitchen", "a room indoors"],
    "Things": ["a product on a table", "an electronic gadget", "clothes", "a computer and desk", "a close-up of an object"],
    "Sport": ["people playing a sport", "a cricket match", "a football match", "a gym workout"],
}
NOT_MEMORIES = ("Screenshots", "Documents", "Memes and posters")
FINE = ["a beautiful, sharp, well lit photo", "a stunning professional photograph"]
POOR = ["a blurry, dark, low quality photo", "a bad accidental photo of nothing"]


# --- the network ----------------------------------------------------------------------------------
# Declared here, like AdaFace, so no code from the model hub is ever executed.


class _Mlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(DIM, DIM * 4), nn.Linear(DIM * 4, DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(DIM, DIM) for _ in range(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = (p(x).view(b, n, HEADS, -1).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        return self.out_proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, DIM))


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer_norm1, self.layer_norm2 = nn.LayerNorm(DIM, 1e-6), nn.LayerNorm(DIM, 1e-6)
        self.self_attn, self.mlp = _Attention(), _Mlp()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


def _encoder() -> nn.ModuleDict:
    return nn.ModuleDict({"layers": nn.ModuleList(_Layer() for _ in range(LAYERS))})


class ImageTower(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embeddings = nn.ModuleDict({
            "patch_embedding": nn.Conv2d(3, DIM, 16, 16), "position_embedding": nn.Embedding((SIDE // 16) ** 2, DIM)})
        self.encoder = _encoder()
        self.post_layernorm = nn.LayerNorm(DIM, 1e-6)
        self.head = nn.ModuleDict({"attention": nn.MultiheadAttention(DIM, HEADS, batch_first=True),
                                   "layernorm": nn.LayerNorm(DIM, 1e-6), "mlp": _Mlp()})
        self.head.register_parameter("probe", nn.Parameter(torch.zeros(1, 1, DIM)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embeddings["patch_embedding"](x).flatten(2).transpose(1, 2) + self.embeddings["position_embedding"].weight
        for layer in self.encoder["layers"]:
            x = layer(x)
        x = self.post_layernorm(x)
        y = self.head["attention"](self.head.probe.expand(len(x), -1, -1), x, x, need_weights=False)[0]
        return (y + self.head["mlp"](self.head["layernorm"](y)))[:, 0]


class TextTower(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embeddings = nn.ModuleDict({
            "token_embedding": nn.Embedding(256_000, DIM), "position_embedding": nn.Embedding(WORDS, DIM)})
        self.encoder = _encoder()
        self.final_layer_norm = nn.LayerNorm(DIM, 1e-6)
        self.head = nn.Linear(DIM, DIM)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        where = self.embeddings["position_embedding"].weight
        x = self.embeddings["token_embedding"](ids).to(where) + where
        for layer in self.encoder["layers"]:
            x = layer(x)
        return self.head(self.final_layer_norm(x)[:, -1])


def scene_files(models: Path) -> tuple[Path, Path]:
    return models / "siglip2_large_256_fp16.safetensors", models / "siglip2_tokenizer.json"


def scene_model_ready(models: Path) -> bool:
    return all(p.exists() for p in scene_files(models))


def ensure_scene_model(models: Path, progress: Progress | None = None) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file

    weights, tokens = scene_files(models)
    download(f"{HUB}/tokenizer.json", tokens, TOKENS_SHA, progress)
    if weights.exists():
        return
    raw = download(f"{HUB}/model.safetensors", models / "dl" / "siglip2_large_256.safetensors", WEIGHTS_SHA, progress)
    with safe_open(raw, "pt") as f:                  # half the size and twice the speed, with matching results
        half = {k: f.get_tensor(k).half() for k in f.keys()}  # noqa: SIM118 - safe_open is not a dict
    tmp = weights.with_suffix(".tmp")
    save_file(half, tmp)
    tmp.replace(weights)
    raw.unlink()


class SceneEngine:
    """Loads the image half only while photos are being read, and the text half only once someone searches."""

    def __init__(self, models: Path) -> None:
        self.models = models
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self._towers: dict[str, nn.Module] = {}
        self._tokens = None
        self._lock = threading.RLock()

    def _tower(self, name: str) -> nn.Module:
        if name not in self._towers:
            from safetensors import safe_open

            with safe_open(scene_files(self.models)[0], "pt") as f:
                state = {k.removeprefix(name + "."): f.get_tensor(k).to(self.dtype)
                         for k in f.keys() if k.startswith(name + ".")}  # noqa: SIM118
            with torch.device("meta"):
                net = ImageTower() if name == "vision_model" else TextTower()
            net.load_state_dict(state, strict=True, assign=True)
            net.eval().requires_grad_(False)
            words = net.embeddings["token_embedding"] if name == "text_model" else None
            net.to(self.device)
            if words is not None:
                words.to("cpu")                        # a 512 MB table for looking up a few words: no need for the GPU
            self._towers[name] = net
        return self._towers[name]

    def rest(self) -> None:
        """Give the image half's memory back; searching does not need it."""
        with self._lock:
            self._towers.pop("vision_model", None)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    @torch.inference_mode()
    def images(self, squares: np.ndarray) -> np.ndarray:
        """(N, 256, 256, 3) uint8 to unit vectors."""
        with self._lock:
            x = torch.from_numpy(squares).to(self.device).permute(0, 3, 1, 2).to(self.dtype) / 127.5 - 1
            return F.normalize(self._tower("vision_model")(x).float(), dim=1).cpu().numpy()

    @torch.inference_mode()
    def texts(self, phrases: Sequence[str]) -> np.ndarray:
        with self._lock:
            if self._tokens is None:
                from tokenizers import Tokenizer

                self._tokens = Tokenizer.from_file(str(scene_files(self.models)[1]))
                self._tokens.no_padding()
                self._tokens.no_truncation()
            ids = torch.zeros(len(phrases), WORDS, dtype=torch.long)
            for i, p in enumerate(phrases):
                t = [*self._tokens.encode(p.lower(), add_special_tokens=False).ids[:WORDS - 1], 1]
                ids[i, :len(t)] = torch.tensor(t)
            out = [self._tower("text_model")(part).float() for part in ids.split(16)]
            return F.normalize(torch.cat(out), dim=1).cpu().numpy()


# --- reading the library --------------------------------------------------------------------------


def square(rgb: np.ndarray) -> np.ndarray:
    big = min(rgb.shape[:2]) > SIDE
    return cv2.resize(rgb, (SIDE, SIDE), interpolation=cv2.INTER_AREA if big else cv2.INTER_LINEAR)


def fingerprint(rgb: np.ndarray) -> bytes:
    """256 bits saying where the picture gets brighter from left to right. Survives resizing and recompression."""
    g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (17, 16), interpolation=cv2.INTER_AREA).astype(np.int16)
    return np.packbits(g[:, 1:] > g[:, :-1]).tobytes()


def sharpness(rgb: np.ndarray) -> float:
    """0 (blurred) to 1 (crisp), judged at one fixed size and at full contrast, so a dark photo is not taken for a blurred one."""
    g = cv2.cvtColor(shrink(rgb, 384), cv2.COLOR_RGB2GRAY).astype(np.float32)
    lo, hi = np.percentile(g, (1, 99))
    g = np.clip((g - lo) * np.clip(200 / max(hi - lo, 1), 1, 4), 0, 255).astype(np.uint8)
    return float(np.clip(np.log1p(cv2.Laplacian(g, cv2.CV_32F).var()) / 8, 0, 1))


class Scenes:
    def __init__(self, db: Database, paths: Paths, thumb: Callable[[int], Path],
                 engine: Callable[[], SceneEngine] | None = None) -> None:
        self.db, self.paths, self.thumb = db, paths, thumb
        self._make = engine or (lambda: SceneEngine(paths.models))
        self._engine: SceneEngine | None = None
        self._lock = threading.RLock()
        self._warmed = False
        self._index: tuple[tuple, np.ndarray, torch.Tensor] | None = None
        self._phrases: OrderedDict[str, np.ndarray] = OrderedDict()

    @property
    def ready(self) -> bool:
        return scene_model_ready(self.paths.models)

    def engine(self) -> SceneEngine:
        with self._lock:
            if self._engine is None:
                if not self.ready:
                    raise ValueError("Turn on smart search first.")
                self._engine = self._make()
            return self._engine

    def rest(self) -> None:
        """Take everything off the graphics card. The next search loads it again."""
        with self._lock:
            self._engine = self._index = None
            self._warmed = False

    def progress(self) -> dict:
        total = self.db.value("SELECT COUNT(*) FROM photos WHERE kind='library' AND status='ok'")
        done = self.db.value("""SELECT COUNT(*) FROM scenes s JOIN photos p ON p.id=s.photo_id
                                WHERE p.kind='library' AND p.status='ok'""")
        return {"ready": self.ready, "done": done, "total": total}

    def _remeasure(self) -> None:
        """Libraries read before version 1.2 have dark photos stored as blurred. Measure the doubtful ones once more."""
        if self.db.setting("sharpness") == "2":
            return
        ids = [r[0] for r in self.db.all("SELECT photo_id FROM scenes WHERE sharp<0.45")]

        def again(i: int) -> tuple[float, int] | None:
            raw = cv2.imread(str(self.thumb(i)), cv2.IMREAD_COLOR)
            return None if raw is None else (sharpness(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)), i)

        with ThreadPoolExecutor(6) as pool:
            rows = [r for r in pool.map(again, ids) if r]
        with self.db.tx() as c:
            c.executemany("UPDATE scenes SET sharp=? WHERE photo_id=?", rows)
        self.db.set_setting("sharpness", "2")

    def read(self, progress: Progress, stopped: Callable[[], bool]) -> int:
        """Describe every library photo that has no description yet, working from the saved thumbnails."""
        todo = self.db.all("""SELECT p.id, p.path FROM photos p LEFT JOIN scenes s ON s.photo_id=p.id
                              WHERE p.kind='library' AND p.status='ok' AND s.photo_id IS NULL ORDER BY p.taken_at DESC""")
        self._remeasure()
        if not todo:
            return 0
        engine = self.engine()
        vectors = self._collection_vectors()

        def prepare(r) -> tuple | None:
            try:
                raw = cv2.imread(str(self.thumb(r["id"])), cv2.IMREAD_COLOR)
                rgb = load_image(Path(r["path"]), 1024).rgb if raw is None else cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
                return r["id"], square(rgb), fingerprint(rgb), sharpness(rgb)
            except (OSError, ValueError):
                return None

        t0, done, size = time.time(), 0, 64
        try:
            with ThreadPoolExecutor(6, thread_name_prefix="scenes") as pool:
                pending = [pool.map(prepare, todo[s:s + size]) for s in range(0, min(len(todo), size * 2), size)]
                at = size * 2
                while pending:
                    if stopped():
                        raise Cancelled
                    batch = [x for x in pending.pop(0) if x]
                    if at < len(todo):
                        pending.append(pool.map(prepare, todo[at:at + size]))
                        at += size
                    if batch:
                        emb = engine.images(np.stack([b[1] for b in batch]))
                        tags, looks = self._judge(emb, vectors)
                        with self.db.tx() as c:
                            c.executemany("""INSERT OR REPLACE INTO scenes(photo_id, emb, tag, look, sharp, print)
                                             SELECT ?,?,?,?,?,? WHERE EXISTS (SELECT 1 FROM photos WHERE id=?)""", [
                                (b[0], e.astype(np.float16).tobytes(), t, float(v), b[3], b[2], b[0])
                                for b, e, t, v in zip(batch, emb, tags, looks, strict=True)])
                    done = min(done + size, len(todo))
                    progress(f"Learning what your photos show: {done:,} of {len(todo):,} "
                             f"({done / max(time.time() - t0, 1e-3):.0f} per second)", done / len(todo))
        finally:
            engine.rest()
        return done

    def _collection_vectors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        phrases = [(k, p) for k, v in COLLECTIONS.items() for p in v]
        names = np.array([k for k, _ in phrases])
        t = self.engine().texts([f"{p}." if "screenshot" in p else f"this is a photo of {p}." for _, p in phrases])
        q = self.engine().texts([*FINE, *POOR])
        return names, t, np.stack([q[:len(FINE)].mean(0), q[len(FINE):].mean(0)])

    @staticmethod
    def _judge(emb: np.ndarray, vectors: tuple) -> tuple[list[str | None], np.ndarray]:
        """The collection each photo belongs to, and how good it looks from 0 to 1."""
        names, t, q = vectors
        logits = 100 * emb @ t.T
        prob = np.exp(logits - logits.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        order = list(COLLECTIONS)
        per = np.stack([prob[:, names == k].sum(1) for k in order], 1)
        best = per.argmax(1)
        tags = [order[b] if per[i, b] >= 0.4 else None for i, b in enumerate(best)]
        looks = 1 / (1 + np.exp(-40 * (emb @ q[0] - emb @ q[1])))
        return tags, looks

    # looking things up

    def index(self) -> tuple[np.ndarray, torch.Tensor]:
        """Every description, in memory. Rebuilt when photos were added or removed."""
        with self._lock:
            stamp = tuple(self.db.one("SELECT COUNT(*), COALESCE(MAX(photo_id),0), COALESCE(SUM(photo_id),0) FROM scenes"))
            if self._index is None or self._index[0] != stamp:
                self._index = None
                rows = self.db.all("SELECT photo_id, emb FROM scenes ORDER BY photo_id")
                ids = np.array([r["photo_id"] for r in rows], np.int64)
                x = np.frombuffer(b"".join(r["emb"] for r in rows), np.float16).reshape(len(rows), DIM)
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                t = torch.from_numpy(x.copy()).to(device)
                self._index = (stamp, ids, t if device.type == "cuda" else t.float())
            return self._index[1], self._index[2]

    def _similar(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ids, x = self.index()
        if not len(ids):
            return ids, np.empty(0, np.float32)
        return ids, (x @ torch.from_numpy(v).to(x)).float().cpu().numpy()

    def warm(self) -> None:
        """Load the text half and the index quietly, so the first search is as quick as the rest."""
        with self._lock:
            if self._warmed or not self.ready:
                return
            self._warmed = True

        def load() -> None:
            try:
                self.phrase("photo")
                self.index()
            except Exception:
                log.debug("Could not load search ahead of time", exc_info=True)
        threading.Thread(target=load, name="warm-search", daemon=True).start()

    def phrase(self, text: str) -> np.ndarray:
        with self._lock:
            if text not in self._phrases:
                v = self.engine().texts([f"this is a photo of {text}.", text]).mean(0)
                self._phrases[text] = v / np.linalg.norm(v)
                while len(self._phrases) > 200:
                    self._phrases.popitem(last=False)
            self._phrases.move_to_end(text)
            return self._phrases[text]

    def search(self, text: str, allowed: set[int] | None, most: int = 1000) -> tuple[list[int], bool]:
        """Photo ids that fit the words, best first, and whether they really fit or are only the nearest there are.

        `allowed` holds what the other filters let through.
        """
        ids, sim = self._similar(self.phrase(text))
        if not len(ids):
            return [], False
        if allowed is not None:
            keep = np.isin(ids, np.fromiter(allowed, np.int64, len(allowed)))
            ids, sim = ids[keep], sim[keep]
        if not len(ids):
            return [], False
        order = np.argsort(-sim, kind="stable")
        odds = 1 / (1 + np.exp(-(SCALE * sim[order] + BIAS)))
        fits = int((odds >= max(PLAUSIBLE, 0.01 * odds[0])).sum())
        return ids[order[:min(fits or 12, most)]].tolist(), fits > 0

    def like(self, photo_id: int, most: int = 60) -> list[int]:
        row = self.db.one("SELECT emb, print FROM scenes WHERE photo_id=?", (photo_id,))
        if not row:
            return []
        ids, sim = self._similar(np.frombuffer(row["emb"], np.float16).astype(np.float32))
        order = [int(i) for i in ids[np.argsort(-sim)[:most * 12]] if i != photo_id]
        # The same picture saved ten times should take one place, not ten.
        prints, seen, out = self.prints(order), {row["print"]}, []
        for i in order:
            if (p := prints.get(i)) and p not in seen:
                seen.add(p)
                out.append(i)
        return out[:most]

    def closest(self, ids: Sequence[int], among: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """For each photo, the one among others that looks most like it, and how alike they are (1 is the same)."""
        all_ids, x = self.index()
        row = {int(i): n for n, i in enumerate(all_ids)}
        there = [i for i in among if i in row]
        who, close = np.zeros(len(ids), np.int64), np.zeros(len(ids), np.float32)
        here = [(n, row[i]) for n, i in enumerate(ids) if i in row]
        if not there or not here:
            return who, close
        names = np.array(there)
        base = x[torch.tensor([row[i] for i in there], device=x.device)]
        for s in range(0, len(here), 1024):
            part = here[s:s + 1024]
            v, j = (x[torch.tensor([r for _, r in part], device=x.device)] @ base.T).float().max(1)
            at = [n for n, _ in part]
            who[at], close[at] = names[j.cpu().numpy()], v.cpu().numpy()
        return who, close

    def prints(self, ids: Sequence[int]) -> dict[int, bytes]:
        """Fingerprints of those photos that are still in the library."""
        got: dict[int, bytes] = {}
        for s in range(0, len(ids), 900):
            part = ids[s:s + 900]
            got |= {r[0]: r[1] for r in self.db.all(
                f"""SELECT s.photo_id, s.print FROM scenes s JOIN photos p ON p.id=s.photo_id
                    WHERE p.kind='library' AND p.status='ok' AND s.photo_id IN ({','.join('?' * len(part))})""", part)}
        return got

    def look_alikes(self, ids: Sequence[int], close: float = 0.85, bits: int = 14) -> list[list[int]]:
        """Groups of photos that are nearly the same picture: resized, recompressed, or taken in a burst.

        Both signals must agree. Two different chats look alike to the network, but their light and dark areas differ.
        """
        prints = self.prints(ids)
        all_ids, x = self.index()
        keep = np.array([i in prints for i in all_ids.tolist()], bool)
        all_ids = all_ids[keep]
        n = len(all_ids)
        if n < 2:
            return []
        x = x[torch.from_numpy(np.where(keep)[0]).to(x.device)]
        code = np.stack([np.frombuffer(prints[i], np.uint8) for i in all_ids.tolist()])
        parent = np.arange(n)

        def root(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        k = min(25, n)
        for s in range(0, n, 1024):
            v, j = (x[s:s + 1024] @ x.T).float().topk(k, dim=1)
            a, c = np.where(v.cpu().numpy() >= close)
            b = j.cpu().numpy()[a, c]
            a = a + s
            other = a != b
            a, b = a[other], b[other]
            apart = np.bitwise_count(code[a] ^ code[b]).sum(1)
            drawn = np.bitwise_count(code[a] | code[b]).sum(1)          # mostly blank pictures say little: ask for more
            near = (apart <= bits) & (apart <= drawn * 0.12)
            for p, q in zip(a[near].tolist(), b[near].tolist(), strict=True):
                parent[root(p)] = root(q)
        groups: dict[int, list[int]] = {}
        for i in range(n):
            groups.setdefault(root(i), []).append(int(all_ids[i]))
        return [g for g in groups.values() if len(g) > 1]
