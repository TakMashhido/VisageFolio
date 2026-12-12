"""Questions about one photo, answered by a small vision-language model on this computer (Qwen3.5 2B).

The model needs most of a 6 GB card, so it is loaded for a question and put away again soon after the last one.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .vision import shrink
from .weights import download

# transformers would otherwise fetch extra program code from the internet while it runs. Everything the model needs is
# in its folder, so both switches go off before the library is first imported.
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["HF_HUB_OFFLINE"] = "1"

log = logging.getLogger("visagefolio.ask")
Progress = Callable[[str, float], None]
HUB = "https://huggingface.co/Qwen/Qwen3.5-2B/resolve/main/"
WEIGHTS = "model.safetensors-00001-of-00001.safetensors"
FILES = ("config.json", "preprocessor_config.json", "video_preprocessor_config.json",
         "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt", "chat_template.jinja",
         "model.safetensors.index.json", WEIGHTS)
SIDE = 1024                      # longest side the model sees
REST_AFTER = 120                 # seconds without a question before the model gives its memory back
RULES = ("You help someone look through their own photo library. Answer from what is visible in the photo, in the language "
         "of the question, in plain short sentences. If something cannot be seen or read clearly, say so instead of guessing. "
         "Never recognise anyone by their face, not even famous people, and do not guess age, health, religion or ethnicity.")
# A small model follows what stands next to the question far better than what it was told at the start.
NAMED = "\n\n(People in this photo: {}. Use only these names. Call anyone else a man, a woman, a child or a person.)"
UNNAMED = ("\n\n(Do not write the name of any person, even if you recognise them. Say a man, a woman, a child or a person. "
           "If I asked who someone is, say you cannot tell who it is, and describe what they are wearing or doing.)")


def ask_folder(models: Path) -> Path:
    return models / "qwen3.5-2b"


def ask_model_ready(models: Path) -> bool:
    return all((ask_folder(models) / f).exists() for f in FILES)


def ensure_ask_model(models: Path, progress: Progress | None = None) -> None:
    for name in FILES:
        path = ask_folder(models) / name
        if not path.exists():
            download(HUB + name, path, None, lambda _, f, big=name == WEIGHTS: progress and big and progress("photo questions", f))


def where(x1: float, x2: float) -> str:
    c = (x1 + x2) / 2
    return "on the left" if c < 0.36 else "on the right" if c > 0.64 else "in the middle"


class Asker:
    """One question at a time. `make_room` frees the graphics card first, and `done` tells others it is free again."""

    def __init__(self, models: Path, make_room: Callable[[], None], done: Callable[[], None] = lambda: None) -> None:
        self.models, self.make_room, self.done = models, make_room, done
        self._lock = threading.Lock()
        self._model: Any = None
        self._words: Any = None
        self._timer: threading.Timer | None = None
        self.rest_after = REST_AFTER

    @property
    def ready(self) -> bool:
        return ask_model_ready(self.models)

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        logging.getLogger("transformers").setLevel(logging.ERROR)
        self.make_room()
        folder = str(ask_folder(self.models))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._words = AutoProcessor.from_pretrained(folder, local_files_only=True)
        self._model = AutoModelForImageTextToText.from_pretrained(
            folder, local_files_only=True, dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map=device, attn_implementation="sdpa").eval()

    def rest(self) -> None:
        """Give the memory back, unless a question is being answered right now."""
        if self._lock.acquire(blocking=False):
            try:
                self._drop()
            finally:
                self._lock.release()

    def leave(self) -> None:
        """Give the memory back now, after the answer in progress."""
        if self._model is not None:
            with self._lock:
                self._drop()

    def rest_later(self) -> None:
        if self._timer:
            self._timer.cancel()
        self._timer = threading.Timer(self.rest_after, self.rest)
        self._timer.daemon = True
        self._timer.start()

    def _drop(self) -> None:

        if self._model is not None:
            self._model = self._words = None
            gc.collect()
            # Search may have loaded into gaps between this model's weights, which would keep the whole block taken.
            self.make_room()
        self.done()

    def answer(self, rgb: np.ndarray, question: str, people: Sequence[str] = (), faces: bool = True,
               most: int = 400) -> Iterator[str]:
        """The answer, a few letters at a time."""
        import torch
        from PIL import Image
        from transformers import StoppingCriteria, TextIteratorStreamer

        if not self._lock.acquire(timeout=120):
            raise ValueError("Another question is still being answered.")
        halt = threading.Event()
        worker: threading.Thread | None = None
        try:
            if self._timer:
                self._timer.cancel()
            self._load()
            known = NAMED.format("; ".join(people)) if people else UNNAMED if faces else ""
            chat = [{"role": "system", "content": [{"type": "text", "text": RULES}]},
                    {"role": "user", "content": [{"type": "image", "image": Image.fromarray(shrink(rgb, SIDE))},
                                                 {"type": "text", "text": question + known}]}]
            x = self._words.apply_chat_template(chat, add_generation_prompt=True, tokenize=True, return_dict=True,
                                                return_tensors="pt").to(self._model.device)
            stream = TextIteratorStreamer(self._words.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=120)
            failed: list[Exception] = []

            class Halt(StoppingCriteria):
                def __call__(self, ids: torch.Tensor, scores: torch.Tensor, **_: Any) -> torch.Tensor:
                    return torch.full((ids.shape[0],), halt.is_set(), device=ids.device)

            def work() -> None:
                try:
                    with torch.inference_mode():
                        self._model.generate(**x, max_new_tokens=most, do_sample=False, repetition_penalty=1.05,
                                             streamer=stream, stopping_criteria=[Halt()])
                except Exception as e:               # noqa: BLE001  raised again by whoever reads the answer
                    failed.append(e)
                    stream.end()
            worker = threading.Thread(target=work, name="answer", daemon=True)
            worker.start()
            yield from (part for part in stream if part)
            worker.join()
            if failed:
                raise failed[0]
        except torch.cuda.OutOfMemoryError as e:
            self._drop()
            raise ValueError("The graphics card is out of memory. Close other programs that use it, then ask again.") from e
        finally:
            halt.set()                               # the page was closed before the answer ended
            if worker:
                worker.join(timeout=30)
            self.rest_later()
            self._lock.release()
