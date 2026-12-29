"""Downloads: one photo as it is, or many in a ZIP that is made while it is being sent, so it needs no disk space."""

from __future__ import annotations

import os
import secrets
import threading
import time
import zipfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from fastapi.responses import StreamingResponse

PIECE = 1 << 20
KEEP = 600                                           # seconds a prepared download stays valid


@dataclass
class Entry:
    name: str
    size: int
    mtime: float
    read: Callable[[], Iterator[bytes]]


def from_disk(path: Path) -> Entry | None:
    try:
        st = path.stat()
    except OSError:
        return None

    def read() -> Iterator[bytes]:
        with path.open("rb") as f:
            while piece := f.read(PIECE):
                yield piece
    return Entry(path.name, st.st_size, st.st_mtime, read)


class _Pipe:
    """What zipfile writes to. It cannot seek, so sizes follow each file, as the format allows."""

    def __init__(self) -> None:
        self._held: list[bytes] = []

    def write(self, data: bytes) -> int:
        self._held.append(bytes(data))
        return len(data)

    def flush(self) -> None: ...

    def take(self) -> bytes:
        out, self._held = b"".join(self._held), []
        return out


def zipped(entries: Iterable[Entry]) -> Iterator[bytes]:
    """Stored, not squeezed: photos and videos are compressed already."""
    pipe, used = _Pipe(), set()
    with zipfile.ZipFile(pipe, "w", zipfile.ZIP_STORED) as z:
        for e in entries:
            stem, ext = os.path.splitext(e.name)
            name, n = e.name, 1
            while name.casefold() in used:
                n += 1
                name = f"{stem} ({n}){ext}"
            used.add(name.casefold())
            pieces = e.read()
            try:
                first = next(pieces, b"")
            except OSError:
                continue                             # it went away after the download was prepared
            when = time.localtime(e.mtime)[:6]
            info = zipfile.ZipInfo(name, when if 1980 <= when[0] <= 2107 else (1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            with z.open(info, "w", force_zip64=e.size >= 1 << 31) as f:
                f.write(first)
                yield pipe.take()
                for piece in pieces:
                    f.write(piece)
                    yield pipe.take()
            yield pipe.take()
    yield pipe.take()


def attached(name: str) -> dict[str, str]:
    return {"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name, safe='')}"}


def as_zip(entries: Iterable[Entry]) -> StreamingResponse:
    return StreamingResponse(zipped(entries), media_type="application/zip",
                             headers=attached(f"Photos {time.strftime('%Y-%m-%d %H.%M')}.zip"))


class Tickets:
    """A long list of photos does not fit in an address, so it is handed in first and fetched by a one-off number."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held: dict[str, tuple[float, list]] = {}

    def give(self, things: list) -> str:
        with self._lock:
            now = time.monotonic()
            self._held = {k: v for k, v in self._held.items() if now - v[0] < KEEP}
            ticket = secrets.token_urlsafe(16)
            self._held[ticket] = (now, things)
            return ticket

    def take(self, ticket: str) -> list | None:
        with self._lock:
            held = self._held.pop(ticket, None)
        return held[1] if held and time.monotonic() - held[0] < KEEP else None
