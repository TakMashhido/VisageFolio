"""Encryption for the vault: keys from a password, and files sealed in pieces so a video can be played from any point.

A random main key does all the work. It is stored only in wrapped form, once under the password and once under the
recovery code, each stretched with Argon2id. Every file gets its own key, derived from the main key and a random salt.
Pieces are AES-256-GCM with their position and an end mark in the nonce, so swapping, cutting or changing any part of a
file is noticed when it is read."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.argon2 import Argon2id
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

MAGIC = b"VFV1"
SALT = 32
HEAD = len(MAGIC) + SALT
PIECE = 1 << 20
TAG = 16
COST = {"iterations": 3, "lanes": 4, "memory_cost": 256 * 1024}         # about a third of a second and 256 MB a guess


class Damaged(OSError):
    """Something stored in the vault is not what was put there."""


def derive(key: bytes, salt: bytes, use: str) -> bytes:
    return HKDF(algorithm=SHA256(), length=32, salt=salt, info=use.encode()).derive(key)


# the main key, wrapped

def wrap(main: bytes, secret: str, slot: str) -> str:
    salt, nonce = os.urandom(16), os.urandom(12)
    kek = Argon2id(salt=salt, length=32, **COST).derive(secret.encode())
    return json.dumps({"salt": salt.hex(), "nonce": nonce.hex(), **COST,
                       "key": AESGCM(kek).encrypt(nonce, main, slot.encode()).hex()})


def unwrap(stored: str, secret: str, slot: str) -> bytes | None:
    """The main key, or None when the password or code is wrong."""
    s = json.loads(stored)
    kek = Argon2id(salt=bytes.fromhex(s["salt"]), length=32, **{k: s[k] for k in COST}).derive(secret.encode())
    try:
        return AESGCM(kek).decrypt(bytes.fromhex(s["nonce"]), bytes.fromhex(s["key"]), slot.encode())
    except InvalidTag:
        return None


def new_code() -> str:
    """A recovery code with 120 random bits, in groups that are easy to write down."""
    raw = base64.b32encode(os.urandom(15)).decode()
    return "-".join(raw[i:i + 4] for i in range(0, 24, 4))


def plain_code(typed: str) -> str:
    """The code as it was made, however it was typed. 0, 1 and 8 are never in one, so they can only be slips."""
    letters = "".join(c for c in typed.upper() if c.isalnum()).translate(str.maketrans("018", "OIB"))
    return "-".join(letters[i:i + 4] for i in range(0, len(letters), 4))


# small things: names, dates, previews

def shut(main: bytes, data: bytes, use: str) -> bytes:
    nonce = os.urandom(12)
    return nonce + AESGCM(derive(main, b"", "small")).encrypt(nonce, data, use.encode())


def opened(main: bytes, data: bytes, use: str) -> bytes:
    try:
        return AESGCM(derive(main, b"", "small")).decrypt(data[:12], data[12:], use.encode())
    except InvalidTag as e:
        raise Damaged("Part of the vault is damaged.") from e


# files

def _nonce(n: int, last: bool) -> bytes:
    return n.to_bytes(11, "big") + bytes([last])


def seal(src: BinaryIO, dst: Path, main: bytes, name: str) -> tuple[str, int]:
    """Encrypt everything in `src` into a new file. Returns the content's SHA-256 and size."""
    salt, h, size = os.urandom(SALT), hashlib.sha256(), 0
    box = AESGCM(derive(main, salt, f"file {name}"))
    with dst.open("xb") as out:
        out.write(MAGIC + salt)
        n, piece = 0, src.read(PIECE)
        while True:
            after = src.read(PIECE) if len(piece) == PIECE else b""
            h.update(piece)
            size += len(piece)
            out.write(box.encrypt(_nonce(n, not after), piece, None))
            if not after:
                break
            n, piece = n + 1, after
        out.flush()
        os.fsync(out.fileno())
    return h.hexdigest(), size


class Sealed:
    """An encrypted file, readable from any position."""

    def __init__(self, path: Path, main: bytes, name: str, size: int) -> None:
        self.path, self.size = path, size
        self._last = max((size + PIECE - 1) // PIECE, 1) - 1
        with path.open("rb") as f:
            head = f.read(HEAD)
        if head[:len(MAGIC)] != MAGIC or path.stat().st_size != HEAD + size + (self._last + 1) * TAG:
            raise Damaged("A file in the vault is damaged.")
        self._box = AESGCM(derive(main, head[len(MAGIC):], f"file {name}"))

    def read(self, start: int = 0, end: int | None = None) -> Iterator[bytes]:
        """The bytes from `start` up to, but not including, `end`."""
        end = self.size if end is None else min(end, self.size)
        with self.path.open("rb") as f:
            for n in range(start // PIECE, max(end - 1, 0) // PIECE + 1):
                f.seek(HEAD + n * (PIECE + TAG))
                try:
                    piece = self._box.decrypt(_nonce(n, n == self._last), f.read(PIECE + TAG), None)
                except InvalidTag as e:
                    raise Damaged("A file in the vault is damaged.") from e
                yield piece[max(start - n * PIECE, 0):end - n * PIECE]

    def digest(self) -> str:
        h = hashlib.sha256()
        for piece in self.read():
            h.update(piece)
        return h.hexdigest()


def wipe(path: Path) -> None:
    """Delete a file and write over what it held, so that undelete tools find nothing. It is unlinked first: if that is
    not allowed, nothing has been harmed. A file with another name elsewhere is only unlinked, because writing over it
    would destroy the other one too. Solid-state drives may keep old cells for a while whatever a program does."""
    try:
        fd = os.open(path, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    except PermissionError:
        path.unlink()
        return
    with os.fdopen(fd, "r+b") as f:
        st = os.fstat(f.fileno())
        path.unlink()
        if st.st_nlink > 1:
            return
        blank = bytes(PIECE)
        for at in range(0, st.st_size, PIECE):
            f.write(blank[:min(PIECE, st.st_size - at)])
        f.flush()
        os.fsync(f.fileno())
