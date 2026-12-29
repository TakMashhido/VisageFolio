"""The vault's part of the web interface. Everything here but the state of the lock needs the cookie that opening it gives,
and nothing it sends may be kept by the browser."""

import io
import re
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import cv2
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .download import Entry, Tickets, as_zip, attached
from .seal import Damaged, Sealed
from .vault import Locked, album_name
from .vision import _load, encode_jpeg, shrink

if TYPE_CHECKING:
    from .api import Service

COOKIE = "visagefolio_vault"
SHOWN = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp", ".avif": "image/avif"}
PLAYED = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/mp4", ".webm": "video/webm"}
Secret = Annotated[str, Field(min_length=1, max_length=1000)]
Items = Annotated[list[Annotated[str, Field(pattern="^[0-9a-f]{32}$")]], Field(min_length=1, max_length=20_000)]


class PasswordIn(BaseModel):
    password: Secret


class ChangeIn(PasswordIn):
    old: Secret


class RecoverIn(PasswordIn):
    code: Secret


class ItemsIn(BaseModel):
    ids: Items


class ToAlbumIn(ItemsIn):
    album: str = Field(min_length=1, max_length=200)


class RenameIn(BaseModel):
    old: str = Field(min_length=1, max_length=200)
    new: str = Field(min_length=1, max_length=200)


class LookIn(BaseModel):
    ids: list[int] = Field(min_length=1, max_length=200_000)          # one person or country can be most of a library


class CardIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class AddIn(BaseModel):
    ids: list[int] = Field(default_factory=list, max_length=200_000)
    person: int | None = None                                        # moves their card from People as well
    album: str = Field(min_length=1, max_length=200)
    copies: bool = True
    versions: bool = False


def send(sealed: Sealed, kind: str, request: Request) -> Response:
    """The decrypted file, or the part of it a video player asks for."""
    size, start, end, code = sealed.size, 0, sealed.size, 200
    headers = {"Accept-Ranges": "bytes"}
    if (asked := re.fullmatch(r"bytes=(\d*)-(\d*)", request.headers.get("range", ""))) and any(asked.groups()):
        a, b = asked.groups()
        start = int(a) if a else max(size - int(b), 0)
        end = min(int(b) + 1, size) if a and b else size
        if start >= end:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
        code, headers["Content-Range"] = 206, f"bytes {start}-{end - 1}/{size}"
    headers["Content-Length"] = str(end - start)
    return StreamingResponse(sealed.read(start, end), code, headers, kind)


def add_routes(app: FastAPI, svc: "Service") -> None:
    vault, tickets = svc.vault, Tickets()

    def inside(request: Request) -> bytes:
        return vault.key(request.cookies.get(COOKIE))

    Key = Annotated[bytes, Depends(inside)]

    @app.exception_handler(Locked)
    async def locked(_: Request, e: Locked):
        return JSONResponse({"detail": "The vault is locked."}, 423)

    @app.exception_handler(Damaged)
    async def damaged(_: Request, e: Damaged):
        return JSONResponse({"detail": str(e)}, 422)

    def let_in(token: str, **more) -> JSONResponse:
        r = JSONResponse({"ok": True, **more})
        r.set_cookie(COOKIE, token, httponly=True, samesite="strict", path="/api")
        return r

    @app.get("/api/vault")
    def state(request: Request) -> dict:
        """Asked every few seconds, so this does not count as using the vault."""
        is_open = vault.is_open(request.cookies.get(COOKIE))
        return {"exists": vault.exists, "open": is_open, **(vault.overview() if is_open else {})}

    @app.post("/api/vault/create")
    def create(body: PasswordIn):
        token, code = vault.create(body.password)
        return let_in(token, code=code)

    @app.post("/api/vault/open")
    def unlock(body: PasswordIn):
        return let_in(vault.open(body.password))

    @app.post("/api/vault/recover")
    def recover(body: RecoverIn):
        return let_in(vault.recover(body.code, body.password))

    @app.post("/api/vault/password")
    def password(body: ChangeIn, key: Key) -> dict:
        vault.change_password(body.old, body.password)
        return {"ok": True}

    @app.post("/api/vault/lock")
    def lock() -> Response:
        vault.lock()
        r = JSONResponse({"ok": True})
        r.delete_cookie(COOKIE, path="/api", httponly=True, samesite="strict")
        return r

    @app.post("/api/vault/touch")
    def touch(key: Key) -> dict:
        return {"ok": True}

    @app.post("/api/vault/swept")
    def swept(key: Key) -> Response:
        """Ask the browser to drop the previews it kept of photos that are in the vault now."""
        return JSONResponse({"ok": True}, headers={"Clear-Site-Data": '"cache"'})

    # in

    @app.post("/api/vault/cards", status_code=201)
    def new_card(body: CardIn, key: Key) -> dict:
        return {"name": vault.new_album(body.name, key)}

    @app.post("/api/vault/cards/delete")
    def delete_card(body: CardIn, key: Key) -> dict:
        vault.remove_album(body.name)
        return {"ok": True}

    @app.post("/api/vault/cards/restore")
    def restore_card(body: CardIn, key: Key) -> dict:
        """The whole card leaves the vault: every photo, and the person if it is one."""
        svc.cards.can_return(body.name, key)
        return svc.jobs.submit("unvault", "Taking photos out of the vault", lambda job: svc.leave_card(
            job, body.name, key), key=uuid.uuid4().hex, private=True).public()

    @app.get("/api/vault/cards/{card}/face")
    def card_face(card: str, key: Key) -> Response:
        data = vault.face(card, key)
        if data is None:
            raise HTTPException(404, "There is no picture.")
        return Response(data, media_type="image/jpeg")

    @app.post("/api/vault/around")
    def around(body: LookIn, key: Key) -> dict:
        return vault.around(body.ids)

    @app.post("/api/vault/add")
    def add(body: AddIn, key: Key) -> dict:
        album = album_name(body.album)
        if body.person is not None:
            svc.cards.check(body.person)
        ids = vault.mark([*body.ids, *(vault.versions(body.ids) if body.versions else [])])
        if not ids and body.person is None:
            raise ValueError("Those photos are not in the library any more.")
        name = uuid.uuid4().hex                              # the list itself can be far too long to send with every update
        vault.waiting[name] = ids

        def move(job):
            try:
                return svc.enter_vault(job, ids, album, body.copies, body.person, key)
            finally:
                vault.release(ids)                           # whatever went wrong, no photo stays off the page
                vault.waiting.pop(name, None)
        return svc.jobs.submit("vault", "Moving photos into the vault", move, key=name, private=True).public()

    # looking

    @app.get("/api/vault/items")
    def items(key: Key, album: str | None = None) -> list[dict]:
        return vault.items(album)

    @app.get("/api/vault/items/{item}/thumb")
    def thumb(item: str, key: Key) -> Response:
        data = vault.thumb(item, key)
        if data is None:
            raise HTTPException(404, "There is no preview.")
        return Response(data, media_type="image/jpeg")

    @app.get("/api/vault/items/{item}/view")
    def view(item: str, key: Key, request: Request) -> Response:
        """Something a browser can show. Nothing is written to disk on the way."""
        sealed, ext = vault.content(item, key), Path(vault.meta(item)["path"]).suffix.lower()
        if kind := SHOWN.get(ext) or PLAYED.get(ext):
            return send(sealed, kind, request)
        if vault.meta(item)["d"] is not None:
            raise HTTPException(415, "Your browser cannot play this format. Download the video to watch it.")
        data = b"".join(sealed.read())
        try:
            rgb = _load(io.BytesIO(data), 2560).rgb
        except (OSError, SyntaxError):
            bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise HTTPException(415, "This photo cannot be shown. You can still download it.") from None
            rgb = cv2.cvtColor(shrink(bgr, 2560), cv2.COLOR_BGR2RGB)
        return Response(encode_jpeg(rgb, 90), media_type="image/jpeg")

    # out

    def entry(item: str, key: bytes) -> Entry:
        """Holds all it needs, so a long download goes on after the vault has locked."""
        f, sealed = vault.meta(item)["files"][0], vault.content(item, key)
        return Entry(f["name"], f["size"], f["mtime"], sealed.read)

    @app.get("/api/vault/items/{item}/download")
    def download(item: str, key: Key) -> Response:
        e = entry(item, key)
        return StreamingResponse(e.read(), media_type="application/octet-stream",
                                 headers={**attached(e.name), "Content-Length": str(e.size)})

    @app.post("/api/vault/download")
    def prepare(body: ItemsIn, key: Key) -> dict:
        ids = [i for i in dict.fromkeys(body.ids) if vault.meta(i)]
        return {"ticket": tickets.give(ids), "count": len(ids), "missing": 0}

    @app.get("/api/vault/download/{ticket}")
    def fetch(ticket: str, key: Key) -> Response:
        ids = tickets.take(ticket)
        if ids is None:
            raise HTTPException(404, "This download has expired. Start it again.")
        return as_zip([entry(i, key) for i in ids])

    @app.post("/api/vault/restore")
    def restore(body: ItemsIn, key: Key) -> dict:
        return svc.jobs.submit("unvault", "Taking photos out of the vault", lambda job: svc.leave_vault(
            job, body.ids, key), key=str(sorted(body.ids)), private=True).public()

    @app.post("/api/vault/erase")
    def erase(body: ItemsIn, key: Key) -> dict:
        return svc.jobs.submit("vault-erase", "Deleting photos from the vault", lambda job: vault.erase(
            body.ids, key, job.report, job.stop.is_set), key=str(sorted(body.ids)), private=True).public()

    @app.post("/api/vault/album")
    def to_album(body: ToAlbumIn, key: Key) -> dict:
        return {"changed": vault.set_album(body.ids, body.album, key)}

    @app.post("/api/vault/rename")
    def rename(body: RenameIn, key: Key) -> dict:
        return {"changed": vault.rename_album(body.old, body.new, key)}
