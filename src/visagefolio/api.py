"""HTTP API and static UI. Binds to this computer only; nothing is ever uploaded anywhere."""

from __future__ import annotations

import gc
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import torch
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi import Path as PathParam
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import prefs, renew
from .ask import Asker, ask_folder, ensure_ask_model, where
from .cards import Cards
from .cohort import build_cohort, cohort_file
from .config import APP_NAME, IMAGE_EXTS, VERSION, Paths
from .dates import Dates
from .db import Database, unpack
from .download import Tickets, as_zip, from_disk
from .explore import Explorer
from .explore import Query as Wanted
from .jobs import Job, JobRunner
from .learning import Learner, clean_name
from .library import Library, is_video
from .places import Places, ensure_places
from .scenes import Scenes, ensure_scene_model
from .sorter import Sorter, reserve
from .trash import Trash
from .twins import Twins
from .vault import Vault
from .vault_routes import COOKIE, add_routes
from .video import Clip, frame_at
from .vision import VisionEngine, encode_jpeg, load_image, shrink
from .weights import ensure_models, models_ready
from .words import Words, ensure_text_model

log = logging.getLogger("visagefolio.api")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "testserver"}
BROWSER_SAFE = {".jpg", ".jpeg", ".png", ".webp", ".avif"}
PLAYABLE = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/mp4", ".webm": "video/webm"}
MAX_UPLOAD = 100 * 1024 * 1024
UI = Path(__file__).parent / "ui"
KEEP_ACTIVITY = 200                                  # finished jobs shown on the activity page


def weigh(p: Path) -> int:
    """Bytes in a file or a whole folder."""
    try:
        if not p.is_dir():
            return p.stat().st_size
        with os.scandir(p) as it:
            return sum(weigh(Path(e.path)) if e.is_dir(follow_symlinks=False) else e.stat().st_size for e in it)
    except OSError:
        return 0


class Service:
    """Everything the routes need, wired together once."""

    def __init__(self, paths: Paths | None = None) -> None:
        self.paths = (paths or Paths()).ensure()
        self.db = Database(self.paths.db)
        self.jobs = JobRunner()
        self._engine: VisionEngine | None = None
        self._engine_lock = threading.Lock()
        self.library = Library(self.db, self.paths, self.engine)
        self.learner = Learner(self.db, self.paths, self.library, self.engine)
        self.sorter = Sorter(self.db)
        self.scenes = Scenes(self.db, self.paths, self.library.thumb_path)
        self.trash = Trash(self.db, self.paths, self.sorter, self.library.thumb_path)
        self.words = Words(self.db, self.paths)
        self.explorer = Explorer(self.db, self.scenes, self.words)
        self.words.make_room = self.make_room
        self.asker = Asker(self.paths.models, self.make_room, self.words.wanted.clear)
        self.jobs.before = self.asker.leave
        self.jobs.after = self.remember
        self.asker.rest_after = prefs.load(self.db).ask_minutes * 60
        self.twins = Twins(self.db, self.paths, self.scenes, self.sorter, self.trash)
        self.dates = Dates(self.db, self.scenes.closest)
        self.places = Places(self.db, self.paths.models)
        self.explorer.places = self.places
        self.vault = Vault(self.db, self.paths, self.trash, self.sorter, self.library)
        self.cards = Cards(self.vault, self.learner, self.library)

    def engine(self) -> VisionEngine:
        with self._engine_lock:
            if self._engine is None:
                if not models_ready(self.paths.models):
                    raise ValueError("The AI models are not downloaded yet. Finish setup first.")
                self._engine = VisionEngine(self.paths.models)
            return self._engine

    def make_room(self) -> None:
        """Clear the graphics card for the model that answers questions. Everything else loads again when needed."""
        with self._engine_lock:
            self._engine = None
        self.scenes.rest()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def free_card(self) -> bool:
        """Whether a question may use the graphics card now. Reading text steps aside for it; other jobs do not."""
        end = time.monotonic() + 30
        while time.monotonic() < end:
            job = self.jobs.running()
            if job is None or (job.kind == "words" and self.words.away.is_set()):
                return True
            if job.kind != "words":
                break
            self.words.wanted.set()
            time.sleep(0.05)
        self.words.wanted.clear()
        return False

    @property
    def ready(self) -> bool:
        return models_ready(self.paths.models) and cohort_file(self.paths).exists()

    # jobs

    def remember(self, job: dict) -> None:
        """Keep a finished job for the activity page."""
        with self.db.tx() as c:
            c.execute("""INSERT INTO activity(kind, key, title, state, result, error, steps, started_at, finished_at)
                         VALUES (?,?,?,?,?,?,?,?,?)""",
                      (job["kind"], job["key"], job["title"], job["state"], json.dumps(job["result"], default=str), job["error"],
                       json.dumps(job["steps"]), job["started_at"], job["finished_at"]))
            c.execute("DELETE FROM activity WHERE id <= (SELECT MAX(id) FROM activity) - ?", (KEEP_ACTIVITY,))

    def start_setup(self) -> Job:
        def run(job: Job) -> None:
            ensure_models(self.paths.models, lambda n, f: job.report(f"Downloading {n}", f * 0.6))
            job.report("Loading the models", 0.6)
            engine = self.engine()
            build_cohort(engine, self.paths, lambda m, f: job.report(m, 0.6 + 0.4 * f))
            if renew.due(self.db):
                self.start_renewal()
        return self.jobs.submit("setup", "Setting up", run)

    def renew_faces(self, job: Job) -> dict | None:
        """Nothing may mix old and new descriptions, so whatever needs faces brings them up to date first."""
        done = renew.renew(self.db, self.engine, self.learner.train, job.report, job.stop.is_set)
        if done:
            job.report("Matching faces", 0.97)
            self.learner.match()
            self.library.cluster(job.report)
        return done

    def start_renewal(self) -> Job:
        return self.jobs.submit("renew", "Improving face recognition", self.renew_faces)

    def start_scan(self) -> Job:
        def run(job: Job) -> dict:
            self.renew_faces(job)
            job.report("Matching the photos already analysed", 0)
            self.learner.match()
            try:
                result = self.library.scan(job.report, job.stop.is_set)
            finally:                                 # a stopped scan still shows what it found
                job.report("Matching faces", 0.95)
                self.learner.match()
            result["groups"] = self.library.cluster(job.report)
            if self.scenes.ready:
                self.scenes.read(job.report, job.stop.is_set)
            self.when_and_where(job)
            if prefs.load(self.db).auto_text:
                self.resume_words()                  # a job of its own, because questions may interrupt it
            return result
        return self.jobs.submit("scan", "Scanning your photos", run)

    def start_reading(self) -> Job:
        """Get the search model if needed, then describe every photo that has no description yet."""
        def run(job: Job) -> dict:
            ensure_scene_model(self.paths.models, lambda n, f: job.report("Downloading the search model", f))
            return {"read": self.scenes.read(job.report, job.stop.is_set)}
        return self.jobs.submit("read", "Learning what your photos show", run)

    def resume_words(self) -> None:
        if self.words.ready and (p := self.words.progress())["done"] < p["total"]:
            self.start_words()

    def start_words(self) -> Job:
        """Get the text model if needed, then read every photo that has not been read yet."""
        def run(job: Job) -> dict:
            ensure_text_model(self.paths.models, lambda n, f: job.report("Downloading the text model", f))
            result = self.words.read(job.report, job.stop.is_set)
            self.dates.settle()                      # some phones print the date on the photo
            self.places.settle()
            return result
        return self.jobs.submit("words", "Reading text in photos", run, background=True)

    def start_dates(self) -> Job:
        """Work out when and where photos were taken, from what is inside them."""
        return self.jobs.submit("dates", "Finding out when and where photos were taken",
                                self.when_and_where)

    def when_and_where(self, job: Job) -> dict:
        dated = self.dates.refresh(job.report, job.stop.is_set)
        if not self.places.ready:
            try:
                ensure_places(self.paths.models, lambda n, f: job.report("Downloading the list of towns", 0.95 + 0.03 * f))
            except RuntimeError as e:                # positions are kept, and get their names another time
                log.warning("Places have no names yet: %s", e)
        job.report("Working out where photos were taken", 0.98)
        return {**dated, "places": self.places.settle()}

    def start_twins(self) -> Job:
        def run(job: Job) -> dict:
            if self.dates.waiting():
                self.when_and_where(job)
            found = self.twins.find(job.report, job.stop.is_set)
            self.dates.settle()                      # a copy without a date or place takes it from the original
            self.places.settle()
            return found
        return self.jobs.submit("twins", "Looking for duplicates", run)

    def empty_hands(self) -> Job:
        """Move the files of deleted photos into the trash folder."""
        return self.jobs.submit("trash", "Moving photos to the trash", lambda job: self.trash.collect(job.report, job.stop.is_set))

    def leave_vault(self, job: Job, ids: list[str], key: bytes) -> dict:
        """Put photos back in their folders and in the library, with their hearts, albums and places."""
        told, back = self.vault.restore(ids, key, job.report, job.stop.is_set)
        roots = [r["path"].rstrip("/") + "/" for r in self.db.all("SELECT path FROM folders")]
        ours = [Path(p) for p in back if any(p.startswith(r) for r in roots)]
        self.library.index([p for p in ours if not is_video(p)], "library", job.report)
        self.library.watch([p for p in ours if is_video(p)], job.report, lambda: False)
        spots: dict[int, list[int]] = {}
        for p in ours:
            photo, m = self.db.value("SELECT id FROM photos WHERE path=?", (str(p),)), back[str(p)]
            if photo is None:
                continue
            if m["fav"]:
                self.explorer.favourite([photo], True)
            for name in m["albums"]:
                self.explorer.fill(self.explorer.album(name), [photo])
            if m.get("place"):
                spots.setdefault(m["place"], []).append(photo)
        if ours:
            job.report("Matching faces", 0.9)
            self.learner.match()
            self.library.cluster(job.report)
            if self.scenes.ready:
                self.scenes.read(job.report, job.stop.is_set)
            self.when_and_where(job)
        for place, photos in spots.items():
            self.places.choose(photos, place)
        return {**told, "outside": len(back) - len(ours)}

    def enter_vault(self, job: Job, ids: list[int], album: str, copies: bool, person: int | None, key: bytes) -> dict:
        """Move photos into the vault, and then the person they show, if asked. The card stays while a photo of it had to."""
        notes, name = None, None
        if person is not None:
            self.cards.check(person)
            notes, name = self.cards.notes(person), self.db.value("SELECT name FROM people WHERE id=?", (person,))
        try:
            told = self.vault.put(ids, album, copies, key, job.report, job.stop.is_set)
            if person is None or told["failed"]:
                return {**told, "card": None if person is None else False}
            left = self.cards.hide(person, notes, key, job.report)
            self.jobs.forget(f"Learning {name}")
            return {**told, "card": True, "refs_left": left}
        finally:
            job.report("Clearing what is left in the database", 0.99)
            self.db.scrub()

    def leave_card(self, job: Job, album: str, key: bytes) -> dict:
        """Take a whole card out of the vault: its photos, and then the person, whose answers belong to those photos."""
        self.cards.can_return(album, key)
        told = self.leave_vault(job, self.vault.inside(album, key), key)
        if job.stop.is_set():
            return {**told, "card": False}
        back = self.cards.show(album, key, job.report)
        if self.vault.unlocked and not back and not told["kept"]:
            self.vault.remove_album(album)
        return {**told, "card": back}

    def start_asking(self) -> Job:
        return self.jobs.submit("asker", "Getting photo questions ready", lambda job: ensure_ask_model(
            self.paths.models, lambda n, f: job.report("Downloading the model", f)))

    def start_training(self, pid: int) -> Job:
        name = self.db.value("SELECT name FROM people WHERE id=?", (pid,))
        if name is None:
            raise HTTPException(404, "That person no longer exists.")

        def run(job: Job) -> dict:
            self.renew_faces(job)
            result = self.learner.train(pid, job.report, job.stop.is_set)
            self.library.cluster(job.report)
            return result
        return self.jobs.submit("train", f"Learning {name}", run, key=str(pid))

    def start_waiting(self, name: str | None = None) -> list[Job]:
        """Train everyone whose folder holds photos that have not been learned from yet."""
        self.learner.sync_folders()
        rows = self.db.all("SELECT id, name FROM people ORDER BY name COLLATE NOCASE")
        if name is not None:
            rows = [r for r in rows if r["name"].casefold() == name.strip().casefold()]
            if not rows:
                raise ValueError(f"There is no folder called “{name}” in {self.paths.people}.")
        return [self.start_training(r["id"]) for r in rows if self.learner.reference_counts(r["id"])[1]]


class TrainIn(BaseModel):
    name: str | None = Field(None, max_length=200)


class FolderIn(BaseModel):
    path: str = Field(min_length=1, max_length=4096)


class NameIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class PersonPatch(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=200)
    strictness: float | None = Field(None, ge=-3, le=5)
    pinned: bool | None = None


Ids = Annotated[list[int], Field(min_length=1, max_length=20_000)]


class IdsIn(BaseModel):
    ids: Ids


class TrashIn(BaseModel):
    """Chosen photos, or everything in the trash when `all` says so."""
    ids: Ids | None = None
    all: bool = False

    def chosen(self) -> list[int] | None:
        if not self.ids and not self.all:
            raise ValueError("Choose at least one photo.")
        return self.ids or None


class ClearIn(BaseModel):
    """Extra files to delete: all of one kind, or only those chosen."""
    kind: str = Field(pattern="^(copy|low|tiny)$")
    how: str = Field(pattern="^(app|trash|erase)$")
    ids: Ids | None = None


class SpareIn(BaseModel):
    id: int
    keep: bool


class PlaceIn(IdsIn):
    place: int | None = None                             # none: not known


class FavIn(IdsIn):
    on: bool = True


class FileIn(IdsIn):
    mode: str = Field("copy", pattern="^(move|copy)$")
    dest: str = Field(min_length=1, max_length=4096)


class PhotoLabelIn(IdsIn):
    person: int
    value: int = Field(ge=0, le=1)


class AlbumIn(BaseModel):
    """Photos to put in the album of this name, or a new album when `kind` says what it is for."""
    name: str = Field(min_length=1, max_length=200)
    ids: list[int] = Field(default_factory=list, max_length=20_000)
    kind: str | None = Field(None, pattern="^(all|photo|video)$")


class AlbumPatch(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=200)
    cover: int | None = None


class LabelIn(BaseModel):
    face_id: int
    value: int = Field(ge=-1, le=1)


class LabelsIn(BaseModel):
    labels: list[LabelIn] = Field(min_length=1, max_length=500)


class SortIn(BaseModel):
    people: list[int] = Field(min_length=1, max_length=500)
    mode: str = "move"
    dest: str = Field(min_length=1, max_length=4096)
    layout: str = "person"
    videos: bool = True


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def create_app(service: Service | None = None, autostart: bool = True) -> FastAPI:
    svc = service or Service()
    db = svc.db
    converting = threading.Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        svc.sorter.recover()
        svc.vault.release()                          # photos whose move was cut short
        if svc.vault.exists and db.setting("scrubbed") != "1":       # before 1.8, names could linger in the file
            db.set_setting("scrubbed", str(int(db.scrub())))
        svc.learner.sync_folders()
        if autostart:
            if svc.trash.waiting():
                svc.empty_hands()
            if svc.dates.waiting():
                svc.start_dates()
            saved = prefs.load(db)
            # A folder without a date was never scanned to the end, so carry on from there.
            due = "SELECT 1 FROM folders" + ("" if saved.scan_on_start else " WHERE scanned_at IS NULL")
            if svc.ready and renew.due(db):
                svc.start_renewal()
            if not svc.ready:
                svc.start_setup()                    # goes on to the renewal, if that is due
            elif db.one(due):
                svc.start_scan()                     # goes on to the other two by itself
            else:
                if svc.scenes.ready and (p := svc.scenes.progress())["done"] < p["total"]:
                    svc.start_reading()
                if saved.auto_text:
                    svc.resume_words()
        yield
        svc.vault.lock()
        svc.jobs.close()

    app = FastAPI(title=APP_NAME, version=VERSION, lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.service = svc

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        # The app can move files, so other websites must not be able to drive it through the user's browser:
        # an unexpected Host means DNS rebinding, and a custom header cannot be sent cross-site without CORS.
        host = request.headers.get("host", "")
        name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
        if name not in LOCAL_HOSTS:
            return JSONResponse({"detail": "VisageFolio only answers on this computer."}, 403)
        if request.method not in ("GET", "HEAD") and request.headers.get("x-visagefolio") != "1":
            return JSONResponse({"detail": "Request blocked."}, 403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["X-Frame-Options"] = "DENY"
        if request.url.path.startswith("/api/vault"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(ValueError)
    async def bad_value(_: Request, e: ValueError):
        return JSONResponse({"detail": str(e)}, 400)

    @app.exception_handler(KeyError)
    async def missing(_: Request, e: KeyError):
        return JSONResponse({"detail": "That item no longer exists."}, 404)

    # status and jobs

    @app.post("/api/quit")
    def quit_app() -> dict:
        now = svc.jobs.running()
        if now and not now.background:
            raise HTTPException(409, "VisageFolio is still working. Wait until it is done, or stop the task under Activity first.")
        threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGTERM)).start()      # after this answer has gone out
        return {"ok": True}

    @app.get("/api/status")
    def status() -> dict:
        gpu = None
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            gpu = {"name": torch.cuda.get_device_name(0), "used": total - free, "total": total}
        return {
            "version": VERSION, "ready": svc.ready, "gpu": gpu,
            "on_gpu": svc._engine.on_gpu if svc._engine else None,
            "photos": db.value("SELECT COUNT(*) FROM photos WHERE kind='library' AND status='ok'"),
            "faces": db.value("SELECT COUNT(*) FROM faces f JOIN photos p ON p.id=f.photo_id WHERE p.kind='library'"),
            "unreadable": db.value("SELECT COUNT(*) FROM photos WHERE kind='library' AND status='error'"),
            "people": db.value("SELECT COUNT(*) FROM people"),
            "people_dir": str(svc.paths.people), "dest": svc.sorter.default_dest(),
            "layout": db.setting("layout", "person"), "search": svc.scenes.progress(),
            "videos": db.value("SELECT COUNT(*) FROM photos WHERE kind='library' AND status='ok' AND duration IS NOT NULL"),
            "tiny": db.value("SELECT COUNT(*) FROM photos WHERE kind='library' AND status='tiny'"),
            "trash": db.value("SELECT COUNT(*) FROM photos WHERE kind='library' AND status='trash'"),
            "hidden": db.value("SELECT COUNT(*) FROM photos WHERE kind='library' AND status='hidden'"),
            "text": {**svc.words.progress(), "auto": prefs.load(db).auto_text}, "ask": svc.asker.ready,
        }

    @app.get("/api/jobs")
    def jobs(request: Request) -> list[dict]:
        return svc.jobs.snapshot(svc.vault.is_open(request.cookies.get(COOKIE)))

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: int) -> dict:
        job = next((j for j in svc.jobs.snapshot(private=True) if j["id"] == job_id), None)
        done = svc.jobs.cancel(job_id)
        if job and job["kind"] == "vault" and job["state"] == "queued":
            svc.vault.release(svc.vault.waiting.pop(job["key"], []))        # it never ran, so its photos come back at once
        if job and job["kind"] == "words" and done:
            prefs.save(db, {"auto_text": False})         # stopped by hand: it must not come back by itself
        return {"ok": done}

    @app.get("/api/activity")
    def activity(limit: int = Query(60, ge=1, le=KEEP_ACTIVITY)) -> list[dict]:
        return [{**dict(r), "result": json.loads(r["result"] or "null"), "steps": json.loads(r["steps"])}
                for r in db.all("SELECT * FROM activity ORDER BY id DESC LIMIT ?", (limit,))]

    @app.delete("/api/activity")
    def clear_activity() -> dict:
        db.run("DELETE FROM activity")
        return {"ok": True}

    # settings

    @app.get("/api/settings")
    def settings() -> dict:
        return {**prefs.load(db).model_dump(), "dest": svc.sorter.default_dest()}

    @app.patch("/api/settings")
    def change_settings(body: prefs.PrefsPatch) -> dict:
        changes = body.model_dump(exclude_none=True)
        if "dest" in changes:
            changes["dest"] = str(svc.sorter.check_dest(changes["dest"]))
        prefs.save(db, changes)
        if "ask_minutes" in changes:
            svc.asker.rest_after = changes["ask_minutes"] * 60
        if changes.get("auto_text") is True:
            svc.resume_words()
        elif changes.get("auto_text") is False:
            for j in svc.jobs.snapshot():
                if j["kind"] == "words" and j["state"] in ("queued", "running"):
                    svc.jobs.cancel(j["id"])
        return settings()

    @app.get("/api/storage")
    def storage() -> dict:
        """What the app keeps on disk. Slow to add up, so it is asked for on its own."""
        m = svc.paths.models
        search = list(m.glob("siglip2*"))
        faces = [p for p in m.iterdir() if p.is_file() and p not in search]
        return {
            "home": str(svc.paths.home), "database": sum(weigh(p) for p in svc.paths.home.glob(svc.paths.db.name + "*")),
            "previews": weigh(svc.paths.cache),
            "models": {"faces": sum(map(weigh, faces)), "search": sum(map(weigh, search)), "text": weigh(m / "text"),
                       "ask": weigh(ask_folder(m))},
        }

    @app.post("/api/setup")
    def setup() -> dict:
        return svc.start_setup().public()

    # folders

    @app.get("/api/folders")
    def folders() -> list[dict]:
        out = []
        for r in db.all("SELECT * FROM folders ORDER BY path"):
            prefix = r["path"].rstrip("/") + "/"
            n = db.value("SELECT COUNT(*) FROM photos WHERE kind='library' AND status='ok' AND substr(path,1,?)=?",
                         (len(prefix), prefix))
            out.append({**dict(r), "photos": n, "online": Path(r["path"]).is_dir()})
        return out

    @app.post("/api/folders", status_code=201)
    def add_folder(body: FolderIn) -> dict:
        fid = svc.library.add_folder(body.path)
        return {"id": fid, "job": svc.start_scan().public()}

    @app.delete("/api/folders/{folder_id}")
    def drop_folder(folder_id: int) -> dict:
        svc.library.remove_folder(folder_id)
        return {"ok": True}

    @app.post("/api/scan")
    def scan() -> dict:
        return svc.start_scan().public()

    @app.get("/api/browse")
    def browse(path: str = "") -> dict:
        """Folder picker. Lists folder names only."""
        here = Path(path).expanduser() if path else Path.home()
        if not here.is_absolute() or not here.is_dir():
            raise ValueError("That folder does not exist.")
        dirs, images = [], 0
        try:
            with os.scandir(here) as it:
                for e in it:
                    if e.name.startswith((".", "$")):
                        continue
                    try:
                        if e.is_dir():
                            dirs.append(e.name)
                        elif os.path.splitext(e.name)[1].lower() in IMAGE_EXTS:
                            images += 1
                    except OSError:
                        continue
        except PermissionError as e:
            raise ValueError("You do not have permission to open that folder.") from e
        places = [{"name": "Home", "path": str(Path.home())}]
        places += [{"name": n, "path": str(p)} for n in ("Pictures", "Downloads") if (p := Path.home() / n).is_dir()]
        for base in (Path("/mnt"), Path("/media") / os.environ.get("USER", ""), Path("/run/media") / os.environ.get("USER", "")):
            if base.is_dir() and base.name:
                places += [{"name": d.name, "path": str(d)} for d in sorted(base.iterdir()) if os.path.ismount(d)]
        return {"path": str(here), "parent": str(here.parent) if here != here.parent else None,
                "dirs": sorted(dirs, key=str.lower), "images": images, "places": places}

    # photos

    def wanted(q: Annotated[str, Query(max_length=300)] = "", person: Annotated[list[int] | None, Query()] = None,
               any_of: bool = False, company: Annotated[str | None, Query(pattern="^(alone|together)$")] = None,
               state: Annotated[str | None, Query(pattern="^(match|unsure|unnamed|error|trash|hidden)$")] = None,
               year: Annotated[int | None, Query(ge=1900, le=2200)] = None,
               month: Annotated[int | None, Query(ge=1, le=12)] = None, tag: str | None = None, album: int | None = None,
               media: Annotated[str | None, Query(pattern="^(photo|video)$")] = None,
               pile: Annotated[str | None, Query(pattern="^(blurry|large|tiny)$")] = None, inside: bool = False,
               fav: bool = False, place: Annotated[str | None, Query(pattern=r"^(\d{1,10}|[A-Z]{2}(\.\w{1,20})?)$")] = None,
               since: float | None = None, until: float | None = None, sort: Annotated[str, Query(pattern="^(|new|old|best|match|long)$")] = "") -> tuple[Wanted, dict | None]:
        want, said = svc.explorer.understand(q) if q.strip() else (Wanted(), None)
        want.people = list(dict.fromkeys([*want.people, *(person or [])]))
        want.any_of, want.company, want.state, want.tag, want.album, want.sort = any_of, company, state, tag, album, sort
        want.fav, want.media, want.pile, want.inside = want.fav or fav, media, pile, inside
        want.place = place or want.place
        if since is not None and until is not None:
            want.start, want.end = since, until
        if year or month:
            want.year, want.month = year, month
        return want, said

    @app.get("/api/photos")
    def photos(asked: tuple = Depends(wanted), offset: Annotated[int, Query(ge=0)] = 0,
               limit: Annotated[int, Query(ge=1, le=500)] = 120) -> dict:
        return {**svc.explorer.find(asked[0], offset, limit), "understood": asked[1]}

    @app.get("/api/photos/ids")
    def photo_ids(asked: tuple = Depends(wanted)) -> dict:
        return svc.explorer.every(asked[0])

    @app.get("/api/timeline")
    def timeline(asked: tuple = Depends(wanted)) -> dict:
        return {"days": svc.explorer.timeline(asked[0])}

    @app.get("/api/facets")
    def facets() -> dict:
        return {**svc.explorer.facets(), "albums": svc.explorer.albums()}

    @app.post("/api/dates/start")
    def start_dates() -> dict:
        return svc.start_dates().public()

    @app.get("/api/trips")
    def trips() -> list[dict]:
        return [{**t, "covers": svc.explorer._distinct(t["covers"], 4)} for t in svc.places.trips()]

    @app.get("/api/places/find")
    def find_place(q: Annotated[str, Query(min_length=1, max_length=80)]) -> list[dict]:
        """Towns whose name starts like this, for saying where a photo was taken."""
        if not svc.places.ready:
            raise HTTPException(409, "The list of towns is not here yet. Scan for new photos while you are online.")
        return [{"id": r[0], "name": r[1], "region": r[3], "country": r[5]} for r in svc.places.atlas().find(q)]

    @app.post("/api/photos/place")
    def set_place(body: PlaceIn) -> dict:
        return {"changed": svc.places.choose(body.ids, body.place)}

    @app.get("/api/home")
    def home() -> dict:
        svc.scenes.warm()
        return svc.explorer.home()

    @app.post("/api/search/start")
    def start_search() -> dict:
        return svc.start_reading().public()

    @app.post("/api/text/start")
    def start_text() -> dict:
        prefs.save(db, {"auto_text": True})
        return svc.start_words().public()

    @app.post("/api/ask/start")
    def start_ask() -> dict:
        return svc.start_asking().public()

    @app.get("/api/photos/{photo_id}/similar")
    def similar(photo_id: int, limit: Annotated[int, Query(ge=1, le=200)] = 40) -> list[dict]:
        return svc.explorer.items(svc.scenes.like(photo_id, limit))

    # many photos at once

    @app.post("/api/photos/favourite")
    def favourite(body: FavIn) -> dict:
        svc.explorer.favourite(body.ids, body.on)
        return {"ok": True}

    @app.post("/api/photos/file")
    def file_photos(body: FileIn) -> dict:
        svc.sorter.check_dest(body.dest)
        title = "Moving photos" if body.mode == "move" else "Copying photos"
        return svc.jobs.submit("sort", title, lambda job: svc.sorter.file(
            body.ids, body.mode, body.dest, job.report, job.stop.is_set),
            key=f"{body.mode} {body.dest} {sorted(body.ids)}").public()

    tickets = Tickets()

    @app.post("/api/photos/download")
    def prepare_download(body: IdsIn) -> dict:
        """Check what can be downloaded, then hand out a number to fetch it with."""
        rows = [db.value("SELECT path FROM photos WHERE id=?", (i,)) for i in dict.fromkeys(body.ids)]
        there = [p for p in rows if p and os.path.isfile(p)]
        if not there:
            raise ValueError("Those files were moved or deleted outside VisageFolio.")
        return {"ticket": tickets.give(there), "count": len(there), "missing": len(rows) - len(there)}

    @app.get("/api/download/{ticket}")
    def fetch_download(ticket: str):
        there = tickets.take(ticket)
        if there is None:
            raise HTTPException(404, "This download has expired. Start it again.")
        return as_zip(e for p in there if (e := from_disk(Path(p))))

    @app.post("/api/photos/aside")
    def aside(body: IdsIn) -> dict:
        return svc.jobs.submit("aside", "Setting photos aside", lambda job: svc.twins.set_aside(
            body.ids, "Selected photos", job.report, job.stop.is_set), key=str(sorted(body.ids))).public()

    @app.post("/api/photos/trash")
    def trash_photos(body: IdsIn) -> dict:
        n = svc.trash.mark(body.ids)
        if n:
            svc.empty_hands()
        return {"deleted": n}

    @app.post("/api/photos/hide")
    def hide_photos(body: IdsIn) -> dict:
        """Out of the app only. The files stay where they are."""
        return {"removed": svc.trash.hide(body.ids)}

    @app.post("/api/photos/unhide")
    def unhide_photos(body: TrashIn) -> dict:
        return {"returned": svc.trash.unhide(body.chosen())}

    @app.post("/api/photos/erase")
    def erase_photos(body: IdsIn) -> dict:
        return svc.jobs.submit("erase", "Deleting photos forever", lambda job: svc.trash.destroy(
            body.ids, job.report, job.stop.is_set), key=f"now {sorted(body.ids)}").public()

    @app.get("/api/trash")
    def trash() -> dict:
        return svc.trash.summary()

    @app.post("/api/trash/restore")
    def restore(body: TrashIn) -> dict:
        ids = body.chosen()
        return svc.jobs.submit("restore", "Restoring photos", lambda job: svc.trash.restore(ids, job.report),
                               key=str(sorted(ids or []))).public()

    @app.post("/api/trash/erase")
    def erase(body: TrashIn) -> dict:
        ids = body.chosen()
        if ids is None:                              # only what was there when asked, not what arrives while waiting
            ids = [r["id"] for r in db.all("SELECT id FROM photos WHERE kind='library' AND status='trash'")]
        return svc.jobs.submit("erase", "Deleting photos forever", lambda job: svc.trash.erase(
            ids, job.report, job.stop.is_set), key=str(sorted(ids))).public()

    @app.post("/api/photos/label")
    def label_photos(body: PhotoLabelIn) -> dict:
        """Confirm or reject one person's match on every chosen photo."""
        n = 0
        for i in body.ids:
            for r in db.all("""SELECT m.face_id FROM matches m JOIN faces f ON f.id=m.face_id
                               WHERE f.photo_id=? AND m.person_id=?""", (i, body.person)):
                svc.learner.label(body.person, r["face_id"], body.value)
                n += 1
        return {"changed": n}

    # albums

    @app.post("/api/albums", status_code=201)
    def add_album(body: AlbumIn) -> dict:
        album = svc.explorer.album(body.name, body.kind, new=body.kind is not None)
        return {"id": album, **svc.explorer.fill(album, body.ids)}

    @app.patch("/api/albums/{album}")
    def change_album(album: int, body: AlbumPatch) -> dict:
        if body.name is not None:
            name = clean_name(body.name)
            if db.one("SELECT 1 FROM albums WHERE name=? AND id<>?", (name, album)):
                raise ValueError(f"There is already an album called “{name}”.")
            db.run("UPDATE albums SET name=? WHERE id=?", (name, album))
        if body.cover is not None:
            if not db.one("SELECT 1 FROM album_photos WHERE album_id=? AND photo_id=?", (album, body.cover)):
                raise ValueError("That photo is not in this album.")
            db.run("UPDATE albums SET cover=? WHERE id=?", (body.cover, album))
        return {"ok": True}

    @app.post("/api/albums/{album}/add")
    def join_album(album: int, body: IdsIn) -> dict:
        return svc.explorer.fill(album, body.ids)

    @app.delete("/api/albums/{album}")
    def drop_album(album: int) -> dict:
        db.run("DELETE FROM albums WHERE id=?", (album,))
        return {"ok": True}

    @app.post("/api/albums/{album}/remove")
    def leave_album(album: int, body: IdsIn) -> dict:
        with db.tx() as c:
            c.executemany("DELETE FROM album_photos WHERE album_id=? AND photo_id=?", [(album, i) for i in body.ids])
        return {"ok": True}

    # duplicates

    @app.get("/api/twins")
    def twins() -> dict:
        return svc.twins.summary()

    @app.post("/api/twins/find")
    def find_twins() -> dict:
        return svc.start_twins().public()

    @app.get("/api/twins/{kind}")
    def twin_groups(kind: Annotated[str, PathParam(pattern="^(copy|low|alike)$")], offset: Annotated[int, Query(ge=0)] = 0,
                    limit: Annotated[int, Query(ge=1, le=100)] = 30) -> dict:
        return svc.twins.groups(kind, offset, limit)

    @app.post("/api/twins/clear")
    def clear_twins(body: ClearIn) -> dict:
        title = {"app": "Removing copies from the app", "trash": "Deleting copies", "erase": "Deleting copies forever"}[body.how]
        return svc.jobs.submit("clear", title, lambda job: svc.twins.clear(
            body.kind, body.how, body.ids, job.report, job.stop.is_set), key=f"{body.kind} {body.how} {sorted(body.ids or [])}").public()

    @app.post("/api/twins/spare")
    def spare_twin(body: SpareIn) -> dict:
        svc.twins.spare(body.id, body.keep)
        return {"ok": True}

    @app.post("/api/tiny/aside")
    def tiny_aside() -> dict:
        ids = [r[0] for r in db.all("SELECT id FROM photos WHERE kind='library' AND status='tiny'")]
        return svc.jobs.submit("aside", "Setting tiny images aside", lambda job: svc.twins.set_aside(
            ids, "Tiny images", job.report, job.stop.is_set)).public()

    @app.post("/api/twins/aside")
    def copies_aside() -> dict:
        return svc.jobs.submit("aside", "Setting copies aside",
                               lambda job: svc.twins.set_copies_aside(job.report, job.stop.is_set)).public()

    def photo_row(photo_id: int):
        r = db.one("SELECT * FROM photos WHERE id=?", (photo_id,))
        if not r:
            raise HTTPException(404, "That photo is no longer in the library.")
        return r

    @app.get("/api/photos/{photo_id}")
    def photo(photo_id: int) -> dict:
        r = photo_row(photo_id)
        faces = db.all(
            """SELECT f.id, f.x1, f.y1, f.x2, f.y2, f.quality, f.at, m.person_id, pe.name,
                      CASE m.state WHEN 'repeat' THEN 'unsure' ELSE m.state END state, m.conf,
                      EXISTS (SELECT 1 FROM labels l WHERE l.face_id=f.id AND l.value=1) confirmed
               FROM faces f LEFT JOIN matches m ON m.face_id=f.id LEFT JOIN people pe ON pe.id=m.person_id
               WHERE f.photo_id=? GROUP BY f.id ORDER BY f.at, f.x1""", (photo_id,))
        return {"id": r["id"], "path": r["path"], "name": Path(r["path"]).name, "w": r["width"], "h": r["height"],
                "t": r["taken_at"], "size": r["size"], "faces": [dict(f) for f in faces],
                "fav": bool(db.one("SELECT 1 FROM favourites WHERE photo_id=?", (photo_id,))),
                "tag": db.value("SELECT tag FROM scenes WHERE photo_id=?", (photo_id,)),
                "duration": r["duration"], "trash": r["status"] == "trash", "hidden": r["status"] == "hidden",
                "how": r["taken_how"], "saved": r["mtime"], "place": svc.places.of(photo_id), "text": db.value("SELECT text FROM words WHERE photo_id=?", (photo_id,)),
                "albums": [dict(a) for a in db.all("""SELECT a.id, a.name FROM albums a JOIN album_photos x ON x.album_id=a.id
                                                      WHERE x.photo_id=? ORDER BY a.name""", (photo_id,))]}

    cached = {"Cache-Control": "private, max-age=86400"}

    def picture(r, side: int, at: float | None = None):
        """The photo, or one frame of a video: the moment asked for, or its cover."""
        p = Path(r["path"])
        if not is_video(p):
            return load_image(p, side).rgb
        if at is None:
            at = db.value("SELECT at FROM faces WHERE photo_id=? ORDER BY quality DESC LIMIT 1", (r["id"],))
        return frame_at(p, at if at is not None else (r["duration"] or 0) / 3, side)

    @app.get("/api/photos/{photo_id}/download")
    def download_one(photo_id: int):
        p = Path(photo_row(photo_id)["path"])
        if not p.is_file():
            raise HTTPException(404, "This photo was moved or deleted outside VisageFolio.")
        return FileResponse(p, media_type="application/octet-stream", filename=p.name)

    @app.get("/api/photos/{photo_id}/thumb")
    def thumb(photo_id: int):
        t = svc.library.thumb_path(photo_id)
        if not t.exists():
            try:
                data = encode_jpeg(shrink(picture(photo_row(photo_id), 1024), 480), 84)
            except (OSError, ValueError) as e:
                raise HTTPException(404, "This photo cannot be read.") from e
            t.parent.mkdir(parents=True, exist_ok=True)
            t.write_bytes(data)
        return FileResponse(t, media_type="image/jpeg", headers=cached)

    @app.get("/api/photos/{photo_id}/full")
    def full(photo_id: int, face: int | None = None):
        r = photo_row(photo_id)
        p = Path(r["path"])
        if not p.exists():
            raise HTTPException(404, "This photo was moved or deleted outside VisageFolio.")
        if p.suffix.lower() in BROWSER_SAFE:
            return FileResponse(p, headers=cached)
        try:
            at = db.value("SELECT at FROM faces WHERE id=? AND photo_id=?", (face, photo_id)) if face else None
            return Response(encode_jpeg(picture(r, 2560, at), 90), media_type="image/jpeg", headers=cached)
        except (OSError, ValueError) as e:
            raise HTTPException(404, "This photo cannot be read.") from e

    @app.get("/api/photos/{photo_id}/video")
    def video(photo_id: int, convert: bool = False):
        """The clip itself, or a copy any browser can play for formats it cannot."""
        p = Path(photo_row(photo_id)["path"])
        if not p.exists() or not is_video(p):
            raise HTTPException(404, "This video was moved or deleted outside VisageFolio.")
        if not convert:
            return FileResponse(p, media_type=PLAYABLE.get(p.suffix.lower(), "application/octet-stream"))
        out = svc.paths.cache / "clips" / f"{photo_id}-{int(p.stat().st_mtime)}.mp4"
        with converting:
            if not out.exists():
                tool = shutil.which("ffmpeg")
                if not tool:
                    raise ValueError("Your browser cannot play this format. Install ffmpeg and VisageFolio will convert it.")
                with Clip(p) as clip:
                    if clip.duration > 900:
                        raise ValueError("Your browser cannot play this format, and the video is too long to convert here.")
                out.parent.mkdir(parents=True, exist_ok=True)
                old = sorted(out.parent.glob("*.mp4"), key=lambda f: f.stat().st_mtime)
                for f in old[:-30]:                  # converted copies only; originals are never touched
                    f.unlink(missing_ok=True)
                tmp = out.with_suffix(".part")
                done = subprocess.run([tool, "-v", "error", "-y", "-i", str(p), "-map", "0:v:0", "-map", "0:a:0?", "-vf",
                                       "scale='min(1280,iw)':-2", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                                       "-c:a", "aac", "-movflags", "+faststart", "-f", "mp4", str(tmp)], capture_output=True, check=False)
                if done.returncode:
                    tmp.unlink(missing_ok=True)
                    raise ValueError("This video could not be converted.")
                tmp.replace(out)
        return FileResponse(out, media_type="video/mp4")

    @app.post("/api/photos/{photo_id}/ask")
    def ask(photo_id: int, body: AskIn):
        r = photo_row(photo_id)
        if not svc.asker.ready:
            raise ValueError("Turn on photo questions first.")
        try:
            rgb = picture(r, 1600)
        except (OSError, ValueError) as e:
            raise HTTPException(404, "This photo cannot be read.") from e
        if not svc.free_card():
            raise ValueError("The graphics card is busy with another task. Ask again when it has finished.")
        svc.asker.rest_later()                       # even if the answer is never fetched
        people = [f"{f['name']} {where(f['x1'], f['x2'])}" for f in db.all(
            """SELECT pe.name, f.x1, f.x2 FROM faces f JOIN matches m ON m.face_id=f.id AND m.state='match'
               JOIN people pe ON pe.id=m.person_id WHERE f.photo_id=? AND f.at IS NULL ORDER BY f.x1""", (photo_id,))]

        faces = bool(db.one("SELECT 1 FROM faces WHERE photo_id=?", (photo_id,)))

        def speak():
            try:
                yield from svc.asker.answer(rgb, body.question.strip(), people, faces)
            except ValueError as e:
                yield f"\n{e}"
            except Exception:
                log.exception("Answering failed")
                yield "\nSomething went wrong while answering. The terminal has the details."
        return StreamingResponse(speak(), media_type="text/plain; charset=utf-8")

    @app.get("/api/faces/{face_id}/thumb")
    def face_thumb(face_id: int):
        out = svc.paths.cache / "faces" / f"{face_id % 256:02x}" / f"{face_id}.jpg"
        if not out.exists():
            r = db.one("""SELECT f.*, p.id pid, p.path, p.duration, c.jpg FROM faces f JOIN photos p ON p.id=f.photo_id
                          LEFT JOIN crops c ON c.face_id=f.id WHERE f.id=?""", (face_id,))
            if not r:
                raise HTTPException(404, "That face no longer exists.")
            try:
                rgb = picture({"id": r["pid"], "path": r["path"], "duration": r["duration"]}, 2048, r["at"])
                h, w = rgb.shape[:2]
                cx, cy = (r["x1"] + r["x2"]) / 2 * w, (r["y1"] + r["y2"]) / 2 * h
                half = max((r["x2"] - r["x1"]) * w, (r["y2"] - r["y1"]) * h) * 0.8
                half = max(min(half, cx, cy, w - cx, h - cy), half * 0.6)
                x, y = max(int(cx - half), 0), max(int(cy - half), 0)
                data = encode_jpeg(shrink(rgb[y:int(cy + half), x:int(cx + half)], 280), 88)
            except (OSError, ValueError):
                data = r["jpg"]
                if not data:
                    raise HTTPException(404, "This photo cannot be read.") from None
                return Response(data, media_type="image/jpeg")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
        return FileResponse(out, media_type="image/jpeg", headers=cached)

    # people

    def describe(pid: int) -> dict:
        p = db.one("SELECT * FROM people WHERE id=?", (pid,))
        if not p:
            raise HTTPException(404, "That person no longer exists.")
        head = svc.learner.latest_head(pid)
        count = db.value("""SELECT COUNT(DISTINCT f.photo_id) FROM matches m JOIN faces f ON f.id=m.face_id
                            JOIN photos p ON p.id=f.photo_id WHERE m.person_id=? AND m.state='match' AND p.status='ok'""", (pid,))
        cover = svc.learner.cover(pid)
        answers = db.value("SELECT COUNT(*) FROM labels WHERE person_id=? AND value>=0", (pid,))
        references, waiting = svc.learner.reference_counts(pid)
        return {
            "id": pid, "name": p["name"], "strictness": p["strictness"], "cover": cover,
            "matched": count, "unsure": svc.learner.questions(pid), "references": references,
            "pinned": p["pinned_at"] is not None,
            "waiting": waiting,
            "folder": str(svc.learner.person_dir(pid)),
            "model": {"version": head["version"], "at": head["created_at"], **json.loads(head["metrics"])} if head else None,
            "new_answers": answers - head["labels_used"] if head else answers,
        }

    @app.get("/api/people")
    def people() -> list[dict]:
        svc.learner.sync_folders()
        return [describe(r["id"]) for r in db.all(
            "SELECT id FROM people ORDER BY pinned_at IS NULL, pinned_at, name COLLATE NOCASE")]

    @app.post("/api/people", status_code=201)
    def add_person(body: NameIn) -> dict:
        return describe(svc.learner.add_person(body.name))

    @app.get("/api/people/{pid}")
    def person(pid: int) -> dict:
        d = describe(pid)
        d["coverage"] = svc.learner.coverage(pid)
        d["history"] = [{"version": r["version"], "at": r["created_at"], **json.loads(r["metrics"])} for r in db.all(
            "SELECT * FROM heads WHERE person_id=? ORDER BY version", (pid,))]
        d["training"] = [dict(r) for r in db.all(
            """SELECT f.id face_id, f.photo_id, l.value, l.source, p.kind FROM labels l JOIN faces f ON f.id=l.face_id
               JOIN photos p ON p.id=f.photo_id WHERE l.person_id=? ORDER BY l.value DESC, l.created_at DESC LIMIT 400""",
            (pid,))]
        return d

    @app.get("/api/people/{pid}/story")
    def story(pid: int) -> dict:
        return svc.explorer.story(pid)

    @app.patch("/api/people/{pid}")
    def patch_person(pid: int, body: PersonPatch) -> dict:
        if body.name is not None:
            svc.learner.rename_person(pid, body.name)
        if body.strictness is not None:
            db.run("UPDATE people SET strictness=? WHERE id=?", (body.strictness, pid))
            svc.learner.match()
        if body.pinned is not None:                      # pinning twice keeps the first place in the row
            db.run("UPDATE people SET pinned_at=CASE WHEN ? THEN COALESCE(pinned_at, ?) END WHERE id=?", (body.pinned, time.time(), pid))
        return describe(pid)

    @app.delete("/api/people/{pid}")
    def drop_person(pid: int) -> dict:
        svc.learner.remove_person(pid)
        return {"ok": True}

    @app.post("/api/people/{pid}/photos")
    def upload(pid: int, files: Annotated[list[UploadFile], File()]) -> dict:
        """Only stores the photos. Training starts when the user asks for it."""
        folder = svc.learner.person_dir(pid)
        folder.mkdir(parents=True, exist_ok=True)
        saved, refused = 0, []
        for f in files:
            name = Path((f.filename or "photo.jpg").replace("\\", "/")).name.lstrip(".") or "photo.jpg"
            if Path(name).suffix.lower() not in IMAGE_EXTS:
                refused.append(name)
                continue
            data = f.file.read(MAX_UPLOAD + 1)
            if not data or len(data) > MAX_UPLOAD:
                refused.append(name)
                continue
            reserve(folder, name).write_bytes(data)
            saved += 1
        return {"saved": saved, "refused": refused}

    @app.post("/api/people/{pid}/train")
    def train(pid: int) -> dict:
        return svc.start_training(pid).public()

    @app.post("/api/train")
    def train_waiting(body: TrainIn) -> list[dict]:
        return [j.public() for j in svc.start_waiting(body.name)]

    @app.get("/api/people/{pid}/review")
    def review(pid: int, limit: Annotated[int, Query(ge=1, le=100)] = 24, doubts: bool = False) -> dict:
        return svc.learner.review(pid, limit, doubts)

    @app.post("/api/people/{pid}/labels")
    def label(pid: int, body: LabelsIn) -> dict:
        for x in body.labels:
            svc.learner.label(pid, x.face_id, x.value)
        return describe(pid)

    @app.delete("/api/people/{pid}/labels/{face_id}")
    def unlabel(pid: int, face_id: int) -> dict:
        svc.learner.unlabel(pid, face_id)
        return describe(pid)

    # unnamed groups

    @app.get("/api/groups")
    def groups(limit: Annotated[int, Query(ge=1, le=200)] = 60) -> list[dict]:
        rows = db.all(
            """SELECT f.cluster, COUNT(DISTINCT f.photo_id) photos FROM faces f JOIN photos p ON p.id=f.photo_id
               WHERE f.cluster IS NOT NULL AND p.status='ok'
                 AND NOT EXISTS (SELECT 1 FROM matches m WHERE m.face_id=f.id AND m.state='match')
               GROUP BY f.cluster HAVING photos >= 3 ORDER BY photos DESC LIMIT ?""", (limit,))
        return [{"id": r["cluster"], "photos": r["photos"], "faces": [f["id"] for f in db.all(
            "SELECT id FROM faces WHERE cluster=? ORDER BY quality DESC LIMIT 5", (r["cluster"],))]} for r in rows]

    @app.post("/api/groups/{group}/name")
    def name_group(group: int, body: NameIn) -> dict:
        rows = db.all("SELECT id, emb, quality FROM faces WHERE cluster=?", (group,))
        if not rows:
            raise HTTPException(404, "That group no longer exists.")
        x = unpack([r["emb"] for r in rows])
        centre = x.mean(0)
        fit = x @ (centre / max(float((centre**2).sum()) ** 0.5, 1e-9))
        pid = svc.learner.add_person(body.name)
        # Teach from the core of the group; its edges come back as questions rather than as truths.
        order = sorted(range(len(rows)), key=lambda i: -fit[i])[:40]
        for i in order:
            if fit[i] >= 0.45:
                svc.learner.label(pid, rows[i]["id"], 1, "group")
        return {"person": describe(pid), "job": svc.start_training(pid).public()}

    # sorting

    @app.post("/api/sort/preview")
    def preview(body: SortIn) -> dict:
        plan = svc.sorter.plan(body.people, body.mode, body.dest, body.layout, body.videos)
        steps = plan.pop("steps")
        return {**plan, "total": len(steps), "sample": steps[:12]}

    @app.post("/api/sort")
    def sort(body: SortIn) -> dict:
        svc.sorter.plan(body.people, body.mode, body.dest, body.layout, body.videos)          # surface mistakes before queueing
        prefs.save(db, {"mode": body.mode, "sort_videos": body.videos})
        title = "Moving photos" if body.mode == "move" else "Copying photos"
        return svc.jobs.submit("sort", title, lambda job: svc.sorter.run(
            body.people, body.mode, body.dest, job.report, job.stop.is_set, body.layout, body.videos)).public()

    @app.get("/api/batches")
    def batches() -> list[dict]:
        return svc.sorter.history()

    @app.post("/api/batches/{batch}/undo")
    def undo(batch: int) -> dict:
        return svc.jobs.submit("undo", "Undoing a sort", lambda job: svc.sorter.undo(batch, job.report),
                               key=str(batch)).public()

    @app.post("/api/open")
    def open_folder(body: FolderIn) -> dict:
        """Show a folder in the system file manager. Limited to folders the app itself manages."""
        p = Path(body.path).resolve()
        allowed = [svc.paths.home.resolve(), svc.twins.aside.resolve(),
                   *(Path(r["dest"]).resolve() for r in db.all("SELECT dest FROM batches"))]
        if not p.is_dir() or not any(p == a or a in p.parents for a in allowed):
            raise ValueError("That folder cannot be opened from here.")
        tool = {"darwin": "open", "win32": "explorer"}.get(sys.platform, "xdg-open")
        try:
            subprocess.Popen([tool, str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError as e:
            raise ValueError(f"No file manager was found. The folder is {p}") from e
        return {"ok": True}

    add_routes(app, svc)
    if UI.is_dir():
        app.mount("/", StaticFiles(directory=UI, html=True), name="ui")
    return app
