"""What the settings page can change. Saved in the database, so every browser and every start sees the same choices."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .db import Database


class Prefs(BaseModel):
    scan_on_start: bool = False                      # look for new photos whenever the app starts
    videos: bool = True                              # look for people in videos while scanning
    auto_text: bool = True                           # carry on reading text in photos without being asked
    ask_minutes: int = Field(2, ge=1, le=60)         # how long the question model stays loaded after an answer
    mode: Literal["move", "copy"] = "move"           # where sorting starts; it also remembers the last choice
    layout: Literal["person", "year", "month"] = "person"
    sort_videos: bool = True


class PrefsPatch(BaseModel):
    scan_on_start: bool | None = None
    videos: bool | None = None
    auto_text: bool | None = None
    ask_minutes: int | None = Field(None, ge=1, le=60)
    mode: Literal["move", "copy"] | None = None
    layout: Literal["person", "year", "month"] | None = None
    sort_videos: bool | None = None
    dest: str | None = Field(None, min_length=1, max_length=4096)


def load(db: Database) -> Prefs:
    """Saved choices over the defaults. A value that no longer makes sense falls back to its default."""
    saved = {r["key"]: r["value"] for r in db.all("SELECT key, value FROM settings") if r["key"] in Prefs.model_fields}
    try:
        return Prefs(**saved)
    except ValueError:
        good = {}
        for k, v in saved.items():
            try:
                Prefs(**{k: v})
            except ValueError:
                continue
            good[k] = v
        return Prefs(**good)


def save(db: Database, changes: dict) -> None:
    with db.tx():
        for k, v in changes.items():
            db.set_setting(k, str(int(v)) if isinstance(v, bool) else str(v))
