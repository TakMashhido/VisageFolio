"""Reading a date out of a photo file, the file next to it, its name, or the words printed on it."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

FLAT = ("Screenshots", "Documents", "Memes and posters")      # these look alike whenever they were made
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
XMP = [re.compile(rb"(?:%s)(?:=[\"']|>)\s*(\d{4}-\d\d-\d\dT\d\d:\d\d(?::\d\d)?)" % tag) for tag in
       (rb"exif:DateTimeOriginal", rb"photoshop:DateCreated", rb"xmp:CreateDate")]
NAME = re.compile(r"(?<!\d)((?:19|20)\d\d)([-_.]?)(0[1-9]|1[0-2])\2(0[1-9]|[12]\d|3[01])"
                  r"(?:(?:[-_ .T]|\sat\s){1,3}([01]\d|2[0-3])[-_.:]?([0-5]\d)[-_.:]?([0-5]\d))?(?!\d)")
EPOCH = re.compile(r"(?<!\d)(1[0-9]{12}|1[0-9]{9})(?!\d)")
WORDS = re.compile(rf"(ph\W?\w?ne\W+)?\b({'|'.join(MONTHS)})[a-z]*\.?\s*(\d{{1,2}}),?\s*(20\d\d)[,.\s]*(\d{{1,2}})[:.](\d\d)"
                   r"(?!\d|\s*[ap]\.?m)", re.IGNORECASE)
DIGITS = re.compile(r"\b(20\d\d)[-/.](\d\d)[-/.](\d\d)\s+(\d\d)[:.](\d\d)")


def sound(t: float | None) -> float | None:
    """A believable moment: not in the future, and not what a camera with no clock writes."""
    if t is None or not 0 < t < time.time() + 2 * 86400:
        return None
    d = datetime.fromtimestamp(t)
    if d.year < 1990 or (d.month, d.day, d.hour, d.minute) == (1, 1, 0, 0):
        return None
    return t


def _parse(raw: object, form: str) -> float | None:
    try:
        return sound(datetime.strptime(str(raw).strip("\x00 ")[:19], form).timestamp())
    except (ValueError, OSError, OverflowError):
        return None


def in_file(img: Image.Image) -> float | None:
    """The moment the camera recorded, or failing that the moment the picture was made."""
    try:
        exif = img.getexif()
        inner = exif.get_ifd(0x8769)
        for raw in (inner.get(0x9003), inner.get(0x9004)):
            if t := raw and _parse(raw, "%Y:%m:%d %H:%M:%S"):
                return t
        changed = exif.get(0x0132)
    except (ValueError, OSError, OverflowError, KeyError, SyntaxError, TypeError):
        changed = None
    xmp = img.info.get("xmp") or img.info.get("XML:com.adobe.xmp") or b""
    xmp = xmp.encode() if isinstance(xmp, str) else bytes(xmp)
    for rx in XMP:
        if (m := rx.search(xmp)) and (t := _parse(m[1].decode() + (":00" if len(m[1]) == 16 else ""), "%Y-%m-%dT%H:%M:%S")):
            return t
    return (changed and _parse(changed, "%Y:%m:%d %H:%M:%S")) or None


def spot(lat: object, lon: object) -> tuple[float, float] | None:
    """A believable position. Phones write 0, 0 when they do not know."""
    try:
        a, b = float(lat), float(lon)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return (a, b) if abs(a) <= 90 and abs(b) <= 180 and (abs(a) > 0.01 or abs(b) > 0.01) else None


def position(img: Image.Image) -> tuple[float, float] | None:
    """The position the camera recorded."""
    try:
        g = img.getexif().get_ifd(0x8825)
        a, b = (sum(float(x) / 60 ** n for n, x in enumerate(g[k])) for k in (2, 4))
        return spot(-a if str(g.get(1, "N")).strip("\x00 ").upper() == "S" else a, -b if str(g.get(3, "E")).strip("\x00 ").upper() == "W" else b)
    except (ValueError, OSError, KeyError, SyntaxError, TypeError, ZeroDivisionError, OverflowError):
        return None


def beside(path: Path, names: set[str] | None = None) -> tuple[float | None, tuple[float, float] | None]:
    """The date and position in the .json file Google Takeout puts next to a photo."""
    for name in (f"{path.name}.json", f"{path.name}.supplemental-metadata.json"):
        if names is not None and name not in names:
            continue
        try:
            said = json.loads(path.with_name(name).read_text("utf-8"))
            geo = said.get("geoData") or {}
            return sound(float(said["photoTakenTime"]["timestamp"])), spot(geo.get("latitude"), geo.get("longitude"))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return None, None


def in_name(name: str) -> float | None:
    """A date in a file name, such as IMG_20240612_190712, WhatsApp Image 2024-06-12 at 19.07.12 or 1718199432000."""
    if m := NAME.search(name):
        y, mo, d, h, mi, s = (int(m[k] or 0) for k in (1, 3, 4, 5, 6, 7))
        try:
            return sound(datetime(y, mo, d, h if m[5] else 12, mi, s).timestamp())
        except ValueError:
            return None
    if m := EPOCH.search(name):
        return sound(int(m[1]) / (1000 if len(m[1]) == 13 else 1))
    return None


def printed(text: str, tag: str | None) -> float | None:
    """The date some phones print in the corner. A date in a screenshot or letter says nothing about the photo,
    so there it counts only next to the phone's name."""
    flat = tag in FLAT
    try:
        for m in WORDS.finditer(text):
            if m[1] or (not flat and m.end() >= len(text) - 3):
                return sound(datetime(int(m[4]), MONTHS.index(m[2].lower()) + 1, int(m[3]), int(m[5]), int(m[6])).timestamp())
        if not flat and (m := DIGITS.search(text)):
            return sound(datetime(*map(int, m.groups())).timestamp())
    except ValueError:
        pass
    return None
