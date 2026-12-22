"""When photos were taken, and the timeline built from it."""

import json
import os
from datetime import datetime

import pytest
from conftest import make_photo
from PIL import Image
from test_app import ok, settle
from test_explore import find

from visagefolio import dates
from visagefolio.stamps import beside, in_file, in_name, printed, sound


def at(*a):
    return datetime(*a).timestamp()


@pytest.mark.parametrize("name, when", [
    ("IMG_20240612_190712.jpg", (2024, 6, 12, 19, 7, 12)), ("PXL_20240612_190712345.jpg", (2024, 6, 12, 12)),
    ("WhatsApp Image 2024-06-12 at 19.07.12.jpeg", (2024, 6, 12, 19, 7, 12)), ("IMG-20240612-WA0003.jpg", (2024, 6, 12, 12)),
    ("20240231_101010.jpg", None), ("DSC_0042.jpg", None), ("99999999999999999999.jpg", None)])
def test_dates_in_names(name, when):
    got = in_name(name)
    assert got == (at(*when) if when else None) or (when and datetime.fromtimestamp(got).date() == datetime(*when).date())


def test_dates_printed_on_photos():
    assert printed("someone's Phone Jun 27, 2024, 21:54", "Portraits") == at(2024, 6, 27, 21, 54)
    assert printed("Meeting on Jun 27, 2024, 21:54", "Documents") is None          # a letter says nothing about the photo
    assert printed("2024-06-27 21:54", "Portraits") == at(2024, 6, 27, 21, 54)
    assert printed("2024-13-45 21:54", "Portraits") is None and printed("", None) is None


def test_impossible_dates_are_not_believed():
    assert sound(at(2004, 1, 1, 0, 0)) is None and sound(at(1980, 5, 5)) is None and sound(9e10) is None and sound(None) is None


def test_the_camera_comes_before_the_editor(tmp_path):
    e = Image.Exif()
    e[0x0132] = "2025:01:01 09:00:00"
    e.get_ifd(0x8769)[0x9003] = "2023:07:08 09:10:11"
    Image.new("RGB", (90, 90)).save(tmp_path / "x.jpg", exif=e)
    with Image.open(tmp_path / "x.jpg") as img:
        assert in_file(img) == at(2023, 7, 8, 9, 10, 11)


def test_takeout_notes(tmp_path):
    p = tmp_path / "x.jpg"
    (tmp_path / "x.jpg.json").write_text(json.dumps({"photoTakenTime": {"timestamp": "1700000000"}}))
    assert beside(p) == (1700000000, None)
    (tmp_path / "x.jpg.json").write_text(json.dumps({"photoTakenTime": {"timestamp": "1700000000"},
                                                     "geoData": {"latitude": 26.3, "longitude": 73.0}}))
    assert beside(p) == (1700000000, (26.3, 73.0))
    (tmp_path / "x.jpg.json").write_text("not json")
    assert beside(p) == (None, None)


def test_the_day_of_a_big_copy_is_not_when_photos_were_taken(client, tmp_path, monkeypatch):
    monkeypatch.setattr(dates, "BUSY", 4)
    root, copied = tmp_path / "phone", at(2024, 10, 3, 12)
    for i in range(8):
        os.utime(make_photo(root / f"p{i}.jpg", seed=i), (copied + i, copied + i))
    os.utime(make_photo(root / "IMG_20210504_101112.jpg", seed=50), (copied + 9, copied + 9))
    os.utime(make_photo(root / "own.jpg", seed=51), (at(2022, 2, 2, 9), at(2022, 2, 2, 9)))
    make_photo(root / "exif.jpg", seed=52, exif_date="2020:03:04 05:06:07")
    ok(client.post("/api/folders", json={"path": str(root)}), 201)
    settle(client)
    how = {r["name"]: (r["taken_at"], r["taken_how"]) for r in client.service.db.all(
        "SELECT substr(path, ?) name, taken_at, taken_how FROM photos", (len(str(root)) + 2,))}
    assert all(how[f"p{i}.jpg"] == (None, None) for i in range(8))
    assert how["IMG_20210504_101112.jpg"] == (at(2021, 5, 4, 10, 11, 12), "name")
    assert how["own.jpg"] == (at(2022, 2, 2, 9), "file")
    assert how["exif.jpg"] == (at(2020, 3, 4, 5, 6, 7), "camera")

    days = ok(client.get("/api/timeline"))["days"]
    assert days == [["2022-02-02", 1], ["2021-05-04", 1], ["2020-03-04", 1], [None, 8]]
    order = [i["t"] for i in find(client)["items"]]
    assert order[:3] == sorted(order[:3], reverse=True) and order[3:] == [None] * 8          # the same order as the grid
    assert [d for d, _ in ok(client.get("/api/timeline", params={"sort": "old"}))["days"]] == [
        "2020-03-04", "2021-05-04", "2022-02-02", None]
    assert find(client, sort="old")["items"][-1]["t"] is None
    assert ok(client.get("/api/timeline", params={"year": 2021}))["days"] == [["2021-05-04", 1]]
    one = find(client)["items"][-1]["id"]
    assert ok(client.get(f"/api/photos/{one}"))["t"] is None and ok(client.get(f"/api/photos/{one}"))["saved"]


def test_a_changed_file_is_dated_again(client, tmp_path):
    p = make_photo(tmp_path / "a" / "x.jpg", seed=1, exif_date="2020:03:04 05:06:07")
    ok(client.post("/api/folders", json={"path": str(tmp_path / "a")}), 201)
    settle(client)
    make_photo(p, seed=2, size=(420, 200), exif_date="2021:03:04 05:06:07")
    ok(client.post("/api/scan"))
    settle(client)
    assert client.service.db.value("SELECT taken_at FROM photos") == at(2021, 3, 4, 5, 6, 7)
