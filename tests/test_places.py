"""Places: reading positions, naming them, working out the missing ones, and searching by them."""

import io
import zipfile
from datetime import datetime

import pytest
from conftest import make_photo
from PIL import Image
from test_app import ok, settle
from test_explore import find

from visagefolio.places import Atlas, folder, km, plain
from visagefolio.stamps import position, spot
from visagefolio.video import _position

TOWNS = [("Bigcity", "Bigcity", "Oldname,Großstadt", 20.0, 70.0, 1_000_000, "AA", "01"),
         ("Hamlet", "Hamlet", "", 20.05, 70.02, 900, "AA", "01"),
         ("Farāway", "Faraway", "", 25.0, 75.0, 60_000, "AA", "02"),
         ("Abroad", "Abroad", "", 48.0, 2.0, 300_000, "BB", "09")]


@pytest.fixture
def towns(service):
    d = folder(service.paths.models)
    d.mkdir(parents=True, exist_ok=True)
    text = ""
    for n, (name, ascii_, also, lat, lon, people, cc, region) in enumerate(TOWNS, 1):
        text += "\t".join([str(n), name, ascii_, also, str(lat), str(lon), "P", "PPL", cc, "", region, "", "", "", str(people),
                           "", "", "", ""]) + "\n"
    with zipfile.ZipFile(d / "cities500.zip", "w") as z:
        z.writestr("cities500.txt", text)
    (d / "admin1CodesASCII.txt").write_text("AA.01\tFirst Region\tx\t1\nAA.02\tSecond Region\tx\t2\nBB.09\tThird\tx\t3\n")
    (d / "countryInfo.txt").write_text("# note\nAA\tx\tx\tx\tAland\nBB\tx\tx\tx\tBeeland\n")
    return service


def shot(path, when, lat=None, lon=None, seed=0):
    make_photo(path, seed=seed)
    e = Image.Exif()
    e.get_ifd(0x8769)[0x9003] = when
    if lat is not None:
        g = e.get_ifd(0x8825)
        g[1], g[3] = "N" if lat >= 0 else "S", "E" if lon >= 0 else "W"
        g[2], g[4] = ((abs(v) // 1, abs(v) % 1 * 60 // 1, abs(v) * 60 % 1 * 60) for v in (lat, lon))
    with Image.open(path) as img:
        img.load()
        img.save(path, quality=95, exif=e)


def test_reading_positions(tmp_path):
    shot(tmp_path / "a.jpg", "2024:01:02 03:04:05", -33.8688, 151.2093)
    with Image.open(tmp_path / "a.jpg") as img:
        assert position(img) == pytest.approx((-33.8688, 151.2093), abs=1e-3)
    b = io.BytesIO()
    Image.new("RGB", (9, 9)).save(b, "png")
    assert position(Image.open(b)) is None
    assert spot(0, 0) is None and spot("x", 1) is None and spot(91, 0) is None and spot(12.5, None) is None
    assert _position({"location": "+27.1751+078.0421/"}) == (27.1751, 78.0421) and _position({}) is None


def test_naming_positions(towns):
    a = Atlas(towns.paths.models)
    assert a.name(20.05, 70.02) == 1                       # a hamlet at the edge of a city goes by the city's name
    assert a.name(25.1, 75.1) == 3 and a.name(0, 0) is None
    assert a.by_id[3][1] == "Faraway" and plain("Zürich") == "Zürich"
    assert [r[1] for r in a.find("big")] == ["Bigcity"] and [r[1] for r in a.find("oldn")] == ["Bigcity"] and a.find(" ") == []
    import numpy as np
    assert km(np.array([20.0, 70.0]), np.array([21.0, 70.0])) == pytest.approx(111.2, abs=0.3)


@pytest.fixture
def travels(client, towns, tmp_path):
    root = tmp_path / "travels"
    shot(root / "city.jpg", "2024:03:05 10:00:00", 20.0, 70.0, 1)
    shot(root / "soon.jpg", "2024:03:05 11:00:00", seed=2)                 # an hour later, no position
    shot(root / "later.jpg", "2024:03:09 11:00:00", seed=3)                # days later: not known
    shot(root / "far.jpg", "2024:06:05 10:00:00", 25.0, 75.0, 4)
    shot(root / "abroad.jpg", "2023:06:05 10:00:00", 48.0, 2.0, 5)
    ok(client.post("/api/folders", json={"path": str(root)}), 201)
    settle(client)
    client.ids = {i["name"]: i["id"] for i in find(client)["items"]}
    return client


def names(c, **q):
    return {i["name"] for i in find(c, **q)["items"]}


def test_places_in_the_library(travels):
    where = {n: ok(travels.get(f"/api/photos/{i}"))["place"] for n, i in travels.ids.items()}
    assert where["city.jpg"]["name"] == "Bigcity" and where["city.jpg"]["how"] == "gps"
    assert where["soon.jpg"]["name"] == "Bigcity" and where["soon.jpg"]["how"] == "near" and where["later.jpg"] is None
    assert names(travels, place="1") == {"city.jpg", "soon.jpg"}
    assert names(travels, place="AA") == {"city.jpg", "soon.jpg", "far.jpg"} and names(travels, place="AA.02") == {"far.jpg"}
    assert travels.get("/api/photos", params={"place": "x' OR 1"}).status_code == 422
    got = ok(travels.get("/api/facets"))["places"]
    assert (got[0]["name"], got[0]["count"]) == ("Bigcity", 2) and len(got) == 3


def test_searching_with_a_place(travels):
    r = find(travels, q="in Bigcity")
    assert {i["name"] for i in r["items"]} == {"city.jpg", "soon.jpg"} and r["understood"]["place"]["name"] == "Bigcity"
    assert {i["name"] for i in find(travels, q="oldname 2024")["items"]} == {"city.jpg", "soon.jpg"}
    assert {i["name"] for i in find(travels, q="Beeland")["items"]} == {"abroad.jpg"}
    assert ok(travels.get("/api/photos", params={"q": "hamlets"}))["understood"]["place"] is None


def test_saying_where_a_photo_was_taken(travels):
    i = travels.ids
    assert [p["name"] for p in ok(travels.get("/api/places/find", params={"q": "abr"}))] == ["Abroad"]
    ok(travels.post("/api/photos/place", json={"ids": [i["later.jpg"], i["city.jpg"]], "place": 4}))
    ok(travels.post("/api/scan"))
    settle(travels)
    assert names(travels, place="4") == {"later.jpg", "city.jpg", "abroad.jpg"}                # kept, over the photo's own
    ok(travels.post("/api/photos/place", json={"ids": [i["city.jpg"]]}))                       # and "not known" is kept too
    travels.service.places.settle()
    assert ok(travels.get(f"/api/photos/{i['city.jpg']}"))["place"] is None
    assert travels.post("/api/photos/place", json={"ids": [i["far.jpg"]], "place": 999}).status_code == 400


def test_trips(client, towns, tmp_path):
    root = tmp_path / "year"
    for d in range(1, 21):
        shot(root / f"home{d}.jpg", f"2024:03:{d:02} 10:00:00", 20.0, 70.0, d)
    for n in range(9):
        shot(root / f"away{n}.jpg", f"2024:03:{22 + n // 5:02} 1{n}:00:00", 25.0, 75.0, 50 + n)
    ok(client.post("/api/folders", json={"path": str(root)}), 201)
    settle(client)
    [t] = ok(client.get("/api/trips"))
    assert t["name"] == "Faraway" and t["count"] == 9 and datetime.fromtimestamp(t["start"]).day == 22
    assert find(client, since=t["start"], until=t["end"] + 1)["total"] == 9


def test_no_list_of_towns(client, tmp_path, monkeypatch):
    """Offline, positions are kept and named another time."""
    def offline(*_):
        raise RuntimeError("no network")
    monkeypatch.setattr("visagefolio.api.ensure_places", offline)
    shot(tmp_path / "p" / "a.jpg", "2024:03:05 10:00:00", 20.0, 70.0)
    ok(client.post("/api/folders", json={"path": str(tmp_path / "p")}), 201)
    settle(client)
    pid = find(client)["items"][0]["id"]
    assert ok(client.get(f"/api/photos/{pid}"))["place"]["name"] is None and ok(client.get("/api/facets"))["places"] == []
    assert client.get("/api/places/find", params={"q": "a"}).status_code == 409
