import io

import pytest
from PIL import Image

import fetch_images as fi


def png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buf, "PNG")
    return buf.getvalue()


def fake_api(license_name="CC BY-SA 4.0", mime="image/jpeg", missing=False):
    def get_json(_url):
        if missing:
            return {"query": {"pages": [{"title": "File:X.jpg", "missing": True}]}}
        return {"query": {"pages": [{"imageinfo": [{
            "url": "https://upload.example/x.jpg", "thumburl": "https://upload.example/thumb.jpg",
            "descriptionurl": "https://commons.example/wiki/File:X.jpg", "mime": mime,
            "width": 4000, "height": 3000, "thumbwidth": 1280, "thumbheight": 960, "size": 5_000_000,
            "extmetadata": {
                "LicenseShortName": {"value": license_name},
                "Artist": {"value": '<a href="u">Jane &amp; Co</a>'},
                "LicenseUrl": {"value": "https://cc.example/by-sa"},
            },
        }]}]}}
    return get_json


def test_parse_entries():
    text = (
        "# comment\n"
        "https://commons.wikimedia.org/wiki/File:Gas_cyl%C3%A9.jpg val  # why\n"
        "File:A_b.png neg\n\n"
    )
    e = fi.parse_entries(text)
    got = [(x.title, x.split, x.negative) for x in e]
    assert got == [("File:Gas cylé.jpg", "val", False), ("File:A b.png", "train", True)]


def test_parse_entries_default_split_every_fifth_is_val():
    e = fi.parse_entries("\n".join(f"File:{i}.jpg" for i in range(5)))
    assert [x.split for x in e] == ["train"] * 4 + ["val"]


@pytest.mark.parametrize("bad", ["File:A.jpg train val", "A.jpg", "https://x.org/other"])
def test_parse_entries_errors(bad):
    with pytest.raises(ValueError):
        fi.parse_entries(bad)


@pytest.mark.parametrize(
    ("name", "ok"),
    [
        ("CC BY-SA 4.0", True), ("CC BY 2.0", True), ("CC0", True), ("Public domain", True), ("PD-old", True),
        ("CC BY-NC 4.0", False), ("CC BY-ND 2.0", False), ("CC BY-NC-SA 3.0", False), ("", False),
        ("All rights reserved", False),
    ],
)
def test_license_ok(name, ok):
    assert fi.license_ok(name) is ok


def test_resolve_ok_and_rejections():
    meta = fi.resolve("File:X.jpg", fake_api())
    assert meta["author"] == "Jane & Co" and meta["ext"] == ".jpg" and meta["download_url"].endswith("thumb.jpg")
    for api in (fake_api("CC BY-NC 4.0"), fake_api(mime="image/gif"), fake_api(missing=True)):
        with pytest.raises(fi.Skip):
            fi.resolve("File:X.jpg", api)


def test_dry_run_downloads_nothing(tmp_path, capsys):
    urls = tmp_path / "urls.txt"
    urls.write_text("File:X.jpg\n")
    code = fi.run(urls, tmp_path / "ds", tmp_path / "s.csv", False, fake_api(), lambda _u: 1 / 0, pause=0)
    assert code == 0 and not (tmp_path / "ds").exists() and "Dry run" in capsys.readouterr().out


def test_download_writes_files_labels_and_csv(tmp_path):
    urls = tmp_path / "urls.txt"
    urls.write_text("File:Pos.jpg train\nFile:Neg.jpg val neg\n")
    code = fi.run(urls, tmp_path / "ds", tmp_path / "s.csv", True, fake_api(), lambda _u: png_bytes(), pause=0)
    assert code == 0
    assert (tmp_path / "ds/images/train/001_pos.jpg").exists()
    assert (tmp_path / "ds/labels/val/002_neg.txt").read_text() == ""
    assert not (tmp_path / "ds/labels/train/001_pos.txt").exists()
    rows = (tmp_path / "s.csv").read_text().splitlines()
    assert len(rows) == 3 and "CC BY-SA 4.0" in rows[1]


def test_rejected_licence_exits_1(tmp_path):
    urls = tmp_path / "urls.txt"
    urls.write_text("File:X.jpg\n")
    assert fi.run(urls, tmp_path / "ds", tmp_path / "s.csv", True, fake_api("CC BY-NC 4.0"), pause=0) == 1


def test_http_retries_on_429(monkeypatch):
    import urllib.error

    calls = []

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"ok"

    def fake_urlopen(req, timeout):
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many", {"Retry-After": "0"}, None)
        return Resp()

    monkeypatch.setattr(fi.urllib.request, "urlopen", fake_urlopen)
    assert fi._http("https://x.example") == b"ok" and len(calls) == 3


def test_http_gives_up_after_retries(monkeypatch):
    import urllib.error

    def always_429(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many", {"Retry-After": "0"}, None)

    monkeypatch.setattr(fi.urllib.request, "urlopen", always_429)
    with pytest.raises(urllib.error.HTTPError):
        fi._http("https://x.example", retries=2)


def test_parse_entries_title_with_spaces_and_options_last():
    (e,) = fi.parse_entries("File:Two Words (123).jpg val neg  # note")
    assert (e.title, e.split, e.negative) == ("File:Two Words (123).jpg", "val", True)


def test_parse_entries_explicit_numbers_are_stable():
    e = fi.parse_entries("003 File:A.jpg\n010 File:C.jpg val\n")
    assert [x.num for x in e] == [3, 10]
    with pytest.raises(ValueError, match="already used"):
        fi.parse_entries("005 File:A.jpg\n005 File:B.jpg")


def test_unnumbered_line_gets_next_free_number_wherever_it_is():
    e = fi.parse_entries("003 File:A.jpg\nFile:New.jpg\n004 File:B.jpg\nFile:New2.jpg\n")
    assert [x.num for x in e] == [3, 5, 4, 6]  # inserting a line never renames 003 or 004


def test_author_drops_boxes_after_the_name():
    raw = '<p><a href="u">Beroesz</a>\n</p>\n<div style="x">This file was uploaded with Commonist.</div>'
    assert fi.author_name(raw) == "Beroesz"
    assert fi.author_name('<a href="u">Jane &amp; Co</a>') == "Jane & Co"


def test_small_original_keeps_its_own_size():
    def api(_url):
        return {"query": {"pages": [{"imageinfo": [{
            "url": "https://upload.example/x.jpg", "thumburl": "https://upload.example/x.jpg", "mime": "image/jpeg",
            "width": 1024, "height": 768, "thumbwidth": 1280, "thumbheight": 960, "size": 1,
            "extmetadata": {"LicenseShortName": {"value": "CC0"}},
        }]}]}}
    meta = fi.resolve("File:X.jpg", api)
    assert (meta["width"], meta["height"]) == (1024, 768)


def test_csv_records_real_size_and_explicit_number(tmp_path):
    urls = tmp_path / "urls.txt"
    urls.write_text("014 File:Pos.jpg train\n")
    fi.run(urls, tmp_path / "ds", tmp_path / "s.csv", True, fake_api(), lambda _u: png_bytes(), pause=0)
    assert (tmp_path / "ds/images/train/014_pos.jpg").exists()
    row = (tmp_path / "s.csv").read_text().splitlines()[1].split(",")
    assert row[0] == "014_pos.jpg" and row[-2:] == ["10", "10"]
