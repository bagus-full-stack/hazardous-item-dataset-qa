"""Fetch candidate images from Wikimedia Commons and record their licence.

You pick the images (urls.txt); this script only resolves metadata, checks the licence,
downloads, and writes docs/sources.csv. By default it is a dry run: it lists what it
would download and downloads nothing. Add --download to fetch the files.

urls.txt, one image per line:
    [NNN] https://commons.wikimedia.org/wiki/File:Example.jpg  [train|val]  [neg]
    014 File:Name with spaces.jpg val neg   # options go last; lines may end with a '# comment'
NNN is the file number (014_name.jpg). It is stable: removing, inserting or reordering lines
never renames files. A line without NNN gets the highest number in the file + 1 (the next
free one, in line order), so a new image can go anywhere. A number used twice is an error.
`neg` marks a negative image (empty label file is created). Without train/val, every 5th image goes to val.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "dataset-qa-fetch/1.0 (dataset curation script)"
IMAGE_EXT = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
THUMB_WIDTH = 1280  # downscale big originals; smaller images are returned as is
COLUMNS = [
    "file", "split", "label_type", "title", "source_url", "author", "license", "license_url", "width", "height",
]


class Skip(Exception):
    """This entry cannot be used; the message says why."""


@dataclass
class Entry:
    title: str
    split: str
    negative: bool
    num: int


def parse_entries(text: str) -> list[Entry]:
    entries: list[Entry] = []
    used: dict[int, int] = {}  # number -> line, for explicit numbers
    for n, raw in enumerate(text.splitlines(), start=1):
        m = re.match(r"\s*(\d+)\s+\S", re.split(r"\s+#", raw, maxsplit=1)[0])
        if m:
            if int(m[1]) in used:
                raise ValueError(f"urls.txt line {n}: number {int(m[1]):03d} already used on line {used[int(m[1])]}")
            used[int(m[1])] = n
    free = max(used, default=0)
    for n, raw in enumerate(text.splitlines(), start=1):
        line = re.split(r"\s+#", raw.strip(), maxsplit=1)[0].strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        if tokens[0].isdigit() and len(tokens) > 1:
            num = int(tokens.pop(0))
        else:
            free += 1
            num = free
        opts: set[str] = set()
        while len(tokens) > 1 and tokens[-1].lower() in {"train", "val", "neg"}:  # titles may contain spaces
            opts.add(tokens.pop().lower())
        ref = " ".join(tokens)
        if {"train", "val"} <= opts:
            raise ValueError(f"urls.txt line {n}: choose train or val, not both")
        if ref.startswith("http"):
            path = urllib.parse.urlparse(ref).path
            if "/wiki/" not in path:
                raise ValueError(f"urls.txt line {n}: not a Commons file page URL")
            ref = urllib.parse.unquote(path.split("/wiki/", 1)[1])
        title = ref.replace("_", " ")
        if not title.startswith("File:"):
            raise ValueError(f"urls.txt line {n}: expected a 'File:' title")
        split = "val" if "val" in opts else "train" if "train" in opts else (
            "val" if len(entries) % 5 == 4 else "train"
        )
        entries.append(Entry(title, split, "neg" in opts, num))
    return entries


def license_ok(name: str) -> bool:
    """Accept public domain, CC0 and CC BY / BY-SA. Reject NC, ND and anything unknown."""
    tokens = name.lower().replace("-", " ").split()
    if not tokens or "nc" in tokens or "nd" in tokens:
        return False
    return (
        tokens[:2] == ["cc", "by"]
        or tokens[0] in {"cc0", "pd"}
        or " ".join(tokens[:2]) == "public domain"
    )


def clean_html(value: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", value))).strip()


def author_name(value: str) -> str:
    """Artist field without the licence/upload boxes Commons appends after the name."""
    return clean_html(re.split(r"<(?:div|table)\b", value, maxsplit=1)[0])


def slugify(title: str) -> str:
    stem = Path(title.removeprefix("File:")).stem
    ascii_stem = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_stem.lower()).strip("-")[:40] or "image"


def _http(url: str, retries: int = 4) -> bytes:
    """GET with retry on HTTP 429 (Commons rate limit), honouring Retry-After."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == retries:
                raise
            retry_after = exc.headers.get("Retry-After", "")
            time.sleep(int(retry_after) if retry_after.isdigit() else 5 * (attempt + 1))
    raise AssertionError("unreachable")


def _http_json(url: str) -> dict:
    return json.loads(_http(url))


def resolve(title: str, get_json=_http_json) -> dict:
    params = {
        "action": "query", "format": "json", "formatversion": "2", "redirects": "1", "titles": title,
        "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": str(THUMB_WIDTH),
    }
    data = get_json(f"{API}?{urllib.parse.urlencode(params)}")
    pages = data.get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing") or not pages[0].get("imageinfo"):
        raise Skip("file not found on Commons")
    info = pages[0]["imageinfo"][0]
    ext = IMAGE_EXT.get(info.get("mime", ""))
    if not ext:
        raise Skip(f"unsupported type {info.get('mime')}")
    meta = info.get("extmetadata", {})

    def field(key: str) -> str:
        return clean_html(meta.get(key, {}).get("value", ""))

    licence = field("LicenseShortName")
    if not license_ok(licence):
        raise Skip(f"licence not allowed: {licence or 'unknown'}")
    # Commons reports thumb sizes even when the original is smaller and is served as is.
    small = (info.get("width") or 0) <= THUMB_WIDTH
    return {
        "ext": ext,
        "download_url": info.get("thumburl") or info["url"],
        "source_url": info.get("descriptionurl", ""),
        "author": author_name(meta.get("Artist", {}).get("value", "")) or "unknown",
        "license": licence,
        "license_url": field("LicenseUrl"),
        "width": info.get("width") if small else info.get("thumbwidth") or info.get("width"),
        "height": info.get("height") if small else info.get("thumbheight") or info.get("height"),
        "orig_mb": info.get("size", 0) / 1e6,
    }


def run(
    urls_file: Path, dataset_dir: Path, sources_csv: Path, download: bool,
    get_json=_http_json, get_bytes=_http, pause: float = 0.3,
) -> int:
    entries = parse_entries(urls_file.read_text(encoding="utf-8"))
    rows, failures = [], 0
    for entry in entries:
        try:
            meta = resolve(entry.title, get_json)
        except (Skip, urllib.error.URLError, json.JSONDecodeError, KeyError) as exc:
            print(f"REJECTED  {entry.title}: {exc}")
            failures += 1
            continue
        finally:
            time.sleep(pause)
        name = f"{entry.num:03d}_{slugify(entry.title)}{meta['ext']}"
        kind = "negative" if entry.negative else "positive"
        print(
            f"{name}  {entry.split:5} {kind:8} {meta['width']}x{meta['height']}  "
            f"orig {meta['orig_mb']:.1f} MB  {meta['license']}  by {meta['author']}"
        )
        if download:
            img = dataset_dir / "images" / entry.split / name
            lbl = dataset_dir / "labels" / entry.split / f"{img.stem}.txt"
            img.parent.mkdir(parents=True, exist_ok=True)
            lbl.parent.mkdir(parents=True, exist_ok=True)
            if not img.exists():
                img.write_bytes(get_bytes(meta["download_url"]))
                time.sleep(pause)
            if entry.negative:
                lbl.touch()
            with Image.open(img) as im:  # record the real size, not the one the API announced
                meta["width"], meta["height"] = im.size
            rows.append({
                "file": name, "split": entry.split, "label_type": kind, "title": entry.title,
                "source_url": meta["source_url"], "author": meta["author"], "license": meta["license"],
                "license_url": meta["license_url"], "width": meta["width"], "height": meta["height"],
            })
    if download:
        sources_csv.parent.mkdir(parents=True, exist_ok=True)
        with sources_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Downloaded {len(rows)} files, wrote {sources_csv}")
    else:
        print("Dry run: nothing downloaded. Re-run with --download to fetch these files.")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fetch Wikimedia Commons images with licence tracking.")
    p.add_argument("urls_file", nargs="?", default="urls.txt")
    p.add_argument("--dataset-dir", default="dataset")
    p.add_argument("--sources", default="docs/sources.csv")
    p.add_argument("--download", action="store_true", help="download (default is a dry run)")
    args = p.parse_args(argv)
    try:
        return run(Path(args.urls_file), Path(args.dataset_dir), Path(args.sources), args.download)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
