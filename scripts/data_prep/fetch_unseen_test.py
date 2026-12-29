"""Fetch a small "unseen" test set of German roadside traffic-sign photos.

The model was trained/evaluated on GTSDB (2013 benchmark) + GTSRB. This
script downloads photographs from Wikimedia Commons that were never part
of either dataset, so they are a genuinely fresh generalization test.

Source: Wikimedia Commons category tree (Road signs in Germany by state /
by type). Only freely licensed files are taken (CC0 / public domain /
CC BY / CC BY-SA); every file's title, author and license are recorded in
manifest.json next to the images.

Usage (from the repo root):
  python scripts/data_prep/fetch_unseen_test.py --count 30

Output: data/fresh_test/images/*.jpg|png + manifest.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "fresh_test"
HEADERS = {"User-Agent": "traffic-sign-fresh-test/1.0 (project test set)"}
SLEEP = 4.0  # polite pause between API calls (Commons rate limits hard)

# Category tree walked for photographs (files + one level of subcategories).
SEED_CATEGORIES = [
    "Road signs in Germany by state",
    "Warning road signs in Germany by state",
    "Prohibitory road signs in Germany by state",
    "Regulatory road signs in Germany by state",
    "Speed limit zone road signs in Germany by state",
]

ALLOWED_LICENSE = re.compile(
    r"CC0|public domain|\bPD\b|CC BY(-SA)?\s*\d|CC BY-NC-SA\s*\d", re.I
)
MIN_WIDTH = 640
MIN_BYTES = 60_000  # below this it is likely an icon/diagram, not a scene


def api(params: dict) -> dict:
    """MediaWiki API GET with backoff on rate limiting."""
    params = {**params, "format": "json"}
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                wait = SLEEP * (3 ** attempt)
                print(f"  rate limited ({e.code}), waiting {wait:.0f}s")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("API unavailable after retries")


def category_members(cat: str) -> tuple[list[str], list[str]]:
    data = api({
        "action": "query", "list": "categorymembers",
        "cmtitle": f"Category:{cat}", "cmlimit": 50, "cmnamespace": "6|14",
    })
    members = data.get("query", {}).get("categorymembers", [])
    files = [m["title"] for m in members if m["ns"] == 6]
    subs = [m["title"] for m in members if m["ns"] == 14]
    time.sleep(SLEEP)
    return files, subs


def collect_candidates(max_files: int = 200) -> list[str]:
    """Breadth-first walk of the seed categories -> file titles."""
    titles: list[str] = []
    seen_cats: set[str] = set()
    queue = list(SEED_CATEGORIES)
    while queue and len(titles) < max_files:
        cat = queue.pop(0)
        if cat in seen_cats:
            continue
        seen_cats.add(cat)
        files, subs = category_members(cat)
        titles.extend(files)
        print(f"  {cat}: {len(files)} files, {len(subs)} subcats")
        queue.extend(s.replace("Category:", "") for s in subs)
    return titles[:max_files]


def fetch_imageinfo(titles: list[str]) -> list[dict]:
    """Batch imageinfo (url + license metadata) for up to 20 titles/call."""
    out: list[dict] = []
    for i in range(0, len(titles), 20):
        batch = titles[i:i + 20]
        data = api({
            "action": "query", "titles": "|".join(batch),
            "prop": "imageinfo",
            "iiprop": "url|mime|size|extmetadata",
        })
        for page in data.get("query", {}).get("pages", {}).values():
            ii = (page.get("imageinfo") or [None])[0]
            if not ii:
                continue
            meta = ii.get("extmetadata", {})
            out.append({
                "title": page.get("title", ""),
                "url": ii.get("url", ""),
                "mime": ii.get("mime", ""),
                "width": ii.get("width", 0),
                "height": ii.get("height", 0),
                "license": meta.get("LicenseShortName", {}).get("value", "?"),
                "artist": re.sub(r"<[^>]+>", "",
                                 meta.get("Artist", {}).get("value", "?")).strip(),
            })
        time.sleep(SLEEP)
    return out


def thumb_url(title: str, width: int = 1280) -> str:
    """Thumbnail URL via Special:FilePath.

    upload.wikimedia.org rate-limits full-size originals for bulk clients
    and explicitly asks to use the standard thumbnail sizes instead; the
    1280px thumb is plenty for testing (model input is ~1360px wide).
    """
    name = title.replace("File:", "")
    return ("https://commons.wikimedia.org/wiki/Special:FilePath/"
            + urllib.parse.quote(name)
            + f"?width={width}")


def download(title: str, dest: Path) -> bool:
    url = thumb_url(title)
    data = b""
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            break
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 2:
                wait = 15 * (attempt + 1)  # 15s, 30s -- then give up on this file
                print(f"    429 on file download, waiting {wait}s", flush=True)
                time.sleep(wait)
            else:
                print(f"    download failed: {e}", flush=True)
                return False
        except Exception as e:
            print(f"    download failed: {e}", flush=True)
            return False
    if len(data) < MIN_BYTES:
        print(f"    skipped (too small: {len(data)} bytes)", flush=True)
        return False
    dest.write_bytes(data)
    return True


def sanitize_name(title: str) -> str:
    """Filename stem used for downloads (mirrors the naming in main)."""
    name = re.sub(r"[^0-9A-Za-z._-]+", "_", title.replace("File:", ""))[:80]
    return name


def write_manifest(manifest_path: Path, manifest: list[dict]) -> None:
    """Persist the manifest (called after every download so kills lose nothing)."""
    manifest_path.write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--count", type=int, default=30, help="images to collect")
    ap.add_argument("--refresh", action="store_true",
                    help="ignore the cached candidate list and re-query Commons")
    args = ap.parse_args()

    images_dir = OUT_DIR / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    # Resume: keep images + manifest entries already fetched on earlier runs.
    manifest_path = OUT_DIR / "manifest.json"
    manifest: list[dict] = []
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"resuming with {len(manifest)} image(s) in manifest", flush=True)

    # Candidate cache: the category walk + metadata queries are the parts
    # that trip Commons rate limits, so only redo them on --refresh.
    cache_path = OUT_DIR / ".imageinfo_cache.json"
    if cache_path.exists() and not args.refresh:
        infos = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"cached metadata for {len(infos)} candidate files", flush=True)
    else:
        print("collecting file titles from Commons categories...", flush=True)
        titles = collect_candidates()
        print(f"{len(titles)} candidate files", flush=True)

        print("fetching image metadata + licenses...", flush=True)
        infos = fetch_imageinfo(titles)
        cache_path.write_text(
            json.dumps(infos, indent=1, ensure_ascii=False), encoding="utf-8"
        )

    # A killed run can leave downloaded files that never reached the
    # manifest -- adopt them by matching "NNN_<name>" against the cache.
    known_files = {m["file"] for m in manifest}
    by_stem: dict[str, dict] = {}
    for info in infos:
        by_stem.setdefault(Path(sanitize_name(info["title"])).stem, info)
    adopted = 0
    for f in sorted(images_dir.iterdir()):
        if not f.is_file() or f.name in known_files:
            continue
        m = re.match(r"(\d{3})_(.+)$", f.name)
        if not m:
            continue
        info = by_stem.get(Path(m.group(2)).stem)
        entry = ({**info, "file": f.name, "downloaded_as": "1280px thumbnail"}
                 if info else {"title": f"File:{m.group(2)}", "file": f.name,
                               "license": "unknown", "artist": "?",
                               "downloaded_as": "1280px thumbnail"})
        manifest.append(entry)
        adopted += 1
    if adopted:
        manifest.sort(key=lambda e: e["file"])
        write_manifest(manifest_path, manifest)
        print(f"adopted {adopted} file(s) left by an interrupted run "
              f"-> {len(manifest)} total", flush=True)

    done_titles = {m["title"] for m in manifest}
    for info in infos:
        if len(manifest) >= args.count:
            break
        if info["title"] in done_titles:
            continue
        if info["mime"] not in ("image/jpeg", "image/png"):
            continue
        if info["width"] < MIN_WIDTH:
            continue
        if not ALLOWED_LICENSE.search(info["license"]):
            continue
        ext = "jpg" if info["mime"] == "image/jpeg" else "png"
        name = sanitize_name(info["title"])
        dest = images_dir / f"{len(manifest) + 1:03d}_{name}"
        if dest.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            dest = dest.with_suffix(f".{ext}")
        print(f"  [{len(manifest) + 1}/{args.count}] {info['title']}", flush=True)
        if download(info["title"], dest):
            manifest.append({**info, "file": dest.name,
                             "downloaded_as": "1280px thumbnail"})
            write_manifest(manifest_path, manifest)  # survive kills
        time.sleep(8)  # upload.wikimedia.org rate-limits bulk clients

    write_manifest(manifest_path, manifest)
    print(f"\n{len(manifest)} images -> {images_dir}", flush=True)
    print(f"manifest -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
