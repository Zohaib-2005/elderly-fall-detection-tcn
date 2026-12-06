"""Download the CAUCAFall videos (Mendeley Data 7w7fccy7ky, version 5) to E:/fall_datasets/caucafall.

Only the 100 .avi videos (~140 MB) are fetched, not the per-frame PNGs and YOLO labels.
Layout: <out>/<Subject.N>/<activity>/<file>.avi; each file is checked against the
SHA-256 published by Mendeley. Already downloaded, verified files are skipped.

Licence: CC BY 4.0. Cite: Eraso, Muñoz, Muñoz, Pinto, "Dataset CAUCAFall",
Mendeley Data, V5, doi:10.17632/7w7fccy7ky.5.

Run from the project root:
    python datasets/download_caucafall.py [--out E:/fall_datasets/caucafall]
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

API = "https://data.mendeley.com/public-api/datasets/7w7fccy7ky"
VERSION = 5
HEADERS = {"User-Agent": "curl/8.0"}  # the API answers 403 to Python's default agent


def _get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=120) as r:
        return r.read()


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def list_videos():
    folders = json.loads(_get(f"{API}/folders/{VERSION}"))
    by_id = {f["id"]: f for f in folders}
    videos = []
    for folder in folders:
        parent = by_id.get(folder.get("parent_id"))
        if parent is None or not parent["name"].startswith("Subject"):
            continue
        files = json.loads(_get(f"{API}/files?folder_id={folder['id']}&version={VERSION}"))
        for f in files:
            if f["filename"].lower().endswith(".avi"):
                videos.append((parent["name"], folder["name"], f["filename"],
                               f["content_details"]["sha256_hash"],
                               f["content_details"]["download_url"]))
    return videos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="E:/fall_datasets/caucafall")
    out = Path(ap.parse_args().out)
    videos = list_videos()
    print(f"{len(videos)} videos listed")
    for subject, activity, name, sha, url in videos:
        dest = out / subject / activity / name
        if dest.exists() and _sha256(dest) == sha:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(_get(url))
        if _sha256(dest) != sha:
            dest.unlink()
            raise RuntimeError(f"checksum mismatch: {subject}/{activity}/{name}")
        print(f"ok {subject}/{activity}/{name}", flush=True)
    print(f"Done: {out}")


if __name__ == "__main__":
    main()
