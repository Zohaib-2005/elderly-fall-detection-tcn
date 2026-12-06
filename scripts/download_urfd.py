r"""Download the UR Fall Detection RGB videos (about 115 MB, 100 clips).

Run from the project root:
    python datasets\download_urfd.py            # adl + fall cam0 (70 clips, the useful ones)
    python datasets\download_urfd.py --all      # also fall cam1 (30 more clips)

Files go to datasets/raw/urfd/. Already-downloaded files are skipped, so it is safe to re-run.
Source: https://fenix.ur.edu.pl/mkepski/ds/uf.html
"""

import argparse
import re
import sys
import urllib.request
from pathlib import Path

PAGE = "https://fenix.ur.edu.pl/mkepski/ds/uf.html"
BASE = "https://fenix.ur.edu.pl/mkepski/ds/"
OUT = Path(__file__).resolve().parents[1] / "datasets" / "raw" / "urfd"


def fetch(url, timeout=60):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="also download fall cam1 clips")
    args = ap.parse_args()

    html = fetch(PAGE).decode("utf-8", errors="replace")
    files = sorted(set(re.findall(r"data/([a-z0-9-]+\.mp4)", html)))
    if not args.all:
        files = [f for f in files if "cam1" not in f]
    if not files:
        sys.exit("No video links found on the page; the site layout may have changed.")

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} clips -> {OUT}")
    failed = []
    for i, name in enumerate(files, 1):
        dest = OUT / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[{i}/{len(files)}] skip {name}")
            continue
        tmp = dest.with_suffix(".part")
        try:
            tmp.write_bytes(fetch(BASE + "data/" + name, timeout=120))
            tmp.replace(dest)  # only a complete file gets the final name
            print(f"[{i}/{len(files)}] ok   {name} ({dest.stat().st_size/1e6:.1f} MB)")
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            failed.append(name)
            print(f"[{i}/{len(files)}] FAIL {name}: {exc}")

    print(f"\nDone. {len(files)-len(failed)} ok, {len(failed)} failed.")
    if failed:
        print("Re-run the script to retry:", ", ".join(failed))


if __name__ == "__main__":
    main()
