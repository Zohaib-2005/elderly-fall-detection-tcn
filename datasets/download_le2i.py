"""Download the Le2i fall dataset (Kaggle upload by tuyenldvn) into datasets/raw/le2i/.

Kaggle needs a free account. One-time setup:
  1. pip install kagglehub
  2. kaggle.com -> your profile -> Settings -> API -> create a token.
  3. Give it to kagglehub either way (never paste it into code or chat):
       - save the downloaded kaggle.json to  C:\\Users\\<you>\\.kaggle\\kaggle.json
       - or set env vars KAGGLE_USERNAME and KAGGLE_KEY in your shell.

Run from the project root:
    python datasets\\download_le2i.py

Source: https://www.kaggle.com/datasets/tuyenldvn/falldataset-imvia
Licence on the page is "Unknown": fine for a university project, cite Le2i/IMVIA in the report.
"""

import argparse
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

HANDLE = "tuyenldvn/falldataset-imvia"
# The dataset is ~10 GB, so it lives on E: (C: is nearly full). Override with --out.
DEFAULT_OUT = Path(r"E:\fall_datasets\le2i")

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(DEFAULT_OUT), help="final folder for the dataset")
OUT = Path(ap.parse_args().out)
# Keep kagglehub's download cache on the same drive as OUT (never on C:).
os.environ["KAGGLEHUB_CACHE"] = str(OUT.parent / "_kagglehub_cache")


def main():
    try:
        import kagglehub
    except ImportError:
        sys.exit("kagglehub is not installed. Run:  python -m pip install kagglehub")

    if OUT.exists() and any(OUT.iterdir()):
        print(f"{OUT} already has files; delete it first if you want a fresh copy.")
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {HANDLE} to {OUT.parent} (about 10 GB, may take a while) ...")
        try:
            cache_dir = Path(kagglehub.dataset_download(HANDLE))
        except Exception as exc:
            sys.exit(f"Download failed: {exc}\nCheck your Kaggle token setup (see top of this file).")
        print(f"Downloaded to cache: {cache_dir}")
        if OUT.exists():
            OUT.rmdir()  # empty leftover folder
        shutil.move(str(cache_dir), str(OUT))  # same drive, so this is instant, no second copy
        shutil.rmtree(os.environ["KAGGLEHUB_CACHE"], ignore_errors=True)
        print(f"Moved to {OUT}")

    files = [p for p in OUT.rglob("*") if p.is_file()]
    exts = Counter(p.suffix.lower() for p in files)
    total_mb = sum(p.stat().st_size for p in files) / 1e6
    print(f"\n{len(files)} files, {total_mb:.0f} MB")
    for ext, n in exts.most_common():
        print(f"  {ext or '(no ext)'}: {n}")
    print("\nTop-level contents:")
    for p in sorted(OUT.iterdir())[:20]:
        print("  ", p.name)
    print("\nTell Claude the structure above (videos? annotation .txt files?) so the extractor can be written.")


if __name__ == "__main__":
    main()
