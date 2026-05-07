"""Download the companion Kaggle dataset and stage it for the notebooks.

Usage
-----
From the repo root::

    pip install kagglehub  # if not yet installed
    python scripts/download_data.py

What this does
--------------
1. Calls ``kagglehub.dataset_download`` to fetch
   ``ismaildcan/early-dropout-prediction-mooccube``. Files are cached under
   ``~/.cache/kagglehub/`` (or the kagglehub default for your OS).
2. Copies the four engineered parquet files into ``cache/`` at the repo
   root, so the RQ notebooks (``01_…`` through ``07_…``) can run without
   any further setup. Existing cache files are not overwritten unless
   ``--force`` is passed.
3. Optionally also stages the five raw-subset JSON files under
   ``MOOCCube_subset/`` so that ``00_preprocessing.ipynb`` can be
   re-executed end-to-end. Skip this with ``--no-raw`` if you only care
   about modelling.

Authentication
--------------
``kagglehub`` reads your Kaggle credentials from one of:
- ``~/.kaggle/access_token`` (new format), or
- ``~/.kaggle/kaggle.json`` (legacy format), or
- the ``KAGGLE_API_TOKEN`` / ``KAGGLE_USERNAME`` + ``KAGGLE_KEY``
  environment variables.
See https://www.kaggle.com/settings for token generation.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

DATASET_SLUG = "ismaildcan/early-dropout-prediction-mooccube"

PARQUET_FILES = [
    "course_meta.parquet",
    "enrollments.parquet",
    "features_by_window.parquet",
    "labels.parquet",
]

RAW_SUBSET_FILES = [
    "course.json",
    "user.json",
    "user-course.json",
    "user_video_act.json",
    "video.json",
]


def _copy(src: Path, dst: Path, *, force: bool) -> str:
    if dst.exists() and not force:
        return f"  [skip]  {dst.name} (already exists; use --force to overwrite)"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return f"  [copy]  {src.name} -> {dst.relative_to(Path.cwd())}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--no-raw",
        action="store_true",
        help="Skip copying the raw subset JSON files (Layer 2). Default copies them.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing files in cache/ and MOOCCube_subset/.",
    )
    args = parser.parse_args(argv)

    try:
        import kagglehub
    except ImportError:
        sys.stderr.write(
            "kagglehub is not installed. Run:\n    pip install kagglehub\n"
        )
        return 1

    repo_root = Path(__file__).resolve().parent.parent
    cache_dir = repo_root / "cache"
    raw_dir = repo_root.parent / "MOOCCube_subset"

    print(f"Downloading {DATASET_SLUG} via kagglehub...")
    src_root = Path(kagglehub.dataset_download(DATASET_SLUG))
    print(f"  source: {src_root}")

    print(f"\nStaging Layer 3 (parquet) -> {cache_dir}")
    for name in PARQUET_FILES:
        src = src_root / name
        if not src.exists():
            print(f"  [warn]  {name} not found in dataset; skipping")
            continue
        print(_copy(src, cache_dir / name, force=args.force))

    if args.no_raw:
        print("\nSkipping Layer 2 (raw subset) — --no-raw was set.")
    else:
        print(f"\nStaging Layer 2 (raw subset) -> {raw_dir}")
        for name in RAW_SUBSET_FILES:
            src = src_root / name
            if not src.exists():
                print(f"  [warn]  {name} not found in dataset; skipping")
                continue
            print(_copy(src, raw_dir / name, force=args.force))

    print("\nDone. You can now open `notebooks/` and run the RQ notebooks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
