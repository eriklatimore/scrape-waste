"""
Waste Image Dataset Scraper
============================
Downloads 200 organic + 200 inorganic household waste images
for training an image classification AI model.

Organic  → food scraps, fruit peels, vegetable waste, etc.
Inorganic → paper, plastic/polyester, cardboard, bottles, etc.

Usage:
    python3 scrape_waste_dataset.py

Output structure:
    dataset/
    ├── organic/        ← 200 images
    └── inorganic/      ← 200 images
"""

import os
import time
import hashlib
import logging
from pathlib import Path
from PIL import Image
from icrawler.builtin import BingImageCrawler, GoogleImageCrawler

# ─── CONFIG ────────────────────────────────────────────────────────────────────

OUTPUT_DIR = Path("dataset")
TARGET_PER_CLASS = 200          # images per class
MIN_SIZE = (80, 80)             # filter out tiny/corrupt images
MAX_RETRIES = 2

# Search queries for each class
# More queries = more variety; crawler distributes evenly across them
CLASSES = {
    "organic": [
        "food waste kitchen scraps",
        "fruit peel organic waste",
        "vegetable scraps compost",
        "rotting food garbage",
        "food leftovers trash bin",
        "banana peel food waste",
        "organic kitchen garbage",
        "coffee grounds food scraps",
        "egg shells food waste",
        "vegetable peels compost bin",
    ],
    "inorganic": [
        "plastic bottle waste rubbish",
        "paper waste crumpled trash",
        "polyester plastic bag garbage",
        "cardboard box waste",
        "plastic packaging waste bin",
        "paper trash rubbish pile",
        "plastic wrapper household waste",
        "newspaper waste garbage",
        "polythene bag rubbish",
        "plastic container waste recycling",
    ],
}

# ─── LOGGING ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─── HELPERS ───────────────────────────────────────────────────────────────────

def is_valid_image(path: Path) -> bool:
    """Return True if the file is a readable, non-tiny image."""
    try:
        with Image.open(path) as img:
            w, h = img.size
            return w >= MIN_SIZE[0] and h >= MIN_SIZE[1]
    except Exception:
        return False


def remove_duplicates(folder: Path) -> int:
    """Delete exact-duplicate files (by MD5 hash). Returns count removed."""
    seen, removed = {}, 0
    for f in sorted(folder.iterdir()):
        if not f.is_file():
            continue
        digest = hashlib.md5(f.read_bytes()).hexdigest()
        if digest in seen:
            f.unlink()
            removed += 1
        else:
            seen[digest] = f
    return removed


def clean_folder(folder: Path) -> int:
    """Remove corrupt/tiny images. Returns count removed."""
    removed = 0
    for f in folder.iterdir():
        if f.is_file() and not is_valid_image(f):
            f.unlink()
            removed += 1
    return removed


def rename_sequentially(folder: Path, prefix: str):
    """Rename all images to prefix_0001.jpg, prefix_0002.jpg, …"""
    files = sorted(f for f in folder.iterdir() if f.is_file())
    for i, f in enumerate(files, 1):
        new_name = folder / f"{prefix}_{i:04d}.jpg"
        f.rename(new_name)


def count_images(folder: Path) -> int:
    return sum(1 for f in folder.iterdir() if f.is_file())


# ─── CORE SCRAPER ──────────────────────────────────────────────────────────────

def scrape_class(class_name: str, queries: list[str], target: int, out_dir: Path):
    """Download `target` images for a class using multiple search queries."""
    out_dir.mkdir(parents=True, exist_ok=True)

    per_query = max(1, -(-target // len(queries)))  # ceiling division
    log.info(f"[{class_name.upper()}] {len(queries)} queries × ~{per_query} images each → target {target}")

    for i, query in enumerate(queries, 1):
        current = count_images(out_dir)
        if current >= target:
            log.info(f"  ✓ Target reached early at query {i}/{len(queries)} ({current} images)")
            break

        still_needed = target - current
        batch = min(per_query, still_needed + 20)  # slight over-fetch, cleaned later

        log.info(f"  [{i}/{len(queries)}] Searching: \"{query}\" → fetching {batch}")

        # Try Bing first
        try:
            crawler = BingImageCrawler(
                storage={"root_dir": str(out_dir)},
                downloader_threads=4,
                parser_threads=2,
                feeder_threads=1,
            )
            crawler.crawl(
                keyword=query,
                max_num=batch,
                min_size=MIN_SIZE,
                file_idx_offset="auto",
            )
        except Exception as e:
            log.warning(f"    Bing failed ({e}), trying Google…")
            try:
                crawler = GoogleImageCrawler(
                    storage={"root_dir": str(out_dir)},
                    downloader_threads=4,
                )
                crawler.crawl(
                    keyword=query,
                    max_num=batch,
                    min_size=MIN_SIZE,
                    file_idx_offset="auto",
                )
            except Exception as e2:
                log.error(f"    Google also failed: {e2}")

        time.sleep(1.5)  # polite pause between queries

    # ── Post-download cleanup ──
    bad = clean_folder(out_dir)
    dupes = remove_duplicates(out_dir)
    total = count_images(out_dir)
    log.info(f"  Cleaned: {bad} corrupt + {dupes} duplicates removed")
    log.info(f"  Final count for [{class_name}]: {total} images")

    if total < target:
        log.warning(f"  ⚠ Only {total}/{target} collected — try running again or add more queries")

    return total


# ─── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info("  Waste Dataset Scraper — Organic vs Inorganic")
    log.info("=" * 60)

    results = {}
    for class_name, queries in CLASSES.items():
        folder = OUTPUT_DIR / class_name
        log.info(f"\n{'─'*60}")
        log.info(f"  CLASS: {class_name.upper()}")
        log.info(f"{'─'*60}")
        count = scrape_class(class_name, queries, TARGET_PER_CLASS, folder)
        rename_sequentially(folder, class_name)
        results[class_name] = count_images(folder)  # recount after rename

    # ── Summary ──
    log.info(f"\n{'='*60}")
    log.info("  DATASET SUMMARY")
    log.info(f"{'='*60}")
    for cls, n in results.items():
        status = "✓" if n >= TARGET_PER_CLASS else "⚠"
        log.info(f"  {status}  {cls:<12} {n:>4} / {TARGET_PER_CLASS} images")
    log.info(f"\n  Saved to: {OUTPUT_DIR.resolve()}")
    log.info("  Done.\n")


if __name__ == "__main__":
    main()