#!/usr/bin/env python3
"""
validate_dataset.py — Audit a YOLO-format gas cylinder dataset.

Checks:
  - Image/label pairing (missing labels, orphan labels)
  - YOLO box format: 5 values, normalized [0,1], positive width/height
  - Tiny boxes (short side < 10 px) and near-duplicate boxes
  - Corrupt images (PIL verify)
  - Cross-split duplicate images (MD5)
  - Summary report: totals, positive/negative, train/val breakdown

Exit code: 0 if no ERROR, 1 if any ERROR.
"""

import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import yaml
from PIL import Image

TINY_BOX_PX = 10


def load_config(root: Path) -> dict:
    with open(root / "data.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def validate(root: Path) -> int:
    cfg = load_config(root)
    nc = cfg.get("nc", 1)
    errors, warnings = [], []
    total_boxes = 0
    positive_imgs = 0
    negative_imgs = 0
    split_stats = {}

    for split in ["train", "val"]:
        img_dir = root / cfg[split]
        lbl_dir = root / cfg[split].replace("images", "labels")

        imgs = sorted(img_dir.glob("*")) if img_dir.exists() else []
        lbls = sorted(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []

        img_stems = {p.stem for p in imgs}
        lbl_stems = {p.stem for p in lbls}

        # 1. Pairing checks
        for stem in img_stems - lbl_stems:
            warnings.append(f"[{split}] Image without label (background): {stem}")
        for stem in lbl_stems - img_stems:
            errors.append(f"[{split}] Label without image: {stem}")

        split_boxes = 0
        for img_path in imgs:
            try:
                with Image.open(img_path) as im:
                    im.verify()
                    w, h = im.size
            except Exception:
                errors.append(f"[{split}] Corrupt image: {img_path.name}")
                continue

            lbl_path = lbl_dir / (img_path.stem + ".txt")
            if not lbl_path.exists():
                negative_imgs += 1
                continue

            lines = [l.strip() for l in lbl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            if not lines:
                negative_imgs += 1
                continue

            positive_imgs += 1
            seen_boxes = []

            for lineno, line in enumerate(lines, 1):
                parts = line.split()
                if len(parts) != 5:
                    errors.append(f"[{split}] {lbl_path.name}:{lineno} bad format (need 5 values)")
                    continue

                try:
                    cls = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:])
                except ValueError:
                    errors.append(f"[{split}] {lbl_path.name}:{lineno} non-numeric")
                    continue

                if cls < 0 or cls >= nc:
                    errors.append(f"[{split}] {lbl_path.name}:{lineno} class id {cls} out of range")

                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
                    errors.append(f"[{split}] {lbl_path.name}:{lineno} center out of [0,1]")

                if bw <= 0 or bh <= 0 or bw > 1 or bh > 1:
                    errors.append(f"[{split}] {lbl_path.name}:{lineno} invalid width/height")

                if bw * w < TINY_BOX_PX or bh * h < TINY_BOX_PX:
                    warnings.append(f"[{split}] {lbl_path.name}:{lineno} tiny box (<{TINY_BOX_PX}px)")

                for prev in seen_boxes:
                    if abs(xc - prev[0]) < 0.02 and abs(yc - prev[1]) < 0.02:
                        warnings.append(f"[{split}] {lbl_path.name}:{lineno} near-duplicate box")
                        break
                seen_boxes.append((xc, yc, bw, bh))
                split_boxes += 1

        total_boxes += split_boxes
        split_stats[split] = {"images": len(imgs), "boxes": split_boxes}

    # 2. Cross-split leakage
    hashes = defaultdict(list)
    for split in ["train", "val"]:
        img_dir = root / cfg[split]
        if not img_dir.exists():
            continue
        for p in img_dir.glob("*"):
            hashes[md5(p)].append((split, p.name))
    for h, items in hashes.items():
        if len({s for s, _ in items}) > 1:
            errors.append(f"Same image in multiple splits: {items}")

    # 3. Report
    print("=" * 60)
    print("DATASET VALIDATION REPORT")
    print("=" * 60)
    print(f"Total images: {positive_imgs + negative_imgs}")
    print(f"  Positive (with cylinders): {positive_imgs}")
    print(f"  Negative (background):     {negative_imgs}")
    print(f"Total bounding boxes: {total_boxes}")
    print("Split breakdown:")
    for s, st in split_stats.items():
        print(f"  {s}: {st['images']} images, {st['boxes']} boxes")
    print(f"\nErrors: {len(errors)}")
    for e in errors[:50]:
        print(f"  [ERROR] {e}")
    print(f"Warnings: {len(warnings)}")
    for w in warnings[:50]:
        print(f"  [WARN ] {w}")
    print("=" * 60)
    return 0 if not errors else 1


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    sys.exit(validate(root))