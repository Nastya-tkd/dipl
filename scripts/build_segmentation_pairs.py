"""Собирает таблицу (снимок, маска) из распакованного датасета.

Ожидается, что `scripts/download_data.py` уже распаковал датасет в
`data/`, и что для каждого животного есть папка с подпапками изображений
и масок — либо `images/` + `masks/`, либо CVAT-экспорт `JPEGImages/` +
`SegmentationClass/`. Срез и маска считаются парой, если имя маски
начинается с имени файла снимка (без расширения).

Использование:
    python scripts/build_segmentation_pairs.py --data data/ --out data/segmentation_pairs.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IMAGE_DIR_NAMES = ("images", "JPEGImages")
MASK_DIR_NAMES = ("masks", "SegmentationClass")


def _find_subdir(mouse_dir: Path, candidates: tuple[str, ...]) -> Path | None:
    for name in candidates:
        path = mouse_dir / name
        if path.is_dir():
            return path
    return None


def build_pairs(data_dir: Path) -> pd.DataFrame:
    pairs = []
    for mouse_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        images_dir = _find_subdir(mouse_dir, IMAGE_DIR_NAMES)
        masks_dir = _find_subdir(mouse_dir, MASK_DIR_NAMES)
        if images_dir is None or masks_dir is None:
            continue

        mask_files = {f.name: f for f in masks_dir.iterdir()}
        for image_path in sorted(images_dir.iterdir()):
            stem = image_path.stem
            match = next((f for name, f in mask_files.items() if name.startswith(stem)), None)
            if match is None:
                continue
            pairs.append(
                {
                    "mouse": mouse_dir.name,
                    "image_path": str(image_path),
                    "mask_path": str(match),
                }
            )

    return pd.DataFrame(pairs)


def report_mask_colors(df: pd.DataFrame) -> None:
    """Печатает, какие значения серого реально встречаются в масках.

    Полезно проверить перед обучением: `src/neuromap/masks.py` ожидает
    конкретные значения (99/147/150) — если датасет размечен иначе,
    маппинг там нужно будет поправить.
    """
    colors: set[int] = set()
    for mask_path in df["mask_path"].unique():
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        colors.update(np.unique(mask).tolist())
    print(f"Значения серого во всех масках: {sorted(colors)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/segmentation_pairs.csv"))
    args = parser.parse_args()

    df = build_pairs(args.data)
    print(f"Найдено пар снимок+маска: {len(df)} (животных: {df['mouse'].nunique() if len(df) else 0})")
    if len(df):
        report_mask_colors(df)
        df.to_csv(args.out, index=False)
        print(f"Сохранено в {args.out}")
