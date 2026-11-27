"""Собирает 3D-объёмы (NIfTI) по животным для обучения nnU-Net.

nnU-Net ожидает на вход целые 3D-объёмы, а не отдельные 2D-срезы — этот
скрипт группирует пары снимок/маска из `segmentation_pairs.csv` по
животному, складывает срезы в один 3D-массив и сохраняет в формате,
который понимает `nnUNetv2_plan_and_preprocess` / `nnUNetv2_train`.

Внимание: в одном из экспериментов для этого же набора данных
использовался ДРУГОЙ порядок цветов масок (99→опухоль, 147→отёк,
150→некроз), чем в основном пайплайне (147→опухоль, 150→отёк,
99→некроз, см. `src/neuromap/masks.py`). Если сравниваете Dice между
nnU-Net и основной моделью — убедитесь, что оба обучались на одном и
том же маппинге, иначе "опухоль" в одной модели может быть "некрозом" в
другой.

Использование:
    python scripts/prepare_nnunet_dataset.py \\
        --pairs data/segmentation_pairs.csv \\
        --out nnUNet_raw/Dataset500_GL261_3D \\
        --task-id 500 --task-name GL261_3D

После этого обучение запускается штатными командами nnU-Net:
    nnUNetv2_plan_and_preprocess -d 500 --verify_dataset_integrity
    nnUNetv2_train 500 3d_fullres 0
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from neuromap.masks import convert_mask_to_labels


def build_volumes(pairs_csv: Path, out_dir: Path, min_slices: int = 5) -> list[dict]:
    images_dir = out_dir / "imagesTr"
    labels_dir = out_dir / "labelsTr"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(pairs_csv)
    by_mouse: dict[str, list[dict]] = defaultdict(list)
    for _, row in df.iterrows():
        by_mouse[row["mouse"]].append(row.to_dict())

    cases = []
    for case_id, (mouse, rows) in enumerate(sorted(by_mouse.items())):
        rows.sort(key=lambda r: r["image_path"])

        volume_slices, mask_slices = [], []
        for row in rows:
            image = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
            if image is None or mask is None:
                continue
            image = image.astype(np.float32)
            image = (image - image.min()) / (image.max() - image.min() + 1e-8)
            volume_slices.append(image)
            mask_slices.append(convert_mask_to_labels(mask))

        if len(volume_slices) < min_slices:
            print(f"{mouse}: только {len(volume_slices)} срезов, пропускаю (нужно минимум {min_slices})")
            continue

        volume = np.stack(volume_slices, axis=0)
        labels = np.stack(mask_slices, axis=0)
        affine = np.eye(4)  # вокселю присвоен единичный размер — физический spacing неизвестен

        case_name = f"case_{case_id:05d}"
        nib.save(nib.Nifti1Image(volume, affine), images_dir / f"{case_name}_0000.nii.gz")
        nib.save(nib.Nifti1Image(labels, affine), labels_dir / f"{case_name}.nii.gz")
        cases.append({"case_id": case_id, "mouse": mouse, "num_slices": len(volume_slices)})
        print(f"{mouse} -> {case_name}: {len(volume_slices)} срезов")

    return cases


def write_dataset_json(out_dir: Path, task_name: str, num_cases: int) -> None:
    dataset_json = {
        "channel_names": {"0": "MRI"},
        "labels": {"background": 0, "tumor": 1, "edema": 2, "necrosis": 3},
        "numTraining": num_cases,
        "file_ending": ".nii.gz",
        "dataset_name": task_name,
        "tensorImageSize": "3D",
    }
    with open(out_dir / "dataset.json", "w") as f:
        json.dump(dataset_json, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task-name", type=str, default="GL261_3D")
    args = parser.parse_args()

    cases = build_volumes(args.pairs, args.out)
    write_dataset_json(args.out, args.task_name, len(cases))
    print(f"Готово: {len(cases)} 3D-объёмов, dataset.json записан в {args.out}")
