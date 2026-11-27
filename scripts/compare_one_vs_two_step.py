"""Сравнивает одношаговый (только сегментация) и двухшаговый (классификация
+ сегментация) подходы на одних и тех же снимках: совпадение диагнозов и
время работы.

Более ранняя версия этого сравнения подгружала веса бинарного
классификатора (2 класса: здоров/глиома) в сеть с 4-классовой головой
(норма/глиома/глиобластома/астроцитома) через ``strict=False`` —
формы последнего слоя не совпадали, и реально загружались только веса
backbone, а голова оставалась случайно инициализированной. Валидного
4-классового диагностического классификатора в проекте нет, поэтому
здесь используется только обученная бинарная классификация
(здоров/глиома) — она и образует "первый шаг" двухшагового подхода;
финальный диагноз (тип глиомы) оба подхода определяют одинаково, по
объёмам сегментации (`neuromap.report.determine_tumor_type`).

Использование:
    python scripts/compare_one_vs_two_step.py \\
        --classifier models/classifier/best_model.pth \\
        --segmenter models/segmentation/best_model_weights.pth \\
        --images snimok1.png snimok2.png \\
        --out results/one_vs_two_step.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from neuromap.masks import CLASS_NAMES
from neuromap.models import BinaryGliomaClassifier, build_segmenter
from neuromap.report import calculate_volumes, determine_location, determine_tumor_type

IMG_SIZE_SEG = (256, 256)
IMG_SIZE_CLS = (224, 224)


def load_classifier(weights_path: Path, device) -> torch.nn.Module:
    model = BinaryGliomaClassifier(pretrained=False).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model


def load_segmenter(weights_path: Path, device) -> torch.nn.Module:
    model = build_segmenter(num_classes=len(CLASS_NAMES), pretrained_encoder=False).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model


def classify(model, image: np.ndarray, device) -> int:
    img_rgb = cv2.cvtColor(cv2.resize(image, IMG_SIZE_CLS), cv2.COLOR_GRAY2RGB)
    tensor = torch.from_numpy(img_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        return int(model(tensor).argmax(dim=1).item())


def segment(model, image: np.ndarray, device) -> np.ndarray:
    original_shape = image.shape
    resized = cv2.resize(image, IMG_SIZE_SEG).astype(np.float32) / 255.0
    tensor = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        mask = torch.argmax(model(tensor), dim=1).squeeze().cpu().numpy()
    return cv2.resize(mask.astype(np.uint8), (original_shape[1], original_shape[0]), interpolation=cv2.INTER_NEAREST)


def run_one_step(image, segmenter, device) -> dict:
    start = time.time()
    mask = segment(segmenter, image, device)
    volumes = calculate_volumes(mask)
    tumor_type, _ = determine_tumor_type(volumes)
    return {"diagnosis": tumor_type, "volumes": volumes, "time_sec": time.time() - start}


def run_two_step(image, classifier, segmenter, device) -> dict:
    start = time.time()
    is_tumor = classify(classifier, image, device) == 1
    if not is_tumor:
        return {"diagnosis": "норма", "volumes": None, "time_sec": time.time() - start}
    mask = segment(segmenter, image, device)
    volumes = calculate_volumes(mask)
    tumor_type, _ = determine_tumor_type(volumes)
    return {"diagnosis": tumor_type, "volumes": volumes, "time_sec": time.time() - start}


def main(classifier_path: Path, segmenter_path: Path, image_paths: list[Path], out_csv: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classifier = load_classifier(classifier_path, device)
    segmenter = load_segmenter(segmenter_path, device)

    rows = []
    for path in image_paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"Не удалось загрузить {path}, пропускаю")
            continue

        one_step = run_one_step(image, segmenter, device)
        two_step = run_two_step(image, classifier, segmenter, device)

        rows.append(
            {
                "filename": path.name,
                "one_step_diagnosis": one_step["diagnosis"],
                "two_step_diagnosis": two_step["diagnosis"],
                "match": one_step["diagnosis"] == two_step["diagnosis"],
                "one_step_time_sec": one_step["time_sec"],
                "two_step_time_sec": two_step["time_sec"],
            }
        )
        print(f"{path.name}: одношаговый={one_step['diagnosis']!r}, двухшаговый={two_step['diagnosis']!r}")

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    if len(df):
        match_rate = df["match"].mean() * 100
        print(f"\nСовпадение диагнозов: {df['match'].sum()}/{len(df)} ({match_rate:.1f}%)")
        print(f"Среднее время: одношаговый={df['one_step_time_sec'].mean():.3f}с, "
              f"двухшаговый={df['two_step_time_sec'].mean():.3f}с")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--segmenter", type=Path, required=True)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("results/one_vs_two_step.csv"))
    args = parser.parse_args()
    main(args.classifier, args.segmenter, args.images, args.out)
