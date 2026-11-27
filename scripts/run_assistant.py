"""Прогоняет сегментатор на снимках и сохраняет текстовое заключение.

Два режима:
  --image     один снимок — печатает заключение в консоль;
  --data-dir  папка с подпапками по животным (images/ + masks/, как в
              segmentation_pairs.csv) — считает заключение по каждому
              животному (усреднение объёмов по срезам) и сохраняет его
              в `--out`, плюс сводную таблицу по всем животным.

Заключение — по шаблону (см. `neuromap.report`), не LLM: этот выбор и
причины см. в `docs/llm_vlm_experiment.md`.

Использование:
    python scripts/run_assistant.py --segmenter models/segmentation/best_model_weights.pth --image snimok.png
    python scripts/run_assistant.py --segmenter models/segmentation/best_model_weights.pth --data-dir data/MRI_3 --out reports/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from neuromap.masks import CLASS_NAMES, convert_mask_to_labels
from neuromap.models import build_segmenter
from neuromap.report import calculate_volumes, determine_location, determine_tumor_type, generate_report

IMG_SIZE = (256, 256)


def load_segmenter(weights_path: Path, device) -> torch.nn.Module:
    model = build_segmenter(num_classes=len(CLASS_NAMES), pretrained_encoder=False).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model


def segment(model, image: np.ndarray, device) -> np.ndarray:
    original_shape = image.shape
    resized = cv2.resize(image, IMG_SIZE).astype(np.float32) / 255.0
    tensor = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        mask = torch.argmax(model(tensor), dim=1).squeeze().cpu().numpy()
    return cv2.resize(mask.astype(np.uint8), (original_shape[1], original_shape[0]), interpolation=cv2.INTER_NEAREST)


def run_single_image(model, image_path: Path, device) -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(image_path)
    mask = segment(model, image, device)
    volumes = calculate_volumes(mask)
    tumor_type, _ = determine_tumor_type(volumes)
    location = determine_location(mask)
    print(generate_report(image_path.stem, volumes, location, tumor_type))


def run_on_subject(model, subject_dir: Path, device) -> dict | None:
    images_dir, masks_dir = subject_dir / "images", subject_dir / "masks"
    if not images_dir.exists():
        return None

    per_slice_volumes, locations = [], []
    for image_path in sorted(images_dir.iterdir()):
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        mask = segment(model, image, device)
        volumes = calculate_volumes(mask)
        if volumes["total_vol_mm3"] > 0:
            per_slice_volumes.append(volumes)
            locations.append(determine_location(mask))

    if not per_slice_volumes:
        return None

    avg_volumes = {
        key: float(np.mean([v[key] for v in per_slice_volumes]))
        for key in per_slice_volumes[0]
        if key.endswith(("_mm3", "_percent"))
    }
    main_location = max(set(locations), key=locations.count)
    return {"volumes": avg_volumes, "location": main_location}


def run_batch(model, data_dir: Path, out_dir: Path, device) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    subjects = sorted(p for p in data_dir.iterdir() if p.is_dir())

    summary_rows = []
    for subject_dir in tqdm(subjects, desc="Анализ животных"):
        result = run_on_subject(model, subject_dir, device)
        if result is None:
            continue
        tumor_type, grade = determine_tumor_type(result["volumes"])
        report = generate_report(subject_dir.name, result["volumes"], result["location"], tumor_type)
        (out_dir / f"report_{subject_dir.name}.txt").write_text(report, encoding="utf-8")
        summary_rows.append({"subject": subject_dir.name, "tumor_type": tumor_type, "grade": grade, **result["volumes"]})

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(out_dir / "summary.csv", index=False)
        print(f"Готово: {len(summary_rows)} заключений в {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segmenter", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=Path)
    group.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_segmenter(args.segmenter, device)

    if args.image:
        run_single_image(model, args.image, device)
    else:
        run_batch(model, args.data_dir, args.out, device)
