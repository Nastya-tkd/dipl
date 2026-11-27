"""Обучает U-Net (EfficientNet-B0) для сегментации опухоль/отёк/некроз.

Разбиение на train/val — по животным (группами), а не по отдельным
срезам. В одной из ранних версий этого скрипта разбиение делалось через
`train_test_split(df, stratify=df['mouse'])`, что НЕ гарантирует
групповое разбиение: `stratify` балансирует классы внутри случайного
разбиения строк, а не держит все срезы одного животного в одной выборке
— то есть срезы одной мыши могли оказаться и в train, и в val
одновременно. Здесь это исправлено через `GroupShuffleSplit`.

Использование:
    python scripts/train_segmentation.py --pairs data/segmentation_pairs.csv --out models/segmentation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import segmentation_models_pytorch as smp
from neuromap.datasets import MRISegmentationDataset
from neuromap.metrics import dice_per_class, segmentation_summary
from neuromap.models import build_segmenter

IMG_SIZE = (256, 256)
NUM_CLASSES = 4  # фон, опухоль, отёк, некроз
CLASS_WEIGHTS = (0.1, 5.0, 3.0, 2.0)


def train_augmentations() -> A.Compose:
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=30, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.GaussNoise(var_limit=(0.0, 0.05), p=0.3),
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.3),
            A.Resize(*IMG_SIZE),
            A.Normalize(mean=(0.485,), std=(0.229,)),
            ToTensorV2(),
        ]
    )


def val_augmentations() -> A.Compose:
    return A.Compose([A.Resize(*IMG_SIZE), A.Normalize(mean=(0.485,), std=(0.229,)), ToTensorV2()])


class CombinedLoss(nn.Module):
    """Dice + взвешенная CrossEntropy — лосс даёт NaN, если веса классов
    не приведены к тому же устройству, что и логиты (была такая ошибка
    в одной из ранних версий); здесь веса регистрируются как буфер."""

    def __init__(self, num_classes: int, class_weights: tuple[float, ...]):
        super().__init__()
        self.dice = smp.losses.DiceLoss(mode="multiclass", classes=num_classes)
        self.register_buffer("weights", torch.tensor(class_weights))

    def forward(self, pred, target):
        ce = nn.functional.cross_entropy(pred, target, weight=self.weights.to(pred.device))
        return self.dice(pred, target) + ce


def group_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, val_idx = next(splitter.split(df, groups=df["mouse"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)


def main(pairs_csv: Path, out_dir: Path, num_epochs: int, batch_size: int, lr: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(pairs_csv)
    train_df, val_df = group_split(df)
    print(f"Train: {len(train_df)} срезов ({train_df['mouse'].nunique()} животных)")
    print(f"Val:   {len(val_df)} срезов ({val_df['mouse'].nunique()} животных)")
    assert set(train_df["mouse"]).isdisjoint(val_df["mouse"]), "Утечка: одна мышь в train и val"

    train_loader = DataLoader(
        MRISegmentationDataset(train_df, train_augmentations()), batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(MRISegmentationDataset(val_df, val_augmentations()), batch_size=batch_size, shuffle=False)

    model = build_segmenter(NUM_CLASSES).to(device)
    criterion = CombinedLoss(NUM_CLASSES, CLASS_WEIGHTS).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    history = {"train_loss": [], "val_loss": [], "val_dice_tumor": [], "val_dice_edema": [], "val_dice_necrosis": []}
    best_val_loss = float("inf")

    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss = 0.0
        for images, masks in tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs} [train]"):
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss, dice_tumor, dice_edema, dice_necrosis = 0.0, [], [], []
        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc=f"Epoch {epoch}/{num_epochs} [val]"):
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                val_loss += criterion(outputs, masks).item()
                tumor, edema, necrosis = dice_per_class(outputs, masks, NUM_CLASSES)
                dice_tumor.append(tumor)
                dice_edema.append(edema)
                dice_necrosis.append(necrosis)
        avg_val_loss = val_loss / len(val_loader)
        scheduler.step(avg_val_loss)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_dice_tumor"].append(float(np.mean(dice_tumor)))
        history["val_dice_edema"].append(float(np.mean(dice_edema)))
        history["val_dice_necrosis"].append(float(np.mean(dice_necrosis)))

        print(
            f"Epoch {epoch}: train_loss={avg_train_loss:.4f} val_loss={avg_val_loss:.4f} "
            f"dice(опухоль/отёк/некроз)={history['val_dice_tumor'][-1]:.3f}/"
            f"{history['val_dice_edema'][-1]:.3f}/{history['val_dice_necrosis'][-1]:.3f}"
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), out_dir / "best_model_weights.pth")

    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)

    model.load_state_dict(torch.load(out_dir / "best_model_weights.pth", map_location=device))
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            preds = torch.argmax(model(images), dim=1).cpu().numpy()
            all_preds.append(preds.flatten())
            all_targets.append(masks.numpy().flatten())
    summary = segmentation_summary(np.concatenate(all_preds), np.concatenate(all_targets), NUM_CLASSES)
    print("Итоговые метрики на val:", summary)
    with open(out_dir / "metrics_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("models/segmentation"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    main(args.pairs, args.out, args.epochs, args.batch_size, args.lr)
