"""Baseline для сравнения: U-Net с ResNet18-энкодером без предобучения.

Использует тот же сплит, аугментации и функцию потерь, что и основной
`train_segmentation.py` — отличается только архитектура энкодера и
отсутствие ImageNet-весов. Раньше этот прогон падал с
``RuntimeError: one_hot is only applicable to index tensor of type
LongTensor`` — причина была в датасете (маска не приводилась к
``.long()``), а не в этой модели; после переноса в
`neuromap.datasets.MRISegmentationDataset` эта ошибка не воспроизводится.

Использование:
    python scripts/train_segmentation_vanilla_unet.py --pairs data/segmentation_pairs.csv --out models/vanilla_unet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from neuromap.datasets import MRISegmentationDataset
from neuromap.metrics import dice_per_class
from neuromap.models import build_vanilla_unet

from train_segmentation import CLASS_WEIGHTS, NUM_CLASSES, CombinedLoss, group_split, train_augmentations, val_augmentations


def main(pairs_csv: Path, out_dir: Path, num_epochs: int, batch_size: int, lr: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(pairs_csv)
    train_df, val_df = group_split(df)

    train_loader = DataLoader(
        MRISegmentationDataset(train_df, train_augmentations()), batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(MRISegmentationDataset(val_df, val_augmentations()), batch_size=batch_size, shuffle=False)

    model = build_vanilla_unet(NUM_CLASSES).to(device)
    criterion = CombinedLoss(NUM_CLASSES, CLASS_WEIGHTS).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5)

    history = {"train_loss": [], "val_loss": [], "dice_tumor": [], "dice_edema": [], "dice_necrosis": []}

    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss = 0.0
        for images, masks in tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs} [train]"):
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss, dice_scores = 0.0, []
        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc=f"Epoch {epoch}/{num_epochs} [val]"):
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                val_loss += criterion(outputs, masks).item()
                dice_scores.append(dice_per_class(outputs, masks, NUM_CLASSES))
        avg_val_loss = val_loss / len(val_loader)
        avg_dice = np.mean(dice_scores, axis=0)
        scheduler.step(avg_val_loss)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["dice_tumor"].append(float(avg_dice[0]))
        history["dice_edema"].append(float(avg_dice[1]))
        history["dice_necrosis"].append(float(avg_dice[2]))
        print(f"Epoch {epoch}: train_loss={avg_train_loss:.4f} val_loss={avg_val_loss:.4f} dice={avg_dice}")

    torch.save(model.state_dict(), out_dir / "vanilla_unet_weights.pth")
    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
    with open(out_dir / "final_dice.json", "w") as f:
        json.dump(
            {"tumor": history["dice_tumor"][-1], "edema": history["dice_edema"][-1], "necrosis": history["dice_necrosis"][-1]},
            f, indent=2,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("models/vanilla_unet"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    main(args.pairs, args.out, args.epochs, args.batch_size, args.lr)
