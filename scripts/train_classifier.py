"""Обучает бинарный классификатор здоровый/глиома (первый шаг двухшагового пайплайна).

Разбиение на train/test идёт по животным, а не по срезам: одно
здоровое и одно больное животное отложены на тест, остальные — в
обучение. Так срезы одного животного не оказываются одновременно и в
train, и в test.

Использование:
    python scripts/train_classifier.py --data data/MRI_3 --out models/classifier

Структура данных ожидается такой же, как в исходном датасете: одна
папка на животное со срезами DICOM внутри; здоровые животные — с
префиксом "Intact" в имени папки.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from neuromap.datasets import MRIClassificationDataset
from neuromap.metrics import classification_metrics
from neuromap.models import BinaryGliomaClassifier

NORM_MEAN, NORM_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def train_transforms() -> T.Compose:
    return T.Compose(
        [
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.3),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.GaussianBlur(3, sigma=(0.1, 1.0)),
            T.ToTensor(),
            T.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ]
    )


def eval_transforms() -> T.Compose:
    return T.Compose([T.ToTensor(), T.Normalize(mean=NORM_MEAN, std=NORM_STD)])


def split_by_subject(data_dir: Path) -> tuple[list, list, list, list]:
    all_folders = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    healthy = [f for f in all_folders if f.startswith("Intact")]
    tumor = [f for f in all_folders if not f.startswith("Intact")]

    test_folders = (healthy[:1] + tumor[:1])
    test_labels = [0] * min(1, len(healthy)) + [1] * min(1, len(tumor))
    train_folders = healthy[1:] + tumor[1:]
    train_labels = [0] * len(healthy[1:]) + [1] * len(tumor[1:])

    return (
        [str(data_dir / f) for f in train_folders],
        train_labels,
        [str(data_dir / f) for f in test_folders],
        test_labels,
    )


def main(data_dir: Path, out_dir: Path, num_epochs: int, batch_size: int, lr: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_folders, train_labels, test_folders, test_labels = split_by_subject(data_dir)
    print(f"Train: {len(train_folders)} животных, Test: {len(test_folders)} животных")

    train_dataset = MRIClassificationDataset(train_folders, train_labels, transform=train_transforms())
    test_dataset = MRIClassificationDataset(test_folders, test_labels, transform=eval_transforms(), upsample_minority=False)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = BinaryGliomaClassifier(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    best_acc, best_path = 0.0, out_dir / "best_model.pth"
    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_acc = 100.0 * correct / total
        scheduler.step(running_loss / len(train_loader))
        print(f"Epoch {epoch}: loss={running_loss / len(train_loader):.4f}, train_acc={train_acc:.2f}%")

        if train_acc > best_acc:
            best_acc = train_acc
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()

    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for images, labels, _ in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            y_true.extend(labels.tolist())
            y_pred.extend(outputs.argmax(1).cpu().tolist())
            y_prob.extend(probs.cpu().tolist())

    metrics = classification_metrics(y_true, y_pred, y_prob)
    metrics["best_train_accuracy"] = best_acc
    print("Тестовые метрики:", metrics)

    with open(out_dir / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("models/classifier"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    main(args.data, args.out, args.epochs, args.batch_size, args.lr)
