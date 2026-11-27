"""Метрики для классификации и сегментации.

В исходных ноутбуках одни и те же метрики (Dice, IoU) были написаны
заново в нескольких местах, с небольшими расхождениями в обработке
пустых масок. Здесь — одна версия каждой метрики.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def dice_per_class(
    pred: torch.Tensor, target: torch.Tensor, num_classes: int, smooth: float = 1e-6
) -> list[float]:
    """Dice Score по классам 1..num_classes-1 (класс 0 = фон, пропускается).

    pred — логиты модели (B, C, H, W), target — маска классов (B, H, W).
    Если в батче нет пикселей класса ни в предсказании, ни в разметке,
    Dice для него считается равным 1.0 (нет ошибки на отсутствующем классе).
    """
    pred_mask = torch.argmax(pred, dim=1)
    scores = []
    for cls in range(1, num_classes):
        pred_cls = (pred_mask == cls).float()
        target_cls = (target == cls).float()
        intersection = (pred_cls * target_cls).sum()
        union = pred_cls.sum() + target_cls.sum()
        scores.append(1.0 if union == 0 else ((2.0 * intersection + smooth) / (union + smooth)).item())
    return scores


def segmentation_summary(
    all_preds: np.ndarray, all_targets: np.ndarray, num_classes: int
) -> dict:
    """Pixel accuracy + Dice/IoU по каждому классу на полном наборе предсказаний.

    all_preds и all_targets — плоские массивы индексов классов (уже argmax),
    собранные по всем срезам валидации/теста.
    """
    pixel_accuracy = float(np.mean(all_preds == all_targets))

    dice_scores, iou_scores = [], []
    for cls in range(num_classes):
        pred_cls = all_preds == cls
        target_cls = all_targets == cls
        tp = np.sum(pred_cls & target_cls)
        fp = np.sum(pred_cls & ~target_cls)
        fn = np.sum(~pred_cls & target_cls)
        dice_scores.append(float((2 * tp) / (2 * tp + fp + fn + 1e-6)))
        iou_scores.append(float(tp / (tp + fp + fn + 1e-6)))

    return {
        "pixel_accuracy": pixel_accuracy,
        "dice_per_class": dice_scores,
        "iou_per_class": iou_scores,
        "mean_dice": float(np.mean(dice_scores)),
        "mean_iou": float(np.mean(iou_scores)),
    }


def classification_metrics(y_true, y_pred, y_probs=None) -> dict:
    """Accuracy/precision/recall/F1 (+ AUC, если переданы вероятности)."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="binary", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="binary", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="binary", zero_division=0),
    }
    if y_probs is not None and len(set(y_true)) > 1:
        metrics["auc"] = roc_auc_score(y_true, y_probs)
    return metrics
