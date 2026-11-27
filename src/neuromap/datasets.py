"""PyTorch Dataset-классы для классификации и сегментации.

У сегментационного датасета в одной из версий ноутбука отсутствовало
приведение маски к ``.long()`` после аугментации — из-за этого обучение
vanilla U-Net падало с ``RuntimeError: one_hot is only applicable to
index tensor of type LongTensor`` уже на первом батче. Здесь это
приведение сделано всегда, внутри датасета, а не оставлено на совести
вызывающего кода.
"""

from __future__ import annotations

import os
import random

import cv2
import numpy as np
import pydicom
import torch
from PIL import Image
from torch.utils.data import Dataset

from .masks import convert_mask_to_labels


class MRISegmentationDataset(Dataset):
    """Пары (срез, маска) из таблицы, собранной `build_segmentation_pairs.py`."""

    def __init__(self, df, augmentations=None):
        self.df = df.reset_index(drop=True)
        self.aug = augmentations

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(row["image_path"])

        mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(row["mask_path"])
        mask = convert_mask_to_labels(mask)

        if self.aug is not None:
            augmented = self.aug(image=image, mask=mask)
            image_tensor = augmented["image"].float()
            mask_tensor = augmented["mask"].long().squeeze()
        else:
            image_tensor = torch.from_numpy(image).float().unsqueeze(0) / 255.0
            mask_tensor = torch.from_numpy(mask).long()

        return image_tensor, mask_tensor


class MRIClassificationDataset(Dataset):
    """Срезы DICOM из папок по животным, с бинарной меткой здоров/болен.

    ``folders`` — список путей к папкам (каждая — один сюжет/животное),
    ``labels`` — 0 (здоров) или 1 (глиома) для каждой папки.
    Срезы одного животного не должны одновременно попадать в train и val —
    это обеспечивается тем, что разбиение идёт по ``folders``, а не по
    отдельным срезам (см. `scripts/train_classifier.py`).
    """

    def __init__(
        self,
        folders: list[str],
        labels: list[int],
        img_size=(224, 224),
        max_slices_per_subject: int = 30,
        transform=None,
        upsample_minority: bool = True,
    ):
        self.img_size = img_size
        self.transform = transform

        by_label: dict[int, list] = {0: [], 1: []}
        for folder, label in zip(folders, labels):
            files = sorted(os.listdir(folder))
            for f in files[:max_slices_per_subject]:
                by_label[label].append((folder, f))

        if upsample_minority and by_label[0] and by_label[1]:
            minority, majority = (0, 1) if len(by_label[0]) < len(by_label[1]) else (1, 0)
            repeats = len(by_label[majority]) // max(len(by_label[minority]), 1)
            if repeats > 1:
                by_label[minority] = by_label[minority] * repeats

        self.samples = []
        for label, items in by_label.items():
            for folder, fname in items:
                self.samples.append((folder, fname, label))
        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        folder, fname, label = self.samples[idx]
        ds = pydicom.dcmread(os.path.join(folder, fname), force=True)
        img = ds.pixel_array.astype(np.float32)
        if img.max() > img.min():
            img = (img - img.min()) / (img.max() - img.min())
        img = cv2.resize(img, self.img_size)
        img_rgb = np.stack([img, img, img], axis=-1)

        img_pil = Image.fromarray((img_rgb * 255).astype(np.uint8))
        image_tensor = self.transform(img_pil) if self.transform else torch.from_numpy(img_rgb).permute(2, 0, 1).float()

        return image_tensor, torch.tensor(label, dtype=torch.long), folder
