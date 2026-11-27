"""Архитектуры моделей: бинарный классификатор и сегментатор.

Классификатор обучен отличать здоровый срез от среза с глиомой — это
первый шаг двухшагового пайплайна (классификация → сегментация).
В одном из более поздних экспериментов классификатор пробовали
переиспользовать как 4-классовый (норма/глиома/глиобластома/астроцитома),
загружая эти же веса в сеть с другой последней линейной головой через
``strict=False``. Формы последнего слоя не совпадали, поэтому эта голова
по факту оставалась случайно инициализированной — валидного 4-классового
диагностического классификатора в проекте нет, и в этом репозитории он
не используется. Класс ниже — только рабочая, обученная 2-классовая
версия.
"""

import segmentation_models_pytorch as smp
import torch.nn as nn
from torchvision import models


class BinaryGliomaClassifier(nn.Module):
    """ResNet18 с заменённой головой: здоровый срез / срез с глиомой."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.backbone = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        return self.backbone(x)


def build_segmenter(num_classes: int = 4, pretrained_encoder: bool = True) -> nn.Module:
    """U-Net с энкодером EfficientNet-B0 для сегментации опухоль/отёк/некроз."""
    return smp.Unet(
        encoder_name="efficientnet-b0",
        encoder_weights="imagenet" if pretrained_encoder else None,
        in_channels=1,
        classes=num_classes,
    )


def build_vanilla_unet(num_classes: int = 4) -> nn.Module:
    """U-Net без предобучения (ResNet18-энкодер) — baseline для сравнения."""
    return smp.Unet(
        encoder_name="resnet18",
        encoder_weights=None,
        in_channels=1,
        classes=num_classes,
    )
