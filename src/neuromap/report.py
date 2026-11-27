"""Количественный анализ маски сегментации и шаблонное текстовое заключение.

Заключение собирается из измеренных чисел по шаблону, без свободной
генерации текста моделью. Решение намеренно: LLM и VLM для этой задачи
тестировались отдельно (см. `docs/llm_vlm_experiment.md`) и были
отклонены — галлюцинации и невоспроизводимость у LLM, VLM вообще не
читает медицинские снимки. Здесь — рабочий, воспроизводимый путь.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np

from .masks import EDEMA, NECROSIS, TUMOR


def calculate_volumes(mask: np.ndarray, voxel_mm: float = 0.1) -> dict:
    """Объёмы классов в мм³ по одному срезу (приближённо: пиксель × voxel_mm³).

    Для настоящего объёма в мм³ нужна физическая геометрия из DICOM
    (PixelSpacing, SliceThickness) — здесь voxel_mm задаётся вручную и
    является допущением, а не измеренной величиной; см. README.
    """
    tumor_px = int(np.sum(mask == TUMOR))
    edema_px = int(np.sum(mask == EDEMA))
    necrosis_px = int(np.sum(mask == NECROSIS))

    tumor_vol = tumor_px * voxel_mm**3
    edema_vol = edema_px * voxel_mm**3
    necrosis_vol = necrosis_px * voxel_mm**3
    total_vol = tumor_vol + edema_vol + necrosis_vol

    return {
        "tumor_pixels": tumor_px,
        "edema_pixels": edema_px,
        "necrosis_pixels": necrosis_px,
        "tumor_vol_mm3": tumor_vol,
        "edema_vol_mm3": edema_vol,
        "necrosis_vol_mm3": necrosis_vol,
        "total_vol_mm3": total_vol,
        "tumor_percent": (tumor_vol / total_vol * 100) if total_vol > 0 else 0.0,
        "edema_percent": (edema_vol / total_vol * 100) if total_vol > 0 else 0.0,
        "necrosis_percent": (necrosis_vol / total_vol * 100) if total_vol > 0 else 0.0,
    }


def determine_tumor_type(volumes: dict) -> tuple[str, str]:
    """Грубая оценка степени злокачественности по доле некроза в объёме.

    Это эвристика для демонстрационного отчёта, а не валидированный
    диагностический критерий — она не заменяет гистологическую
    верификацию.
    """
    necrosis_pct = volumes["necrosis_percent"]
    if necrosis_pct > 15:
        return "глиобластома (WHO grade IV)", "IV"
    if necrosis_pct > 5:
        return "анапластическая глиома (WHO grade III)", "III"
    return "диффузная глиома (WHO grade II)", "II"


def determine_location(mask: np.ndarray) -> str:
    """Полушарие по положению центра масс поражённой области (предложный падеж — для текста отчёта)."""
    y_coords, x_coords = np.where(mask > 0)
    if len(x_coords) == 0:
        return "локализация не определена"
    center_x = np.mean(x_coords)
    return "левом полушарии" if center_x < mask.shape[1] / 2 else "правом полушарии"


def generate_report(subject_id: str, volumes: dict, location: str, tumor_type: str) -> str:
    """Шаблонное текстовое заключение по измеренным объёмам."""
    edema_desc = (
        "выраженный" if volumes["edema_percent"] > 30
        else "умеренный" if volumes["edema_percent"] > 15
        else "незначительный"
    )
    necrosis_desc = (
        "обширный" if volumes["necrosis_percent"] > 20
        else "умеренный" if volumes["necrosis_percent"] > 10
        else "незначительный"
    )

    return f"""ЗАКЛЮЧЕНИЕ ПО РЕЗУЛЬТАТАМ МРТ-ИССЛЕДОВАНИЯ ГОЛОВНОГО МОЗГА

Субъект: {subject_id}
Дата: {datetime.now().strftime('%Y-%m-%d')}
Метод: МРТ головного мозга, T1-взвешенное изображение с контрастным усилением

1. ОПИСАНИЕ
В {location} визуализируется объёмное образование общим объёмом
{volumes['total_vol_mm3']:.1f} мм³ (оценка по площади маски, без учёта
реальной физической геометрии среза — см. ограничения в README).
  - Активная опухолевая ткань: {volumes['tumor_percent']:.0f}% ({volumes['tumor_vol_mm3']:.1f} мм³)
  - Зона некроза: {volumes['necrosis_percent']:.0f}% ({volumes['necrosis_vol_mm3']:.1f} мм³) — {necrosis_desc}
  - Перифокальный отёк: {volumes['edema_percent']:.0f}% ({volumes['edema_vol_mm3']:.1f} мм³) — {edema_desc}

2. ЗАКЛЮЧЕНИЕ
МР-картина в {location} соответствует диагнозу «{tumor_type}».

3. РЕКОМЕНДАЦИИ
  - Динамическое наблюдение
  - При прогрессировании — рассмотреть гистологическую верификацию
"""
