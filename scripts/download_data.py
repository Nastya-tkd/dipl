"""Скачивает датасет МРТ мышей с глиомой из Zenodo.

Запись: https://zenodo.org/records/21882437
DOI: 10.5281/zenodo.21882437

Использование:
    python scripts/download_data.py [--out data/]

Файлы записи скачиваются через публичный Zenodo REST API (без токена,
запись открытая) и, если это zip-архивы, распаковываются в целевую папку.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import requests

RECORD_ID = "21882437"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"


def download_dataset(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    response = requests.get(API_URL, timeout=30)
    response.raise_for_status()
    record = response.json()

    files = record.get("files", [])
    if not files:
        raise RuntimeError(f"В записи Zenodo {RECORD_ID} не найдено файлов")

    for file_info in files:
        filename = file_info["key"]
        url = file_info["links"]["self"]
        target_path = out_dir / filename

        print(f"Скачиваю {filename}...")
        with requests.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(target_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)

        if filename.endswith(".zip"):
            print(f"Распаковываю {filename}...")
            with zipfile.ZipFile(target_path, "r") as zf:
                zf.extractall(out_dir)

    print(f"Готово. Данные в {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    download_dataset(args.out)
