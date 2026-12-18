# -*- coding: utf-8 -*-
"""把 ``data/raw/*.zip`` 解压成 ``build_dataset.py`` 期望的目录结构。

USDA FoodData Central 的两个原始压缩包不入库（``data/raw/`` 在 .gitignore 内），
仓库里只保留可重建的说明与脚本。重建流程::

    python data/reference/extract_raw.py     # data/raw/*.zip → data/raw/<zip 名>/
    python data/reference/build_dataset.py   # → data/processed/ 五个 CSV
    python data/reference/validate_dataset.py

压缩包内部已含顶层目录（如 ``FoodData_Central_sr_legacy_food_csv_2018-04/``），
故统一解压到以压缩包名命名的子目录，与 ``build_dataset.py`` 里的路径一致。
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE.parent / "raw"


def extract(zip_path: Path, force: bool = False) -> Path:
    """解压单个压缩包到 ``data/raw/<zip 名>/``，返回目标目录。"""
    target = RAW_DIR / zip_path.stem
    if target.exists() and not force:
        print(f"[跳过] 已存在 {target}（加 --force 可重新解压）")
        return target
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(target)
    print(f"[完成] {zip_path.name} → {target}")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="解压 data/raw 下的 USDA 原始数据压缩包")
    parser.add_argument("--force", action="store_true", help="目标目录已存在时也重新解压")
    args = parser.parse_args(argv)

    zips = sorted(RAW_DIR.glob("*.zip"))
    if not zips:
        print(f"data/raw 下没有 zip：{RAW_DIR}")
        print("请先放入 FoodData_Central_sr_legacy_food_csv_2018-04.zip 与 "
              "FoodData_Central_foundation_food_csv_2025-04-24.zip（见 data/reference/README.md §1）")
        return 1
    for zip_path in zips:
        extract(zip_path, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
