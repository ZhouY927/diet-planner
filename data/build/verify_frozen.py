"""从 USDA 原始 CSV 复算冻结表，证明 data/processed 的数字不是手填的。

两层校验
--------
1. **食材层（默认）**：取 `ingredients_zh.csv` 里每个 `fdc_id`，回 `food_nutrient.csv`
   读取 24 项营养素，与食材表的每 100 g 数值逐格比对。
2. **菜品层（`--with-recipes`）**：再用 `recipe_items.csv` 的克数加权求和，与
   `recipe_nutrition.csv` 逐格比对，并核对 `cover_<字段>` 覆盖率。

原始数据不入库，用 `--raw` 指向 SR Legacy 解压目录（含 food.csv / food_nutrient.csv）。

    python data/build/verify_frozen.py --raw "D:\\path\\to\\FoodData_Central_sr_legacy_food_csv_2018-04"
    python data/build/verify_frozen.py --raw "..." --with-recipes

退出码：0 = 一致；1 = 有不一致。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "processed"

NUTRIENTS = {
    1008: "kcal", 1003: "protein_g", 1004: "fat_g", 1005: "carb_g", 1079: "fiber_g",
    1093: "sodium_mg", 1092: "potassium_mg", 1087: "calcium_mg", 1089: "iron_mg",
    1095: "zinc_mg", 1103: "selenium_ug", 1090: "magnesium_mg", 1091: "phosphorus_mg",
    1106: "va_rae_ug", 1109: "ve_mg", 1162: "vc_mg", 1165: "b1_mg", 1166: "b2_mg",
    1167: "b3_mg", 1175: "b6_mg", 1177: "folate_ug", 1178: "b12_ug", 1185: "vk_ug",
    1253: "chol_mg",
}
FIELDS = list(NUTRIENTS.values())
VALUE_TOLERANCE = 0.011  # 冻结表保留 2 位小数
COVER_TOLERANCE = 0.11   # cover_* 保留 1 位小数


def load_usda(raw_dir: Path) -> pd.DataFrame:
    """返回 index=fdc_id、columns=24 项营养素的每 100 g 数值表。"""
    nutrient_path = raw_dir / "food_nutrient.csv"
    if not nutrient_path.exists():
        raise SystemExit(f"找不到 {nutrient_path}，--raw 应指向 SR Legacy 解压目录")
    frames = []
    for chunk in pd.read_csv(
        nutrient_path,
        dtype={"fdc_id": str},
        usecols=["fdc_id", "nutrient_id", "amount"],
        chunksize=200_000,
    ):
        frames.append(chunk[chunk["nutrient_id"].isin(NUTRIENTS)])
    long = pd.concat(frames, ignore_index=True)
    wide = long.pivot_table(index="fdc_id", columns="nutrient_id", values="amount", aggfunc="first")
    return wide.rename(columns=NUTRIENTS)


def check_ingredients(usda: pd.DataFrame) -> int:
    ing = pd.read_csv(DATA_DIR / "ingredients_zh.csv", encoding="utf-8-sig", dtype={"fdc_id": str})
    print("=== 食材层：ingredients_zh.csv ← food_nutrient.csv ===")
    worst = {f: (0.0, "") for f in FIELDS}
    failures, missing_rows, absent_cells = 0, [], 0

    for _, row in ing.iterrows():
        fdc_id = str(row["fdc_id"]).strip()
        if fdc_id not in usda.index:
            missing_rows.append(f"{row['中文名']}({fdc_id})")
            continue
        for field in FIELDS:
            table = row[field]
            source = usda.at[fdc_id, field]
            if pd.isna(source):
                # 原始数据没有这项 → 冻结表也必须是空值（不能是 0）
                if not pd.isna(table):
                    failures += 1
                    print(f"  [FAIL] {row['中文名']}.{field}: 原始无数据，冻结表却是 {table!r}")
                    absent_cells += 1
                continue
            if pd.isna(table):
                failures += 1
                print(f"  [FAIL] {row['中文名']}.{field}: 原始有 {source}，冻结表为空")
                continue
            diff = abs(float(table) - float(source))
            if diff > VALUE_TOLERANCE:
                failures += 1
                print(f"  [FAIL] {row['中文名']}.{field}: 表 {table} vs 源 {source:.4f}")
            if diff > worst[field][0]:
                worst[field] = (diff, str(row["中文名"]))

    if missing_rows:
        print(f"  [WARN] {len(missing_rows)} 个 fdc_id 不在该原始包中：{', '.join(missing_rows[:5])}")
    top = sorted(worst.items(), key=lambda kv: -kv[1][0])[:3]
    print("  最大偏差: " + "；".join(f"{f} {d:.4f}（{w}）" for f, (d, w) in top))
    print(f"  结论: {'一致' if failures == 0 else f'{failures} 处不一致'}"
          + (f"，其中 {absent_cells} 处把「缺失」写成了数值" if absent_cells else ""))
    return failures


def check_recipes() -> int:
    ing = pd.read_csv(DATA_DIR / "ingredients_zh.csv", encoding="utf-8-sig")
    items = pd.read_csv(DATA_DIR / "recipe_items.csv", encoding="utf-8-sig")
    nutrition = pd.read_csv(DATA_DIR / "recipe_nutrition.csv", encoding="utf-8-sig")
    ing = ing.set_index(ing["中文名"].astype(str).str.strip())

    print("=== 菜品层：recipe_items × ingredients → recipe_nutrition ===")
    failures = 0
    max_diff = 0.0
    max_cover_diff = 0.0

    for _, row in nutrition.iterrows():
        name = str(row["菜名"]).strip()
        group = items[items["菜名"].astype(str).str.strip() == name]
        if group.empty:
            print(f"  [FAIL] {name}: 明细表里没有这道菜")
            failures += 1
            continue
        total_weight = float(group["克数"].sum())
        for field in FIELDS:
            acc = covered = 0.0
            for _, item in group.iterrows():
                coefficient = ing.at[str(item["中文名"]).strip(), field]
                grams = float(item["克数"])
                if pd.isna(coefficient):
                    continue
                acc += float(coefficient) * grams / 100.0
                covered += grams
            table_value = row[field]
            if pd.isna(table_value):
                continue
            diff = abs(acc - float(table_value))
            max_diff = max(max_diff, diff)
            if diff > VALUE_TOLERANCE:
                print(f"  [FAIL] {name}.{field}: 重算 {acc:.3f} vs 表 {table_value}")
                failures += 1
            cover = covered / total_weight * 100 if total_weight else 0.0
            table_cover = row.get(f"cover_{field}")
            if pd.notna(table_cover):
                cdiff = abs(cover - float(table_cover))
                max_cover_diff = max(max_cover_diff, cdiff)
                if cdiff > COVER_TOLERANCE:
                    print(f"  [FAIL] {name}.cover_{field}: 重算 {cover:.1f}% vs 表 {table_cover}%")
                    failures += 1

    print(f"  营养最大偏差 {max_diff:.4f}，覆盖率最大偏差 {max_cover_diff:.2f} 个百分点")
    print(f"  结论: {'一致' if failures == 0 else f'{failures} 处不一致'}")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从 USDA 原始 CSV 复算冻结表")
    parser.add_argument("--raw", type=Path, required=True, help="SR Legacy 解压目录（含 food_nutrient.csv）")
    parser.add_argument("--with-recipes", action="store_true", help="同时校验菜品层")
    args = parser.parse_args(argv)

    usda = load_usda(args.raw)
    failures = check_ingredients(usda)
    if args.with_recipes:
        failures += check_recipes()
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
