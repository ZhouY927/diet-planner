"""数据完整性测试：五张冻结表与 docs/schema.md 的记录必须逐字节对得上。

这组用例的作用是「防止数据被悄悄改掉」——data/processed 被声明为冻结资产，
论文里的所有数字都来自它，一旦有人手工改了一格，md5 就会变，这里立刻失败。
运行：``python -m unittest discover -s tests -v``
"""

from __future__ import annotations

import csv
import hashlib
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "processed"
SCHEMA = REPO_ROOT / "docs" / "schema.md"

FROZEN = ("ingredients_zh.csv", "recipes.csv", "recipe_items.csv", "recipe_nutrition.csv", "dri_targets.csv")


def read_schema_records() -> dict[str, dict]:
    """从 schema.md 的表格里解析出 (行数, 列数, md5)，作为唯一事实来源。"""
    text = SCHEMA.read_text(encoding="utf-8")
    pattern = re.compile(
        r"\|\s*`([A-Za-z_]+\.csv)`\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*`([0-9a-f]{32})`\s*\|"
    )
    return {
        name: {"rows": int(rows), "cols": int(cols), "md5": md5}
        for name, rows, cols, md5 in pattern.findall(text)
    }


def md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def header_of(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return next(csv.reader(handle))


class FrozenDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records = read_schema_records()

    def test_schema_lists_all_five_tables(self) -> None:
        for name in FROZEN:
            self.assertIn(name, self.records, f"docs/schema.md 未记录 {name} 的行数/列数/md5")

    def test_md5_matches_schema(self) -> None:
        for name in FROZEN:
            with self.subTest(table=name):
                self.assertEqual(
                    md5_of(DATA_DIR / name),
                    self.records[name]["md5"],
                    f"{name} 的 md5 与 docs/schema.md 不一致：数据被改动过，需同步更新文档",
                )

    def test_row_count_matches_schema(self) -> None:
        for name in FROZEN:
            with self.subTest(table=name):
                with (DATA_DIR / name).open(encoding="utf-8-sig", newline="") as handle:
                    rows = sum(1 for _ in csv.reader(handle)) - 1
                self.assertEqual(rows, self.records[name]["rows"], f"{name} 数据行数不符")

    def test_column_count_matches_schema(self) -> None:
        for name in FROZEN:
            with self.subTest(table=name):
                self.assertEqual(len(header_of(DATA_DIR / name)), self.records[name]["cols"])


class NutrientSchemaTest(unittest.TestCase):
    NUTRIENTS = (
        "kcal", "protein_g", "fat_g", "carb_g", "fiber_g", "sodium_mg", "potassium_mg",
        "calcium_mg", "iron_mg", "zinc_mg", "selenium_ug", "magnesium_mg", "phosphorus_mg",
        "va_rae_ug", "ve_mg", "vc_mg", "b1_mg", "b2_mg", "b3_mg", "b6_mg",
        "folate_ug", "b12_ug", "vk_ug", "chol_mg",
    )

    def test_nutrition_table_has_24_nutrients_and_coverage(self) -> None:
        header = header_of(DATA_DIR / "recipe_nutrition.csv")
        for field in self.NUTRIENTS:
            self.assertIn(field, header, f"recipe_nutrition.csv 缺营养列 {field}")
            self.assertIn(f"cover_{field}", header, f"recipe_nutrition.csv 缺覆盖率列 cover_{field}")

    def test_ingredient_table_has_proxy_flag(self) -> None:
        header = header_of(DATA_DIR / "ingredients_zh.csv")
        for column in ("is_proxy", "匹配等级", "缺失字段", "fdc_id"):
            self.assertIn(column, header, f"ingredients_zh.csv 缺列 {column}")

    def test_proxy_flag_consistent_with_match_level(self) -> None:
        import pandas as pd

        ing = pd.read_csv(DATA_DIR / "ingredients_zh.csv", encoding="utf-8-sig")
        expected = (ing["匹配等级"].astype(str).str.strip() == "proxy").astype(int)
        self.assertTrue(
            (ing["is_proxy"].astype(int) == expected).all(),
            "is_proxy 与 匹配等级 不一致",
        )

    def test_missing_values_stay_empty(self) -> None:
        """缺失字段列声明为缺失的营养素，其单元格必须是空值而不是 0。"""
        import pandas as pd

        ing = pd.read_csv(DATA_DIR / "ingredients_zh.csv", encoding="utf-8-sig")
        checked = 0
        for _, row in ing.iterrows():
            missing = str(row.get("缺失字段") or "").split(";")
            for field in missing:
                field = field.strip()
                if field in self.NUTRIENTS:
                    self.assertTrue(
                        pd.isna(row[field]),
                        f"{row['中文名']} 的 {field} 被声明为缺失，却填了 {row[field]!r}",
                    )
                    checked += 1
        self.assertGreater(checked, 0, "没有任何缺失字段被检查到，说明测试本身失效")


if __name__ == "__main__":
    unittest.main(verbosity=2)
