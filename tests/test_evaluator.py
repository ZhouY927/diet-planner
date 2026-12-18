"""约束评估器测试：达标判定、覆盖率跳过与非法输入。

评估器是整个系统唯一的「达标权威」——搜索层的奖励函数、前端展示、论文里的
达标率都读它的结论，所以它必须有一组能锁住行为的测试。
运行：``python -m unittest discover -s tests -v``
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from constraints.evaluator import FIELDS, HARD_NUTRIENTS, MenuEvaluator  # noqa: E402


class EvaluatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ev = MenuEvaluator()
        cls.by_category: dict[str, list[str]] = {}
        for name, category in zip(cls.ev._names, cls.ev._categories):
            cls.by_category.setdefault(str(category), []).append(name)

    def test_loads_dishes_and_categories(self) -> None:
        self.assertGreater(self.ev.recipe_count, 0)
        for slot in ("早餐", "主食", "荤菜", "素菜", "汤", "加餐", "饮品"):
            self.assertIn(slot, self.by_category, f"数据缺类别 {slot}")

    def test_nutrients_cover_24_fields(self) -> None:
        self.assertEqual(len(FIELDS), 24)

    def test_evaluate_returns_separated_hard_and_soft(self) -> None:
        day = [self.by_category[slot][0] for slot in ("早餐", "主食", "荤菜", "素菜", "汤", "加餐", "饮品")]
        result = self.ev.evaluate(day)
        for key in ("dishes", "per_serving", "checks", "hard_violations", "hard_unknown", "hard_passed", "cost_yuan"):
            self.assertIn(key, result)
        self.assertEqual(len(result["checks"]["hard"]), len(HARD_NUTRIENTS))
        self.assertIsInstance(result["hard_passed"], bool)
        # 硬约束通过时不允许有违反项，反之必须有违反或覆盖不足
        if result["hard_passed"]:
            self.assertEqual(result["hard_violations"], [])
            self.assertEqual(result["hard_unknown"], [])

    def test_unknown_dish_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.ev.evaluate(["这道菜不存在"])

    def test_empty_menu_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.ev.evaluate([])

    def test_low_coverage_dish_is_skipped_not_zero(self) -> None:
        """覆盖率不足的单元格应记为「覆盖不足」，而不是当成 0 参与求和。"""
        import pandas as pd

        nutrition = pd.read_csv(self.ev.data_dir / "recipe_nutrition.csv", encoding="utf-8-sig")
        nutrition = nutrition.set_index(nutrition["菜名"].astype(str).str.strip())

        found = False
        for field in FIELDS:
            cover = pd.to_numeric(nutrition[f"cover_{field}"], errors="coerce")
            low = cover[cover < 95]
            if low.empty:
                continue
            found = True
            dish = str(low.index[0])
            result = self.ev.evaluate([dish])
            self.assertIn(
                field,
                result["skipped"],
                f"{dish} 的 {field} 覆盖率不足，但评估结果没有把它记为跳过",
            )
            break
        self.assertTrue(found, "数据里没有任何低覆盖单元格，该用例失去意义（请检查数据版本）")


if __name__ == "__main__":
    unittest.main(verbosity=2)
