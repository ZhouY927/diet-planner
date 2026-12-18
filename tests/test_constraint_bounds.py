"""约束边界测试：DRI 区间换算、口径一致性与状态取值。

论文里的「达标率」全靠这里的分支判定，所以把边界算术单独立一组用例：
能量是「目标值 ±10%」而不是上下限、钠是「≤ 上限」、覆盖率阈值固定为 95%。
运行：``python -m unittest discover -s tests -v``
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from constraints.evaluator import (  # noqa: E402
    ENERGY_TOLERANCE,
    HARD_NUTRIENTS,
    MIN_COVERAGE,
    SOFT_NUTRIENTS,
    MenuEvaluator,
)


class BoundaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ev = MenuEvaluator()
        cls.dri = pd.read_csv(cls.ev.data_dir / "dri_targets.csv", encoding="utf-8-sig")

    def test_energy_uses_target_plus_minus_10_percent(self) -> None:
        target = float(self.dri.loc[self.dri["营养素"] == "能量", "下限"].iloc[0])
        lower, upper, readable = self.ev._energies["能量"]
        self.assertEqual(ENERGY_TOLERANCE, 0.10)
        self.assertIn("±10%", str(readable), "能量目标应标注为「目标值 ±10%」")
        self.assertAlmostEqual(lower, target * 0.9, places=6)
        self.assertAlmostEqual(upper, target * 1.1, places=6)

    def test_sodium_is_upper_bound_only(self) -> None:
        lower, upper, _ = self.ev._energies["钠"]
        self.assertIsNone(lower, "钠不该有下限")
        self.assertEqual(upper, 2000.0)

    def test_all_constraint_kinds_are_known(self) -> None:
        self.assertTrue(set(self.dri["约束类型"].astype(str).str.strip()) <= {"≥", "≤", "区间"})

    def test_lower_never_exceeds_upper(self) -> None:
        for name_zh, (lower, upper, _) in self.ev._energies.items():
            if lower is not None and upper is not None:
                self.assertLessEqual(lower, upper, f"{name_zh} 的下限大于上限")

    def test_coverage_threshold_is_95(self) -> None:
        self.assertEqual(MIN_COVERAGE, 95.0)

    def test_hard_and_soft_nutrients_are_declared(self) -> None:
        self.assertEqual(set(HARD_NUTRIENTS), {"能量", "蛋白质", "钠", "钙", "铁"})
        self.assertEqual(set(SOFT_NUTRIENTS), {"膳食纤维"})

    def test_per_serving_is_not_recipe_total(self) -> None:
        """评估器用「每人份」口径：单道菜的结果必须等于营养表 ÷ 份数。"""
        nutrition = pd.read_csv(self.ev.data_dir / "recipe_nutrition.csv", encoding="utf-8-sig")
        row = nutrition.iloc[0]
        result = self.ev.evaluate([str(row["菜名"]).strip()])
        servings = float(row["份数"])
        expected = float(row["kcal"]) / servings
        self.assertAlmostEqual(result["per_serving"]["kcal"], expected, places=2)

    def test_check_status_is_one_of_three(self) -> None:
        names = [str(n).strip() for n in self.ev._names[:7]]
        result = self.ev.evaluate(names)
        for item in result["checks"]["hard"] + result["checks"]["soft"]:
            self.assertIn(item["status"], {"达标", "未达标", "覆盖不足"})
            if item["status"] == "达标":
                self.assertIs(item["passed"], True)
                self.assertEqual(item["direction"], None)
            elif item["status"] == "未达标":
                self.assertIs(item["passed"], False)
                self.assertIn(item["direction"], {"不足", "超标"})
                self.assertGreater(item["gap"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
