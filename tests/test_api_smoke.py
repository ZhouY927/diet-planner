"""应用层冒烟测试：路由注册、健康检查与候选菜清单。

不引入 httpx / TestClient，直接调用 FastAPI 的同步处理函数，做到零新增依赖
（``pytest`` 若已安装也能直接跑同一组用例）。
运行：``python -m unittest discover -s tests -v``
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

import src.app.main as app_main  # noqa: E402


class ApiSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = {getattr(route, "path", "") for route in app_main.app.routes}

    def test_routes_registered(self) -> None:
        for path in ("/plan", "/health", "/dishes", "/explain/{dish}"):
            self.assertIn(path, self.paths, f"路由 {path} 未注册")

    def test_health_reports_loaded_data(self) -> None:
        payload = app_main.health()
        self.assertEqual(payload["status"], "ok")
        self.assertGreater(payload["recipes"], 0)
        self.assertEqual(len(payload["slots"]), 7)
        self.assertTrue(Path(payload["data_dir"]).is_dir())
        self.assertIn("钠", payload["targets"])

    def test_dishes_lists_all_seven_categories(self) -> None:
        payload = app_main.get_dishes()
        self.assertGreater(payload["n_dishes"], 0)
        self.assertEqual(len(payload["categories"]), 7)
        self.assertEqual(payload["n_dishes"], app_main.health()["recipes"])
        first = payload["dishes"][0]
        for key in ("name", "category", "flavor"):
            self.assertIn(key, first)


if __name__ == "__main__":
    unittest.main(verbosity=2)
