# NutriPlan

**项目名**：NutriPlan

**论文题目**：《基于营养知识图谱与混合搜索的约束饮食规划》

**所属领域**：知识表示与知识推理（辅：群智能与智能计算），自然语言处理作为交互界面。

## 项目简介

NutriPlan 是一个"基于营养知识图谱与混合搜索的约束饮食规划"系统。系统以营养知识图谱为核心知识载体，先用图谱规则做多跳推理（给出「可推荐 / 硬性排除」及证据路径），再以 MCTS 与遗传算法两条启发式搜索路径，在营养、热量、禁忌、口味等约束下生成个性化的饮食方案，并通过自然语言界面与用户交互。

## 目录说明

```
diet-planner/
├── data/
│   ├── processed/      # 五个冻结 CSV（入库，任何环节不得改写）
│   └── build/          # 数据溯源说明 + 从 USDA 原始包复算冻结表的脚本
├── src/
│   ├── kg/             # 营养知识图谱：本体设计、三元组抽取、图谱构建与存储
│   ├── search/         # 搜索与优化：MCTS / GA / 大模型语义先验 / 偏好校准
│   ├── constraints/    # 约束建模与校验：营养、热量、禁忌、偏好等约束
│   ├── common/         # 公共组件：OpenAI 兼容的大模型客户端（唯一实现）
│   └── app/            # 应用层：自然语言交互界面与服务入口
├── experiments/        # 对照实验：纯大模型基线、数值幻觉量化
├── results/            # 实验结果与评估输出（三方对比 CSV 入库，报告不入库）
├── docs/               # 设计文档、论文相关材料
└── tests/              # 单元测试（标准库 unittest，25 项）
```

## 数据与自洽性

项目只保留运行必需的 `data/processed/` 五张 CSV（食材、菜谱、明细、逐菜营养、DRI 目标），
它们是**已冻结的派生数据**：入库、只读，行数与 md5 记录在
[`docs/schema.md`](docs/schema.md) §1.1。

`python src/constraints/evaluator.py --check` 做**不依赖任何外部脚本**的五表算术自洽检查：
用 `recipe_items.csv` 的克数乘 `ingredients_zh.csv` 的每 100 g 系数重算每道菜的 24 项营养与
覆盖率，再与 `recipe_nutrition.csv` 逐单元格比对，报告最大偏差（当前最大偏差 0.005，
属表内 2 位小数的四舍五入，结论「一致」）。

数据来源与外部复算见 [`data/build/provenance.md`](data/build/provenance.md)：
拿到 USDA 原始包后可跑 `python data/build/verify_frozen.py --raw <SR Legacy 目录> --with-recipes`，
直接从 `food_nutrient.csv` 重算食材与菜品两层，证明冻结表里的数字不是手填的（原始包约 50 MB，不入库）。

## 环境准备

```bash
conda create -n diet-planner python=3.10
conda activate diet-planner
pip install -r requirements.txt
```

```powershell
Copy-Item .env.example .env      # Windows；不填 key 也能跑，语义先验自动降级为中性分
```

`.env` 只留在本地（已 gitignore），字段含义见 `.env.example`；同名环境变量优先于 `.env`。
仓库不含任何密钥。

## 运行方式

系统层是 FastAPI 后端 + 单页前端（`src/app/main.py` + `src/app/static/index.html`），不依赖任何外网资源。

两种启动方式：

- 双击仓库根目录的 `start.bat`：自动切到脚本所在目录，用 conda 环境 `diet-planner` 的 Python 启动服务，服务就绪后自动打开 <http://127.0.0.1:8000>；按 Ctrl+C 或关闭窗口即停止服务。若 8000 端口已被占用会直接提示。
- 命令行启动：

```bash
pip install -r requirements.txt
uvicorn src.app.main:app --reload
```

然后浏览器打开 <http://127.0.0.1:8000> 使用中文界面（三个一键预设画像：高血压 / 素食 / 减脂）；
接口文档在 <http://127.0.0.1:8000/docs>。

接口一览：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/plan` | 入参画像（性别、年龄、活动水平、健康状况多选、过敏/忌口、每日预算、偏好口味、**偏好反馈 5–10 条**），返回七天菜单（每天 7 坑位）、每日营养与达标判定、周汇总、购物清单、每道菜的理由与证据路径、被排除的候选及原因、偏好校准结果 |
| GET | `/explain/{dish}?profile=...` | 单菜解释，`profile` 传画像 JSON 或预设名（`高血压` / `素食` / `减脂` / `hypertension` …） |
| GET | `/dishes` | 候选菜清单（菜名/类别/口味），供前端「口味反馈校准」下拉使用 |
| GET | `/health` | 健康检查（数据装载情况、约束目标、缓存命中） |

启动后进程内会缓存典型画像结果并后台预热三个预设，单次 `/plan` 一般在 3 秒内返回
（首次启动需构建图谱与读取数据表，冷启动约 15 秒，之后才达到该速度）。
候选菜偏少的画像（纯素、带偏好校准）需要跑更大预算的建池，单次约 10–16 秒；
若某些坑位的可用菜不足 ⌈7/3⌉ = 3 道，报告会在 `relaxations` 里说明「同菜 ≤ 3 次/周」无法满足及原因。
纯素画像下「荤菜」坑位没有任何候选，系统按每人份蛋白质从高到低取一半素菜候选回填该坑位
（与「素菜」坑位不重叠，避免一天里出现同一道菜两次），并在 `relaxations` 里标注 `slot_fallback`。

## 测试

```bash
python -m unittest discover -s tests -v     # 25 项，约 1.4 秒
```

四组用例分别锁住：五张冻结表的 md5/行数/列数与 `docs/schema.md` 逐字节一致、约束评估器的
达标判定与「覆盖率不足跳过」、DRI 边界算术（能量按目标 ±10%、钠只设上限）、应用层路由与健康检查。
测试只用标准库 `unittest`，不新增依赖；装了 `pytest` 也能发现同一批用例。

## 大模型语义引导（可开关）

`src/search/llm_prior.py` 用 `.env` 里配置的 OpenAI 兼容模型（默认 DeepSeek）给候选菜打
0–1 的语义契合度并附一句理由，结果按「模型 + 画像 + 候选菜集合」缓存在 `.cache/llm_prior.json`，
同一画像重复求解不再调用模型。

- **只输出语义分与理由**：提示词禁止模型给出营养数值，返回后再擦除「数字 + 单位」；
  营养数值与达标判定仍全部来自 `data/processed` 与 `src/constraints/evaluator.py`；
- **两路信号**：MCTS / GA 用它做候选剪枝（契合度 < 0.25 的菜在坑位候选里剔除，坑位至少留 4 道）
  与先验打分（模拟回报按 `0.75×约束奖励 + 0.25×契合度` 混合；GA 适应度另有 `--w-prior`）；
- **降级**：无 key、网络失败、回复非法时全部取中性分 0.5 并在 `note` 里标注，主流程不受影响；
- **消融**：`--no-llm-prior` 完全关闭语义信号。

```bash
python src/search/llm_prior.py                              # 查看某画像下的契合度
python src/search/mcts.py --sims 300                        # 默认开启语义先验
python src/search/mcts.py --no-llm-prior --out /tmp/mcts_no_llm.csv
python src/search/ga.py                                     # 整周 GA（默认开启）
python src/search/ga.py --no-llm-prior --out /tmp/ga_no_llm.csv
```

## 小样本偏好校准

`src/search/calibrate.py` 把 5–10 条「想吃 / 不想吃」反馈折算成食材、口味、类别权重
（乘性更新，单维截断在 [0.2, 2.0]）：

- 不想吃的菜权重 ≈ 0.2，低于剔除线 0.35 → `/plan` 直接从候选里去掉；
- 同口味 / 同类别 / 共用食材的菜权重 ≈ 0.55–0.8 → 保留但显著降权，并作为 `quality` 项
  （权重 0.35）并入 GA 适应度；
- 想吃的一侧权重 > 1，同等营养/成本下优先选中。

```bash
python src/search/calibrate.py --demo        # 校准前后一周推荐对比（会写 results/calibration_demo.txt）
python src/search/calibrate.py --demo --no-plan   # 只看权重变化
```

前端「口味反馈校准」卡片可直接添加反馈：选菜 → 想吃/不想吃 → 添加，收集 5–10 条后点
「生成一周方案」即带上校准；把反馈删空再生成一次，可对比校准前后菜单的变化。

大模型配置从 `.env` 读取（`LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` / `LLM_TEMPERATURE` / `LLM_TIMEOUT`）；
`.env` 只保留在本地并被 gitignore，未配置 key 时语义先验自动降级为中性分。

## 数值幻觉实验（量化「不查表」的代价）

`experiments/hallucination.py` 量化「营养数值只来自数据表」这一设计到底挡住了多少误差：
从有真值的 (菜品 × 营养素) 单元格里按固定种子分层抽 N 条（默认 100，覆盖能量/蛋白/钠/钙/铁/纤维），
对同一条样本比较三种条件——**A 纯模型**（只给菜名与份数，直接问每人份含量）、
**B 检索增强**（再给每人份配料与克数，但不给任何营养数值）、**C 表内查询**（直接取真值，零误差下界）。
指标含解析成功/失败、拒绝/区间/答非所问比例、相对误差中位数与 P90/最大、±5%/±10%/±30% 内比例、
严重错误（>50%）比例、系统性偏差方向，并按营养素分组；结果写 `results/hallucination.csv`（逐条）
与 `results/hallucination_report.txt`（汇总表 + 复现命令 + 单次成本）。

```bash
python experiments/hallucination.py                        # 默认 N=100、seed=20261218
python experiments/hallucination.py --n 30 --seed 7        # 小样本
python experiments/hallucination.py --dump-prompts         # 只看提示词，不调用模型
python experiments/hallucination.py --refresh              # 忽略缓存强制重跑
```

结果按「提示词内容哈希 + 模型 + 温度 + 条件 + 菜品 + 营养素」缓存在 `.cache/hallucination.json`，
重复运行不再付费（报告会区分「本次新调用」与「缓存命中」）；成本按 `.env` 的
`LLM_PRICE_INPUT_PER_M` / `LLM_PRICE_OUTPUT_PER_M`（元/百万 token，默认 2.0 / 8.0）估算。

## 实验产物（results/）

| 文件 | 说明 |
| --- | --- |
| `baseline_llm.csv` | 纯大模型基线逐日指标（当前 `is_placeholder=0`，为 DeepSeek 真实生成；无 key 时自动退回占位基线并在 `note` 标注） |
| `mcts_week.csv` / `mcts_week_no_llm.csv` | MCTS 开启 / 关闭语义先验的逐日结果 |
| `ga_week.csv` / `ga_week_no_llm.csv` | GA 开启 / 关闭语义先验的逐日结果 |
| `llm_ablation.txt` | 上述四种组合的并排对比、逐项差异与菜单差异，附复现命令 |
| `calibration_demo.txt` | 5 条反馈校准前后的一周菜单差异（`python src/search/calibrate.py --demo`） |
| `hallucination.csv` / `hallucination_report.txt` | 数值幻觉实验逐条结果与汇总表（A 纯模型 / B 检索增强 / C 表内查询） |
| `app_report.txt` | 系统层自测记录：/health、三类画像的 /plan、/explain、统一错误结构、首页元素与零外链（本地输出，不入库，可用下方命令一键复现） |

`results/ga_report.txt`（GA 三方对比报告）是本地运行输出，不入库。

系统层自测可一键重放，报告里每个数字都取自当次 HTTP 响应：

```bash
uvicorn src.app.main:app --port 8011          # 另开一个终端
python experiments/app_selftest.py --base http://127.0.0.1:8011 --out results/app_report.txt
```

## 开发环境

- Python 3.10（conda 环境 `diet-planner`）
- IDE：PyCharm
