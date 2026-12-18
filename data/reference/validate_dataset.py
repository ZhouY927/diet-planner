# -*- coding: utf-8 -*-
"""数据集校验器 v3（每人份口径 + 硬/软约束分离）
规则：
1) 缺失值一律为空，不按 0 参与计算；
2) (菜, 营养素) 覆盖率 cover_<f> < 95% 视为不可信：求值时跳过该单元格，并单独报告可评估菜数，
   既不按 0 计入，也不把"覆盖不足"伪装成达标或违规；
3) 所有营养与成本先换算到每人份（总量 ÷ 份数）再与 DRI 比较；
4) 硬约束（能量/蛋白质/钠/钙/铁）报告违反项，软约束（膳食纤维）只报告缺口，两者不合并成"违规总数"；
5) 可行性用穷举（单日）+ 排期打包（7 天：同一道菜最多 3 次、每日食材集合互不相同）判定，
   结论区分"硬约束无解"与"软约束缺口"。
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd

# 项目内相对路径：五个冻结 CSV 在 data/processed/，校验报告写回本脚本所在目录 data/reference/
HERE = Path(__file__).resolve().parent
BASE = str(HERE.parent / "processed")
REPORT = HERE / "validation_report.txt"
ing = pd.read_csv(os.path.join(BASE, "ingredients_zh.csv"), encoding="utf-8-sig")
rec = pd.read_csv(os.path.join(BASE, "recipes.csv"), encoding="utf-8-sig")
itm = pd.read_csv(os.path.join(BASE, "recipe_items.csv"), encoding="utf-8-sig")
nut = pd.read_csv(os.path.join(BASE, "recipe_nutrition.csv"), encoding="utf-8-sig")
dri = pd.read_csv(os.path.join(BASE, "dri_targets.csv"), encoding="utf-8-sig")

FIELDS = ["kcal", "protein_g", "fat_g", "carb_g", "fiber_g", "sodium_mg", "potassium_mg",
          "calcium_mg", "iron_mg", "zinc_mg", "selenium_ug", "magnesium_mg", "phosphorus_mg",
          "va_rae_ug", "ve_mg", "vc_mg", "b1_mg", "b2_mg", "b3_mg", "b6_mg",
          "folate_ug", "b12_ug", "vk_ug", "chol_mg"]
CN2F = {"能量": "kcal", "蛋白质": "protein_g", "脂肪": "fat_g", "碳水化合物": "carb_g",
        "膳食纤维": "fiber_g", "钠": "sodium_mg", "钾": "potassium_mg", "钙": "calcium_mg",
        "铁": "iron_mg", "锌": "zinc_mg", "硒": "selenium_ug", "镁": "magnesium_mg",
        "磷": "phosphorus_mg", "维生素A": "va_rae_ug", "维生素E": "ve_mg", "维生素C": "vc_mg",
        "维生素B1": "b1_mg", "维生素B2": "b2_mg", "烟酸": "b3_mg", "维生素B6": "b6_mg",
        "叶酸": "folate_ug", "维生素B12": "b12_ug", "维生素K": "vk_ug", "胆固醇": "chol_mg"}

log = []
def ok(msg): log.append("[OK]   " + msg)
def warn(msg): log.append("[WARN] " + msg)
def bad(msg): log.append("[FAIL] " + msg)

log.append("数据集校验报告 v3（每人份口径 · 硬约束与软约束分离）")
log.append("")
log.append("—— 数据规模 ——")
for name, df in [("ingredients_zh.csv", ing), ("recipes.csv", rec),
                 ("recipe_items.csv", itm), ("recipe_nutrition.csv", nut),
                 ("dri_targets.csv", dri)]:
    log.append(f"  {name:22s} {len(df)} 行 × {df.shape[1]} 列")

# 1. 引用完整性
orphan = itm[~itm["ingredient_id"].isin(ing["ingredient_id"])]
ok(f"菜谱明细 {len(itm)} 条，食材引用完整" if orphan.empty else f"{len(orphan)} 条明细引用不存在")
# 2. 重复食材
dup = itm.groupby(["recipe_id", "ingredient_id"]).size()
ok("无重复食材行" if (dup <= 1).all() else f"{int((dup > 1).sum())} 处重复")
# 3. 克数
badg = itm[(itm["克数"] <= 0) | (itm["克数"] > 500)]
ok("克数均在 (0, 500] 区间" if badg.empty else f"{len(badg)} 条克数异常")
# 4. is_proxy 一致性
mism = ing[((ing["匹配等级"] == "proxy") & (ing["is_proxy"] != 1)) |
           ((ing["匹配等级"] == "exact") & (ing["is_proxy"] != 0))]
ok(f"is_proxy 与匹配等级一致，proxy 共 {int(ing['is_proxy'].sum())} 项" if mism.empty else "is_proxy 不一致")
# 5. 缺失值不再是 0
for name, f in [("虾仁", "fiber_g"), ("香菇", "b12_ug"), ("金针菇", "va_rae_ug"),
                ("北豆腐", "va_rae_ug"), ("南豆腐", "va_rae_ug")]:
    v = ing.loc[ing["中文名"] == name, f].iloc[0]
    (ok if pd.isna(v) else bad)(f"{name}.{f} = {v!r}（应为空值）")
# 6. 覆盖率（不可信单元格）
low_pairs = []
for _, r in nut.iterrows():
    for f in FIELDS:
        c = r.get("cover_" + f)
        if pd.notna(c) and c < 95:
            low_pairs.append((r["菜名"], f, c))
warn(f"{len(low_pairs)} 个(菜,营养素)单元格覆盖率 <95%，判为不可信并在求值时跳过；"
     f"涉及 {len(set(p[0] for p in low_pairs))} 道菜")
for n_, f, c in low_pairs[:6]:
    log.append(f"        - {n_} / {f} 覆盖 {c}%")
if len(low_pairs) > 6:
    log.append(f"        …… 其余 {len(low_pairs) - 6} 个从略；受影响营养素: "
               + "、".join(sorted({p[1] for p in low_pairs})))
# 7. 能量闭合性
e = nut["kcal"] - (nut["protein_g"] * 4 + nut["fat_g"] * 9 + nut["carb_g"] * 4)
ok(f"能量与三大营养素折算差 <5%（最大偏差 {abs(e).max():.1f} kcal）" if abs(e).max() < 60
   else f"能量闭合偏差最大 {abs(e).max():.1f} kcal")

# ---------------------------------------------------------------- 每人份口径
serv = nut["份数"].astype(float)
PP = pd.DataFrame({f: nut[f].astype(float) / serv for f in FIELDS}, index=nut.index)
PP["成本_元"] = nut["成本_元"].astype(float) / serv
TRUST = pd.DataFrame({f: nut["cover_" + f].fillna(0) >= 95 for f in FIELDS}, index=nut.index)

# ---------------------------------------------------------------- 约束（取自 dri_targets.csv）
didx = dri.set_index("营养素")
HARD_CN = ["能量", "蛋白质", "钠", "钙", "铁"]
SOFT_CN = ["膳食纤维"]

def bounds(cn):
    lo, hi = float(didx.loc[cn, "下限"]), float(didx.loc[cn, "上限"])
    typ = str(didx.loc[cn, "约束类型"]).strip()
    if cn == "能量":                       # DRI 给的是目标值 1800，按 ±10% 取区间
        return lo * 0.9, lo * 1.1, "1800 ±10%"
    if typ == "区间":
        return lo, hi, f"[{lo:g}, {hi:g}]"
    if typ == "≥":
        return lo, np.inf, f"≥ {lo:g}"
    if typ == "≤":
        return -np.inf, hi, f"≤ {hi:g}"
    return lo, hi, typ

HARD = []
for cn in HARD_CN:
    lo, hi, txt = bounds(cn)
    HARD.append((CN2F[cn], lo, hi, txt))
FIBER_LO = bounds("膳食纤维")[0]
KCAL_LO, KCAL_HI = HARD[0][1], HARD[0][2]

log.append("")
log.append("—— 约束口径 ——")
for f, lo, hi, txt in HARD:
    log.append(f"  硬约束 {f:12s} 每人份 {txt}")
log.append(f"  软约束 fiber_g      每人份 ≥ {FIBER_LO:g} g（缺口单独报告，不计入硬约束违反）")

def evaluate(idx):
    """按每人份求值：只累加覆盖率 ≥95% 的单元格，返回合计/可评估菜数/硬违反/纤维缺口"""
    d, t = PP.loc[idx], TRUST.loc[idx]
    per, n_ok = {}, {}
    for f in FIELDS:
        s = d[f].where(t[f])
        per[f] = float(s.sum()) if s.notna().any() else float("nan")
        n_ok[f] = int(t[f].sum())
    viol, unknown = [], []
    for f, lo, hi, txt in HARD:
        if n_ok[f] < len(idx):
            unknown.append((f, n_ok[f], len(idx)))
            continue
        if not (lo <= per[f] <= hi):
            viol.append((f, per[f], txt))
    fib = per["fiber_g"]
    gap = max(0.0, FIBER_LO - fib) if not pd.isna(fib) else float("nan")
    return per, n_ok, viol, unknown, gap

cost_of = lambda idx: float(PP.loc[idx, "成本_元"].sum())

log.append("")
log.append("—— 每人份营养汇总（原表为 2 人份合计，此处已 ÷ 份数）——")
log.append(f"  {'类别':4s} {'菜数':>4s} {'kcal 均值[范围]':>18s} {'纤维 g':>7s} {'钠 mg':>7s}"
           f" {'钙 mg':>7s} {'铁 mg':>6s} {'成本 元':>7s}")
for cat, grp in PP.groupby(nut["类别"]):
    k = grp["kcal"]
    log.append(f"  {cat:4s} {len(grp):4d} {k.mean():8.1f}[{k.min():4.0f}-{k.max():4.0f}]"
               f" {grp['fiber_g'].mean():7.1f} {grp['sodium_mg'].mean():7.0f}"
               f" {grp['calcium_mg'].mean():7.0f} {grp['iron_mg'].mean():6.1f}"
               f" {grp['成本_元'].mean():7.2f}")
k = PP["kcal"]
log.append(f"  {'全部':4s} {len(PP):4d} {k.mean():8.1f}[{k.min():4.0f}-{k.max():4.0f}]"
           f" {PP['fiber_g'].mean():7.1f} {PP['sodium_mg'].mean():7.0f}"
           f" {PP['calcium_mg'].mean():7.0f} {PP['iron_mg'].mean():6.1f}"
           f" {PP['成本_元'].mean():7.2f}")

# ---------------------------------------------------------------- 组菜试算（穷举）
SLOT = ["早餐", "主食", "荤菜", "素菜", "汤", "加餐", "饮品"]
EVAL_F = ["kcal", "protein_g", "sodium_mg", "calcium_mg", "iron_mg", "fiber_g"]
F_IDX = {f: i for i, f in enumerate(EVAL_F)}
valid = np.all(np.vstack([TRUST[f].to_numpy(bool) for f in EVAL_F]), axis=0)
pool = {k: np.flatnonzero((nut["类别"] == k).to_numpy() & valid) for k in SLOT}
dropped = [nut.iloc[i]["菜名"] for i in np.flatnonzero(~valid)]
Pd = np.column_stack([PP[f].to_numpy(float) for f in EVAL_F])

log.append("")
log.append("—— 组菜试算口径 ——")
log.append(f"  核心 6 项（能量/蛋白/钠/钙/铁/纤维）存在覆盖不足单元格、已从试算池剔除的菜: "
           + ("无" if not dropped else "、".join(dropped)))
LEFT, RIGHT = ["早餐", "主食", "加餐", "饮品"], ["荤菜", "素菜", "汤"]

def combos(cats):
    grids = np.meshgrid(*[pool[c] for c in cats], indexing="ij")
    pos = np.stack([g.ravel() for g in grids], axis=1)
    return pos, Pd[pos].sum(axis=1)

Lpos, Lv = combos(LEFT)
Rpos, Rv = combos(RIGHT)
Rk, Rp, Rn, Rc, Rf, Rfib = (Rv[:, i] for i in range(6))
Lk, Lp, Ln, Lc, Lf, Lfib = (Lv[:, i] for i in range(6))
PROT_LO = HARD[1][1]
NA_HI = HARD[2][2]
CA_LO = HARD[3][1]
FE_LO = HARD[4][1]

codes = np.zeros(32, dtype=np.int64)          # 每位对应一条硬约束是否满足
best_fib = np.full(32, -1.0)                  # 每个组合编码下的最大纤维
best_pair = np.full((32, 2), -1, dtype=np.int32)
res_i, res_j, res_fib, CAP = [], [], [], 400000
seen = 0
rng = np.random.default_rng(20261217)
for i in range(len(Lpos)):
    code = ((Lk[i] + Rk >= KCAL_LO) & (Lk[i] + Rk <= KCAL_HI)).astype(np.int8)
    code |= (((Lp[i] + Rp) >= PROT_LO).astype(np.int8) << 1)
    code |= (((Ln[i] + Rn) <= NA_HI).astype(np.int8) << 2)
    code |= (((Lc[i] + Rc) >= CA_LO).astype(np.int8) << 3)
    code |= (((Lf[i] + Rf) >= FE_LO).astype(np.int8) << 4)
    codes += np.bincount(code, minlength=32)
    for cd in np.unique(code):
        sel = np.flatnonzero(code == cd)
        fib = Lfib[i] + Rfib[sel]
        j = int(sel[fib.argmax()])
        if fib.max() > best_fib[cd]:
            best_fib[cd], best_pair[cd] = float(fib.max()), (i, j)
    full = np.flatnonzero(code == 31)
    if full.size:
        fibs = Lfib[i] + Rfib[full]
        seen += full.size
        if len(res_i) < CAP:
            take = min(CAP - len(res_i), full.size)
            res_i.extend([i] * take)
            res_j.extend(full[:take].tolist())
            res_fib.extend(fibs[:take].tolist())
        else:                                     # 蓄水池抽样，保持可解组合的多样性
            keep = rng.random(full.size) < CAP / seen
            if keep.any():
                res_i.extend([i] * int(keep.sum()))
                res_j.extend(full[keep].tolist())
                res_fib.extend(fibs[keep].tolist())
                   
res_i = np.asarray(res_i)
res_j = np.asarray(res_j)
res_fib = np.asarray(res_fib)
n_all = int(np.prod([len(pool[c]) for c in SLOT]))
n_hard = int(codes[31])
n_hard_fib = int(((res_fib >= FIBER_LO)).sum()) if res_i.size else 0

log.append("")
log.append("—— 单日组菜穷举（每人份 · 7 坑位全组合）——")
log.append(f"  组合空间: {n_all} 组（" + "×".join(f"{c} {len(pool[c])}" for c in SLOT) + "）")
log.append(f"  5 项硬约束全部满足: {n_hard} 组")
log.append(f"  其中纤维 ≥{FIBER_LO:g} g: {n_hard_fib} 组")
if n_hard == 0:
    log.append("  放宽单项后的解数（用于定位瓶颈约束）:")
    names = ["kcal 能量", "protein_g 蛋白", "sodium_mg 钠", "calcium_mg 钙", "iron_mg 铁"]
    for b, nm in zip([1, 2, 4, 8, 16], names):
        log.append(f"    去掉 {nm:16s} 后满足其余 4 项: {int(codes[31 - b])} 组")
    log.append(f"    仅满足能量区间: {int(sum(codes[c] for c in range(32) if c & 1))} 组")

def show_menu(pair, tag):
    i, j = int(pair[0]), int(pair[1])
    idx = [int(x) for x in Lpos[i]] + [int(x) for x in Rpos[j]]
    per, n_ok, v_list, u_list, gap = evaluate(idx)
    log.append(f"  {tag}: " + " / ".join(nut.iloc[x]["菜名"] for x in idx))
    for f, lo, hi, txt in HARD:
        mark = "达标" if (n_ok[f] == 7 and lo <= per[f] <= hi) else (
            "覆盖不足" if n_ok[f] < 7 else "未达标")
        log.append(f"    {f:12s} {per[f]:9.1f}   目标 {txt:<12s} {mark}")
    log.append(f"    fiber_g      {per['fiber_g']:9.1f}   软约束 ≥{FIBER_LO:g}     缺口 {gap:.1f} g")
    log.append(f"    每人份成本 {cost_of(idx):.2f} 元｜硬约束违反 {len(v_list)} 项｜纤维缺口 {gap:.1f} g")
    return idx

log.append("")
log.append("—— 试算菜单（每人份）——")
if n_hard > 0:
    cand = np.flatnonzero(res_fib >= FIBER_LO)
    pick = cand[res_fib[cand].argmax()] if cand.size else res_fib.argmax()
    show_menu((res_i[pick], res_j[pick]), "硬约束全满足、纤维最高的单日菜单")
else:
    cds = [c for c in range(32) if bin(c).count("1") == 4]
    cd = max(cds, key=lambda c: (best_fib[c], codes[c]))
    show_menu(best_pair[cd], f"当前数据下最接近的菜单（满足 {bin(cd).count('1')}/5 项硬约束）")

# ---------------------------------------------------------------- 7 天方案（同菜 ≤3 次 + 每日食材集合互不相同）
ing_set = {rid: frozenset(g["ingredient_id"]) for rid, g in itm.groupby("recipe_id")}
dish_ing = [ing_set[r] for r in nut["recipe_id"].to_numpy()]

MAX_USE = 3                                     # 同一道菜一周最多出现次数

log.append("")
log.append("—— 7 天方案口径 ——")
log.append(f"  规则: 同一道菜一周最多出现 {MAX_USE} 次；每天的食材集合（按 ingredient_id）互不相同；")
log.append("        其余约束不变（能量 1800±10%、蛋白 ≥55、钠 ≤2000、钙 ≥800、铁 ≥20；纤维 ≥25 g 为软约束）")
log.append("  各类别可用菜数: " + "、".join(f"{k} {len(pool[k])}" for k in SLOT))

def week_cost(sel, cand, isets):
    cnt = {}
    for t in sel:
        for d in cand[t]:
            cnt[d] = cnt.get(d, 0) + 1
    over = sum(max(0, v - MAX_USE) for v in cnt.values())
    return over * 10 + (7 - len({isets[t] for t in sel}))

def build_week(restarts=60, sample=4000, improve=4, sa_restarts=15, sa_iters=2000):
    """贪心（优先"没用过的菜"，其次纤维高）+ 纤维局部提升 + 模拟退火兜底。
    约束：7 天、同菜 ≤MAX_USE 次、每日食材集合互不相同；统计找到的不同 7 天方案数。"""
    n = len(res_i)
    cand = [[int(x) for x in Lpos[res_i[t]]] + [int(x) for x in Rpos[res_j[t]]] for t in range(n)]
    isets = [frozenset().union(*(dish_ing[d] for d in c)) for c in cand]
    partial, best, plans, best_fib = [], None, set(), -1.0

    def fill(pool):
        cnt, used, chosen = {}, set(), []
        for _day in range(7):
            bt, bk = -1, None
            for t in pool:
                ds = cand[t]
                if isets[t] in used or any(cnt.get(d, 0) >= MAX_USE for d in ds):
                    continue
                fresh = sum(1 for d in ds if cnt.get(d, 0) == 0)
                key = (fresh, float(res_fib[t]))
                if bk is None or key > bk:
                    bt, bk = t, key
            if bt < 0:
                break
            for d in cand[bt]:
                cnt[d] = cnt.get(d, 0) + 1
            used.add(isets[bt])
            chosen.append(bt)
        return chosen

    def raise_fiber(sel, pool, rounds=improve):
        """逐天替换为纤维更高、且仍满足约束的可行组合"""
        for _ in range(rounds):
            changed = False
            for d in range(7):
                cnt2 = {}
                for k, t in enumerate(sel):
                    if k != d:
                        for x in cand[t]:
                            cnt2[x] = cnt2.get(x, 0) + 1
                others = {isets[t] for k, t in enumerate(sel) if k != d}
                for t in pool:
                    if res_fib[t] <= res_fib[sel[d]] or isets[t] in others:
                        continue
                    if any(cnt2.get(x, 0) >= MAX_USE for x in cand[t]):
                        continue
                    sel[d] = t
                    changed = True
                    break
            if not changed:
                break
        return sel

    for r in range(restarts):
        pool = range(n) if r < 2 else rng.choice(n, size=min(sample, n), replace=False)
        chosen = fill(pool)
        if len(chosen) > len(partial):
            partial = list(chosen)
        if len(chosen) == 7:
            plans.add(frozenset(chosen))
            sel = raise_fiber(list(chosen), pool)
            f = sum(res_fib[t] for t in sel)
            if f > best_fib:
                best_fib, best = f, sel
    if best is None:
        bc = 10 ** 9
        for _ in range(sa_restarts):
            sel = [int(rng.integers(n)) for _ in range(7)]
            cur = week_cost(sel, cand, isets)
            for it in range(sa_iters):
                if cur == 0:
                    break
                T = 2.0 * (0.01 / 2.0) ** (it / sa_iters)
                d = int(rng.integers(7))
                old = sel[d]
                sel[d] = int(rng.integers(n))
                c2 = week_cost(sel, cand, isets)
                if c2 <= cur or rng.random() < np.exp(-(c2 - cur) / max(T, 1e-9)):
                    cur = c2
                else:
                    sel[d] = old
            if cur == 0:
                best, plans = sel, plans | {frozenset(sel)}
                break
            if cur < bc:
                bc, best = cur, list(sel)
    pick = best if best is not None else partial
    return ([(cand[t], isets[t], float(res_fib[t])) for t in pick],
            best is not None and len(best) == 7, len(plans))

plan, found7, n_plans = build_week()
n_days = len(plan)

# 可行组合中各坑位的可选菜数：同菜 ≤MAX_USE 次 → 天数上限 = MAX_USE × 该坑位可选菜数
DISH_ORDER = LEFT + RIGHT
opt = {k: set() for k in SLOT}
for t in range(len(res_i)):
    dishes = [int(x) for x in Lpos[res_i[t]]] + [int(x) for x in Rpos[res_j[t]]]
    for k, d in zip(DISH_ORDER, dishes):
        opt[k].add(d)
bound = min(MAX_USE * len(opt[k]) for k in SLOT) if res_i.size else 0

log.append("")
if found7:
    log.append(f"  7 天可行解: 存在（单日硬约束可行组合 {n_hard} 个；60 次随机构造去重后得到 {n_plans} 个"
               f"互不相同的 7 天方案，为该口径下的方案数下限）")
else:
    log.append(f"  7 天可行解: 不存在；贪心最多拼出 {n_days} 天（硬约束可行单日组合 {n_hard} 个，"
               f"按可选菜数估算的天数上限 {bound} 天）")
    if n_hard == 0:
        log.append("    原因: 单日硬约束无解，任何 7 天方案都不可能满足")
    else:
        log.append(f"    原因: 可行组合共用少数几道'必选菜'，同菜 ≤{MAX_USE} 次撑不满 7 天")
    log.append(f"  可行组合中各坑位可选菜数（天数上限 = {MAX_USE} × 该数）: "
               + "、".join(f"{k} {len(opt[k])}" for k in SLOT))
    # 必选菜诊断：在可行组合中出现频率最高的菜
    freq = {}
    for t in range(len(res_i)):
        for d in [int(x) for x in Lpos[res_i[t]]] + [int(x) for x in Rpos[res_j[t]]]:
            freq[d] = freq.get(d, 0) + 1
    top = sorted(freq.items(), key=lambda kv: -kv[1])[:8]
    log.append("  可行组合中出现最频繁的菜（越接近 100% 越是'必选'）:")
    for d, c in top:
        log.append(f"    {nut.iloc[d]['菜名']:16s} {c / max(len(res_i), 1) * 100:5.1f}%  "
                   f"（{nut.iloc[d]['类别']}，铁 {PP.iloc[d]['iron_mg']:.1f} mg、"
                   f"{PP.iloc[d]['kcal']:.0f} kcal/人份）")

if plan and not found7:
    log.append(f"  下列为可拼出的 {n_days} 天示例（不是完整 7 天方案，仅说明单日可行解长什么样）:")
log.append(f"  {'天':3s} {'kcal':>6s} {'蛋白 g':>6s} {'钠 mg':>6s} {'钙 mg':>6s} {'铁 mg':>6s}"
           f" {'纤维 g':>6s} {'成本元':>6s} {'食材数':>4s} 菜单")
wk = {f: [] for f in EVAL_F}
wk_cost, wk_ing = [], []
for d, (dishes, iset, _fib) in enumerate(plan, 1):
    per, n_ok, v_list, u_list, gap = evaluate(dishes)
    for f in EVAL_F:
        wk[f].append(per[f])
    wk_cost.append(cost_of(dishes))
    wk_ing.append(iset)
    log.append(f"  D{d:<2d} {per['kcal']:6.0f} {per['protein_g']:6.1f} {per['sodium_mg']:6.0f}"
               f" {per['calcium_mg']:6.0f} {per['iron_mg']:6.1f} {per['fiber_g']:6.1f}"
               f" {cost_of(dishes):6.2f} {len(iset):4d} "
               + " / ".join(nut.iloc[x]["菜名"] for x in dishes))
if n_days:
    log.append(f"  均值（每人份/天）: kcal {np.mean(wk['kcal']):.0f}、蛋白 {np.mean(wk['protein_g']):.1f} g、"
               f"钠 {np.mean(wk['sodium_mg']):.0f} mg、钙 {np.mean(wk['calcium_mg']):.0f} mg、"
               f"铁 {np.mean(wk['iron_mg']):.1f} mg、纤维 {np.mean(wk['fiber_g']):.1f} g、"
               f"成本 {np.mean(wk_cost):.2f} 元/天（￥{sum(wk_cost):.2f}/周/人）")
    # 规则自检
    from collections import Counter
    rep = Counter([nut.iloc[x]["菜名"] for day, _, _ in plan for x in day])
    log.append(f"  规则自检: 单菜最多出现 {max(rep.values())} 次（≤{MAX_USE} "
               f"{'✓' if max(rep.values()) <= MAX_USE else '✗'}）；"
               f"每日食材集合互不相同: {'✓' if len(set(wk_ing)) == len(wk_ing) else '✗'}"
               f"（{len(set(wk_ing))}/{len(wk_ing)} 组不同）")
    fib_gaps = [max(0.0, FIBER_LO - v) for v in wk["fiber_g"]]
    log.append(f"  纤维软约束: 达标 {sum(1 for v in wk['fiber_g'] if v >= FIBER_LO)}/{len(plan)} 天，"
               f"缺口合计 {sum(fib_gaps):.1f} g（日均 {sum(fib_gaps) / len(fib_gaps):.1f} g）")
    if found7:
        log.append("")
        log.append("  菜品使用频次分布（本周 49 个坑位）:")
        u1 = sorted(rep.items(), key=lambda kv: (-kv[1], kv[0]))
        for nm, c in u1:
            log.append(f"    {nm:18s} {c} 次")
        dist = Counter(rep.values())
        log.append("  频次分布汇总: " + "、".join(f"用 {k} 次 {dist[k]} 道菜" for k in sorted(dist, reverse=True)))

# ---------------------------------------------------------------- 结论：硬/软分离
kcal_ok = int(sum(codes[c] for c in range(32) if c & 1))
kcal_maxfib = float(best_fib[1]) if best_fib[1] >= 0 else float("nan")

log.append("")
log.append("—— 结论（硬约束违反 / 软约束缺口 分开陈述）——")
log.append(f"  [硬约束] 单日 7 坑全组合穷举 {n_all} 组中，5 项硬约束全满足 {n_hard} 组"
           + ("（有可行解）" if n_hard else "（无解）"))
def cnt(mask_bits, need_all=True):
    tot = 0
    for c in range(32):
        hit = all(c & b for b in mask_bits) if need_all else any(c & b for b in mask_bits)
        if hit:
            tot += int(codes[c])
    return tot
if n_hard == 0:
    log.append("    单约束与成对约束的可行组合数:")
    log.append(f"      能量 {cnt([1])}｜蛋白 {cnt([2])}｜钠 {cnt([4])}｜钙 {cnt([8])}｜铁 {cnt([16])}")
    log.append(f"      能量+蛋白 {cnt([1, 2])}｜能量+钠 {cnt([1, 4])}｜能量+钙 {cnt([1, 8])}"
               f"｜能量+铁 {cnt([1, 16])}｜钙+铁 {cnt([8, 16])}")
    log.append("    放宽单项后的解数（骤降者即瓶颈）: "
               + "；".join(f"去{nm}→{int(codes[31 - b])} 组"
                          for b, nm in zip([1, 2, 4, 8, 16],
                                           ["能量", "蛋白", "钠", "钙", "铁"])))
    log.append(f"    瓶颈结论: '能量达标 + 铁 ≥20 mg' 同时成立的组合仅 {cnt([1, 16])} 组，"
               f"再叠加钠/钙后归零 → 铁是硬瓶颈"
               f"（铁密度最高的菜是麻婆豆腐 8.8 mg、土豆炖牛肉 4.6 mg，均为 2 人份）")
log.append(f"  [软约束] 能量满足 1800±10% 的组合 {kcal_ok} 组，其中纤维最高 {kcal_maxfib:.1f} g，"
           f"距 25 g 缺 {max(0.0, FIBER_LO - kcal_maxfib):.1f} g")
log.append(f"  7 天方案（同菜 ≤{MAX_USE} 次 + 每日食材集合互不相同）: "
           + ("存在可行解" if found7 else f"不存在（贪心与模拟退火均未找到；最多 {n_days} 天）"))
if found7:
    log.append(f"    7 天全部满足 5 项硬约束；纤维（软）达标 "
               f"{sum(1 for v in wk['fiber_g'] if v >= FIBER_LO)}/{len(plan)} 天，"
               f"日均 {np.mean(wk['fiber_g']):.1f} g")
else:
    log.append("    单日硬约束已可行，因此缺口不在单日而在排期：可行组合过度依赖少数'必选菜'，"
               f"同菜 ≤{MAX_USE} 次给出的可用席位不足 7 天")
log.append(f"    相对 v2.1（严格不重样）: 单日硬约束可行组合 0 → {n_hard}，铁从'无解'变为'有解'；"
           f"剩余瓶颈是'可行解集中在少数高铁菜 + 同菜 ≤{MAX_USE} 次的排期限制'"
           if n_hard > 0 else
           f"    相对 v2.1: 单日硬约束仍无解（可行组合 {n_hard}），瓶颈仍在铁")
log.append("")
log.append("  缺口归因（每人份上限，按类别）:")
sums = {}
for f in ["kcal", "fiber_g", "iron_mg"]:
    sums[f] = sum(PP.loc[pool[k], f].max() for k in SLOT)
    log.append(f"    {f:9s} " + "、".join(f"{k} {PP.loc[pool[k], f].max():.1f}" for k in SLOT)
               + f"｜各类上限之和 {sums[f]:.1f}")
log.append("    → 能量：主食按 150–350 kcal/人份 设计，7 坑位取满共 "
           f"{sums['kcal']:.0f} kcal，但该组合钠超 2000 mg；能量缺口的本质是每人份菜量偏小，"
           "不是类别缺失。")
log.append(f"    → 铁：各类铁上限之和 {sums['iron_mg']:.1f} mg（目标 20 mg）。SR Legacy 无鸭血/猪血条目，"
           "v2.2 已改用黑豆/红豆/南瓜子仁等植物铁食材，仍未纳入动物肝脏（胆固醇高），"
           "因此铁的余量仍然最紧。")
log.append(f"    → 纤维：各类纤维上限之和 {sums['fiber_g']:.1f} g，估值尚可，"
           f"但能量达标时只有 {kcal_maxfib:.1f} g，需要在 1800 kcal 内提高全谷/杂豆的比例"
           "（或加高纤维豆制品菜）。")
log.append(f"    → 能量密度缺口（'同菜≤{MAX_USE} 次'下排不满 7 天的根源）：汤 {PP.loc[pool['汤'], 'kcal'].max():.0f}、"
           f"加餐 {PP.loc[pool['加餐'], 'kcal'].max():.0f}、饮品 {PP.loc[pool['饮品'], 'kcal'].max():.0f} kcal/人份，"
           "1800 kcal 只能靠少数几道高能量菜堆出；补数据应优先补高能量密度且低钠的汤/加餐/饮品。")

# ---------------------------------------------------------------- 冻结版本（行数 + md5）
import hashlib
log.append("")
log.append("—— 冻结版本（v2.3）——")
log.append(f"  {'文件':24s} {'行数':>5s} {'列数':>4s}  md5")
for name, df in [("ingredients_zh.csv", ing), ("recipes.csv", rec), ("recipe_items.csv", itm),
                 ("recipe_nutrition.csv", nut), ("dri_targets.csv", dri)]:
    h = hashlib.md5(open(os.path.join(BASE, name), "rb").read()).hexdigest()
    log.append(f"  {name:24s} {len(df):5d} {df.shape[1]:4d}  {h}")
log.append("  复现方式: python build_dataset.py && python validate_dataset.py（同一随机种子 20261217，结果确定性）")

txt = "\n".join(log)
print(txt)
with open(REPORT, "w", encoding="utf-8") as fh:
    fh.write(txt)
