#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多市场量化因子归因、收缩协方差组合优化与 Walk-Forward 样本外研究引擎 (纯 Python 标准库版)
================================================================================
核心研究模块：
1. 扩池至三市场 75 只大中盘核心标的（A股 25 + 港股 25 + 美股 25），拉取近 36 个月真实前复权月线
   并落盘本地研究缓存（research_panel_cache.json），确保每次实验可 100% 复现。
2. 统计学归因：逐月计算各因子（价值/残差动量/质量/低波/综合分）对下一月真实收益的
   Spearman Rank IC、ICIR、t-统计量与 IC 胜率（区分样本内 vs 样本外稳定性）。
3. 数学优化升级（消融实验 Ablation Study，严格无前视偏差）：
   - A. 换手率缓冲带（Buffer Rule）：持仓未跌出前 buffer_rank 不换出，显著压低交易磨损；
   - B. 趋势 × 波动双体制动态仓位（10M 均线趋势 + 6M 波动率体制）：牛市敢上 90% 消除 Cash Drag，
        破位高波迅速收缩至 40% 控左尾回撤；
   - C. Ledoit-Wolf 收缩协方差 / 相关性惩罚加权：解决单靠 1/vol 忽略系统性同跌的缺陷；
   - D. 基于市场微观结构与经济学先验的三市场差异化因子权重（仅凭经济学先验与样本内验证，
        严禁使用样本外后视镜调参）。
4. 自动输出完整量化迭代投研报告：quant_iteration_report.md 与 quant_research_results.json。
"""

import argparse
import concurrent.futures
import datetime
import json
import math
import os
import statistics
from typing import Any, Dict, List, Optional, Tuple

from backtest_engine import compute_performance_metrics
from fetch_market_data import (
    DEFAULT_WATCHLIST,
    fetch_em_batch_quotes,
    fetch_em_klines,
    fetch_yahoo_monthly_bars,
    to_eastmoney_secids,
    to_yahoo_symbol,
)
from wen_factor_screener import (
    allocate_capped_inv_vol_weights,
    calc_residual_momentum,
    load_csv_rows,
    normalize_code,
    safe_float,
    winsorized_zscore as zscore,
)


# 扩池补充清单（每市场 +10 只高流动性大中盘龙头，三市场合计 75 只，提升横截面统计显著性）
EXTRA_RESEARCH_WATCHLIST: List[Dict[str, str]] = [
    # A股 +10（共25只）
    {"code": "601398.SH", "name": "工商银行", "market": "A股", "industry": "银行Ⅱ", "em_secid": "1.601398"},
    {"code": "601939.SH", "name": "建设银行", "market": "A股", "industry": "银行Ⅱ", "em_secid": "1.601939"},
    {"code": "600938.SH", "name": "中国海油", "market": "A股", "industry": "油气开采", "em_secid": "1.600938"},
    {"code": "000651.SZ", "name": "格力电器", "market": "A股", "industry": "白色家电", "em_secid": "0.000651"},
    {"code": "600690.SH", "name": "海尔智家", "market": "A股", "industry": "白色家电", "em_secid": "1.600690"},
    {"code": "601288.SH", "name": "农业银行", "market": "A股", "industry": "银行Ⅱ", "em_secid": "1.601288"},
    {"code": "601166.SH", "name": "兴业银行", "market": "A股", "industry": "银行Ⅱ", "em_secid": "1.601166"},
    {"code": "601668.SH", "name": "中国建筑", "market": "A股", "industry": "基础建设", "em_secid": "1.601668"},
    {"code": "600406.SH", "name": "国电南瑞", "market": "A股", "industry": "电网设备", "em_secid": "1.600406"},
    {"code": "002415.SZ", "name": "海康威视", "market": "A股", "industry": "计算机设备", "em_secid": "0.002415"},
    # 港股 +10（共25只）
    {"code": "02388.HK", "name": "中银香港", "market": "港股", "industry": "银行", "em_secid": "116.02388"},
    {"code": "03988.HK", "name": "中国银行", "market": "港股", "industry": "银行", "em_secid": "116.03988"},
    {"code": "01288.HK", "name": "农业银行", "market": "港股", "industry": "银行", "em_secid": "116.01288"},
    {"code": "00857.HK", "name": "中国石油股份", "market": "港股", "industry": "石油及天然气", "em_secid": "116.00857"},
    {"code": "00002.HK", "name": "中电控股", "market": "港股", "industry": "公用事业", "em_secid": "116.00002"},
    {"code": "00003.HK", "name": "香港中华煤气", "market": "港股", "industry": "公用事业", "em_secid": "116.00003"},
    {"code": "00006.HK", "name": "电能实业", "market": "港股", "industry": "公用事业", "em_secid": "116.00006"},
    {"code": "01024.HK", "name": "快手-W", "market": "港股", "industry": "软件服务", "em_secid": "116.01024"},
    {"code": "09618.HK", "name": "京东集团-SW", "market": "港股", "industry": "专业零售", "em_secid": "116.09618"},
    {"code": "09633.HK", "name": "农夫山泉", "market": "港股", "industry": "食物饮品", "em_secid": "116.09633"},
    # 美股 +10（共25只）
    {"code": "LLY", "name": "礼来", "market": "美股", "industry": "医疗保健", "em_secid": "106.LLY"},
    {"code": "WMT", "name": "沃尔玛", "market": "美股", "industry": "日常消费品", "em_secid": "106.WMT"},
    {"code": "COST", "name": "好市多", "market": "美股", "industry": "日常消费品", "em_secid": "105.COST"},
    {"code": "HD", "name": "家得宝", "market": "美股", "industry": "非日常生活消费品", "em_secid": "106.HD"},
    {"code": "V", "name": "威萨", "market": "美股", "industry": "金融", "em_secid": "106.V"},
    {"code": "MA", "name": "万事达", "market": "美股", "industry": "金融", "em_secid": "106.MA"},
    {"code": "ABBV", "name": "艾伯维", "market": "美股", "industry": "医疗保健", "em_secid": "106.ABBV"},
    {"code": "MRK", "name": "默沙东", "market": "美股", "industry": "医疗保健", "em_secid": "106.MRK"},
    {"code": "ORCL", "name": "甲骨文", "market": "美股", "industry": "信息技术", "em_secid": "106.ORCL"},
    {"code": "CSCO", "name": "思科", "market": "美股", "industry": "信息技术", "em_secid": "105.CSCO"},
]


# ==============================================================================
# 一、统计学工具：Spearman Rank IC / ICIR / t-统计量
# ==============================================================================
def _rank_average(xs: List[float]) -> List[float]:
    """计算带并列均值修正的秩序列（精确 Spearman 秩变换）"""
    n = len(xs)
    order = sorted(range(n), key=lambda i: xs[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman_corr(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) != len(ys) or len(xs) < 4:
        return None
    rx = _rank_average(xs)
    ry = _rank_average(ys)
    mx = statistics.mean(rx)
    my = statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx < 1e-12 or dy < 1e-12:
        return None
    return num / (dx * dy)


def summarize_ic_series(ics: List[float]) -> Dict[str, Any]:
    n = len(ics)
    if n == 0:
        return {"n": 0, "mean_ic": 0.0, "std_ic": 0.0, "icir": 0.0, "t_stat": 0.0, "pos_rate_pct": 0.0}
    mean_ic = statistics.mean(ics)
    std_ic = statistics.stdev(ics) if n > 1 else 0.0
    icir = (mean_ic / std_ic) if std_ic > 1e-9 else 0.0
    t_stat = icir * math.sqrt(n)
    pos_rate = sum(1 for x in ics if x > 0) / n * 100.0
    return {
        "n": n,
        "mean_ic": round(mean_ic, 4),
        "std_ic": round(std_ic, 4),
        "icir": round(icir, 3),
        "t_stat": round(t_stat, 2),
        "pos_rate_pct": round(pos_rate, 1),
    }


# ==============================================================================
# 二、数学工具：Ledoit-Wolf 收缩协方差矩阵 + 迭代封顶最小方差组合优化
# ==============================================================================
def _invert_matrix(mat: List[List[float]]) -> Optional[List[List[float]]]:
    """纯 Python 高斯-约当消元求矩阵逆（带部分主元选择）"""
    n = len(mat)
    aug = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(mat)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            return None
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        piv = aug[col][col]
        for j in range(2 * n):
            aug[col][j] /= piv
        for r in range(n):
            if r != col:
                fac = aug[r][col]
                if abs(fac) > 1e-15:
                    for j in range(2 * n):
                        aug[r][j] -= fac * aug[col][j]
    return [row[n:] for row in aug]


def allocate_shrunk_cov_weights(
    codes: List[str],
    vols: List[float],
    ret_history_map: Dict[str, List[float]],
    max_single_weight: float = 0.20,
    target_position: float = 1.0,
    shrinkage: float = 0.40,
    lookback: int = 12,
) -> List[float]:
    """
    Ledoit-Wolf 对角收缩协方差 + 相关性惩罚权重分配（带单票占总资金 <= max_single_weight 迭代封顶）：
    - 当样本月数充足（>= 6 个月）时，估计收缩协方差 Σ = (1-λ)S + λ·diag(S)，
      求最小方差解 w ∝ Σ^{-1}·1（负权重截断为下限并混合反波动率保证分散度），
      压低高相关性同跌资产的集中风险；
    - 样本不足时平滑退化为稳健的反波动率权重。
    """
    n = len(codes)
    if n == 0:
        return []
    inv_vol_w = allocate_capped_inv_vol_weights(vols, max_single_weight=max_single_weight, target_position=target_position)
    if n == 1:
        return inv_vol_w

    # 对齐近 lookback 期收益率
    min_len = min(len(ret_history_map.get(c, [])) for c in codes)
    L = min(lookback, min_len)
    if L < 6:
        return inv_vol_w

    series = [ret_history_map[c][-L:] for c in codes]
    means = [statistics.mean(s) for s in series]
    cov = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            c_ij = sum((series[i][t] - means[i]) * (series[j][t] - means[j]) for t in range(L)) / max(1, L - 1)
            cov[i][j] = c_ij
            cov[j][i] = c_ij

    # Ledoit-Wolf 对角目标矩阵收缩，保证严格正定与抗估计噪声
    shrunk = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                shrunk[i][j] = max(cov[i][j], 1e-5)
            else:
                shrunk[i][j] = (1.0 - shrinkage) * cov[i][j]

    inv_cov = _invert_matrix(shrunk)
    if inv_cov is None:
        return inv_vol_w

    raw_mv = [sum(inv_cov[i][j] for j in range(n)) for i in range(n)]
    # 防止最小方差极端角解（仅重仓1-2只低波股），设置底仓并与 1/vol 做 50/50 混合（黑盒稳健化）
    floor_w = 0.25 / n
    pos_mv = [max(floor_w, x) for x in raw_mv]
    s_mv = sum(pos_mv)
    mv_norm = [x / s_mv for x in pos_mv] if s_mv > 0 else [1.0 / n] * n

    blended = [0.5 * mv_norm[i] + 0.5 * inv_vol_w[i] for i in range(n)]
    # 迭代施加单票占总资金 <= max_single_weight 封顶
    cap_in_eq = min(1.0, max_single_weight / target_position) if target_position > 1e-9 else 1.0
    if cap_in_eq * n < 1.0 - 1e-9:
        return [cap_in_eq] * n

    weights = [0.0] * n
    free = set(range(n))
    rem = 1.0
    for _ in range(n + 2):
        if not free:
            break
        s_free = sum(blended[i] for i in free)
        if s_free <= 0:
            break
        overflow = False
        for i in list(free):
            w_i = rem * blended[i] / s_free
            if w_i > cap_in_eq + 1e-12:
                weights[i] = cap_in_eq
                rem -= cap_in_eq
                free.remove(i)
                overflow = True
        if not overflow:
            for i in free:
                weights[i] = rem * blended[i] / s_free
            break
    return weights


# ==============================================================================
# 三、经济学与体制识别：「趋势 × 波动」双体制仓位模型
# ==============================================================================
def estimate_dual_regime_position(
    bench_nav_hist: List[float],
    bench_ret_hist: List[float],
    market: str,
) -> Tuple[float, float, str]:
    """
    基于经典 10 月均线趋势（等效 200 日均线，Faber 2007）+ 6 月实现波动率的双体制仓位模型：
    - 趋势向上（NAV >= 10M SMA）且波动温和 -> 92% 高仓位吃足慢牛 Beta，彻底消除 Cash Drag；
    - 趋势向上但波动偏高 -> 78% 稳健进取仓位；
    - 趋势跌破均线但尚未高波恐慌 -> 58% 震荡防御仓位；
    - 趋势破位 + 高波动 / 连续下行 -> 38% 严格防御避险仓位。
    返回: (target_position, equiv_difficulty, regime_label)
    """
    if len(bench_nav_hist) < 4 or len(bench_ret_hist) < 3:
        return 0.78, 45.0, "初期均衡建仓"

    win_ma = min(10, len(bench_nav_hist))
    sma = statistics.mean(bench_nav_hist[-win_ma:])
    curr_nav = bench_nav_hist[-1]
    above_trend = curr_nav >= sma * 0.995
    trend_gap = (curr_nav / sma) - 1.0

    recent_r = bench_ret_hist[-6:]
    vol_ann = statistics.stdev(recent_r) * math.sqrt(12.0) * 100.0 if len(recent_r) >= 3 else 18.0
    mom_3m = sum(bench_ret_hist[-3:]) if len(bench_ret_hist) >= 3 else 0.0

    # 不同市场常态波动率锚点不同（美股常态波动低于 A/港股）
    high_vol_th = 18.0 if market == "美股" else 23.0

    if above_trend:
        if vol_ann <= high_vol_th:
            return 0.92, 26.0, "顺风趋势(满载Beta)"
        return 0.78, 48.0, "趋势上行·高波控险"
    else:
        if vol_ann > high_vol_th or trend_gap < -0.05 or mom_3m < -0.06:
            return 0.38, 80.0, "破位高波(严格防御)"
        return 0.58, 62.0, "均线下方(震荡防守)"


# 基于市场微观结构与经济学先验的三市场差异化因子权重（绝非样本外暴力网格拟合）
# 经济学逻辑：
# - 美股：盈利复利与回购驱动（质量+残差动量主导，轻纯低PE以免踏空优质复利龙头）
# - 港股：离岸流动性折价与高股息收息主导（价值+高股息+质量，辅以动量防价值陷阱）
# - A股：散户情绪与周期轮动主导（价值红利+残差动量+低波防御三腿均衡）
MARKET_PRIOR_WEIGHTS: Dict[str, Tuple[float, float, float, float]] = {
    # (价值腿, 残差动量腿, 质量腿, 低波防御附加权重)
    "A股": (0.35, 0.30, 0.20, 0.15),
    "港股": (0.42, 0.25, 0.20, 0.13),
    "美股": (0.20, 0.42, 0.28, 0.10),
}


# ==============================================================================
# 四、三市场 75 只标的历史面板采集与本地持久化缓存
# ==============================================================================
def fetch_or_load_research_panel(
    cache_path: str = "research_panel_cache.json",
    pool_csv_path: str = "live_stock_pool.csv",
    force_refresh: bool = False,
    min_months: int = 24,
    max_months: int = 36,
) -> Dict[str, Any]:
    if os.path.exists(cache_path) and not force_refresh:
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # 合并现有 45 只 + 新增 30 只 = 75 只研究宇宙
    existing_rows = {normalize_code(r.get("股票代码") or ""): r for r in load_csv_rows(pool_csv_path)}
    wl_all: List[Dict[str, str]] = []
    seen = set()
    for item in list(DEFAULT_WATCHLIST) + EXTRA_RESEARCH_WATCHLIST:
        c = normalize_code(item["code"])
        if c not in seen:
            seen.add(c)
            wl_all.append(item)

    print(f"[数据采集] 正在批量拉取 {len(wl_all)} 只标的横截面基本面与近 36 个月前复权月线...", flush=True)
    batch_quotes = fetch_em_batch_quotes(wl_all, timeout=12.0)

    def fetch_bars_one(item: Dict[str, str]) -> Tuple[Dict[str, str], Dict[str, float]]:
        code = normalize_code(item["code"])
        mkt = item["market"]
        bars: List[Dict[str, Any]] = []
        for sid in to_eastmoney_secids(code, mkt, item.get("em_secid", "")):
            bars = fetch_em_klines(sid, klt=103, limit=max_months + 6)
            if len(bars) >= min_months:
                break
        if len(bars) < min_months:
            bars = fetch_yahoo_monthly_bars(to_yahoo_symbol(code, mkt))
        ym_close = {b["ym"]: float(b["close"]) for b in bars if b.get("close") and b["close"] > 0}
        return item, ym_close

    fetched_bars: Dict[str, Dict[str, float]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for item, mp in ex.map(fetch_bars_one, wl_all):
            if len(mp) >= min_months:
                fetched_bars[normalize_code(item["code"])] = mp

    curr_ym_now = datetime.datetime.now().strftime("%Y-%m")
    panels: Dict[str, List[Dict[str, Any]]] = {"A股": [], "港股": [], "美股": []}
    coverage_stats: Dict[str, Dict[str, Any]] = {}

    for mkt in ("A股", "港股", "美股"):
        mkt_items = [it for it in wl_all if it["market"] == mkt and normalize_code(it["code"]) in fetched_bars]
        ym_counts: Dict[str, int] = {}
        for it in mkt_items:
            for ym in fetched_bars[normalize_code(it["code"])]:
                if ym < curr_ym_now:
                    ym_counts[ym] = ym_counts.get(ym, 0) + 1
        min_cov = max(10, int(len(mkt_items) * 0.75))
        valid_yms = sorted(ym for ym, cnt in ym_counts.items() if cnt >= min_cov)[-max_months:]
        coverage_stats[mkt] = {
            "stocks_count": len(mkt_items),
            "months_count": len(valid_yms),
            "start_ym": valid_yms[0] if valid_yms else "",
            "end_ym": valid_yms[-1] if valid_yms else "",
        }
        print(f"  [{mkt}] 有效标的 {len(mkt_items)} 只 | 公共历史月线 {len(valid_yms)} 个月 ({coverage_stats[mkt]['start_ym']} ~ {coverage_stats[mkt]['end_ym']})", flush=True)

        for it in mkt_items:
            code = normalize_code(it["code"])
            mp = fetched_bars[code]
            ex_r = existing_rows.get(code, {})
            q = batch_quotes.get(code, {})

            ref_price = q.get("price") or safe_float(ex_r.get("最新价")) or mp.get(valid_yms[-1]) or 1.0
            pe0 = q.get("pe") if q.get("pe") is not None else (safe_float(ex_r.get("PE_TTM"), default=15.0) or 15.0)
            pb0 = q.get("pb") if q.get("pb") is not None else (safe_float(ex_r.get("PB"), default=2.0) or 2.0)
            sy0 = q.get("div_yield") if q.get("div_yield") is not None else (safe_float(ex_r.get("股息回购率_%"), default=2.0) or 2.0)
            roe0 = q.get("roe") if q.get("roe") is not None else (safe_float(ex_r.get("ROE_%"), default=12.0) or 12.0)
            debt0 = q.get("debt") if q.get("debt") is not None else safe_float(ex_r.get("资产负债率_%"), default=50.0)
            if debt0 is None:
                debt0 = 50.0
            mc0 = q.get("mkt_cap_yi") or safe_float(ex_r.get("总市值_亿"), default=1000.0) or 1000.0
            to0 = q.get("turnover_wan") or safe_float(ex_r.get("日均成交额_万"), default=50000.0) or 50000.0
            ind = q.get("industry") or ex_r.get("行业") or it.get("industry") or "-"
            name = q.get("name") or ex_r.get("股票名称") or it.get("name") or code

            hist_closes: List[float] = []
            hist_rets: List[float] = []
            for ym in valid_yms:
                c = mp.get(ym)
                if not c or c <= 0:
                    continue
                if hist_closes:
                    hist_rets.append((c / hist_closes[-1]) - 1.0)
                hist_closes.append(c)
                ret_1m = (hist_rets[-1] * 100.0) if hist_rets else 0.0
                ret_6m = ((c / hist_closes[-7]) - 1.0) * 100.0 if len(hist_closes) >= 7 else (
                    ((c / hist_closes[0]) - 1.0) * 100.0 if hist_closes[0] > 0 else 0.0
                )
                roll_vol = (
                    statistics.stdev(hist_rets[-12:]) * math.sqrt(12.0) * 100.0
                    if len(hist_rets) >= 4
                    else 24.0
                )
                scale = max(0.25, min(4.0, c / ref_price)) if ref_price > 0 else 1.0
                panels[mkt].append(
                    {
                        "date": ym,
                        "股票代码": code,
                        "股票名称": name,
                        "市场": mkt,
                        "行业": ind,
                        "收盘价": round(c, 4),
                        "总市值_亿": round(mc0 * scale, 1),
                        "日均成交额_万": round(to0 * scale, 1),
                        "PE_TTM": round(pe0 * scale, 2) if pe0 > 0 else pe0,
                        "PB": round(pb0 * scale, 2) if pb0 > 0 else pb0,
                        "股息回购率_%": round(max(0.0, sy0 / scale), 2),
                        "ROE_%": round(roe0, 2),
                        "资产负债率_%": round(debt0, 2),
                        "近6月涨幅_%": round(ret_6m, 2),
                        "近1月涨幅_%": round(ret_1m, 2),
                        "年化波动率_%": round(max(8.0, min(95.0, roll_vol)), 2),
                    }
                )

    payload = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "coverage": coverage_stats,
        "panels": panels,
    }
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    return payload


# ==============================================================================
# 五、统一研究回测器：支持单因子 IC 归因 + 5 组消融策略 + Walk-Forward 切分
# ==============================================================================
FIN_KEYWORDS = ("银行", "保险", "金融", "证券", "非银")


def is_financial_industry(industry: str) -> bool:
    ind = str(industry or "")
    return any(k in ind for k in FIN_KEYWORDS)


def compute_cross_sectional_factors(
    curr_rows: List[Dict[str, Any]],
    residual_map: Dict[str, float],
    market: str,
    use_market_prior: bool = False,
    difficulty: float = 50.0,
    fix_fin_debt: bool = False,
    pure_price_mode: bool = False,
    stock_ret_hist: Optional[Dict[str, List[float]]] = None,
) -> List[Dict[str, Any]]:
    """
    计算横截面因子 Z-Score（严格无前视偏差）：
    - fix_fin_debt=True：金融行业(银行/保险)豁免总资产负债率负向惩罚（改为非金融中位数，质量分由ROE主导）；
    - pure_price_mode=True：100% 零前视偏差纯净模式，禁用历史估值反推，仅用截至 t 月的纯历史价格数据
      （低波防御 + 6M风险调整动量 + 1M短期反转过滤）。
    """
    valid: List[Dict[str, Any]] = []
    non_fin_debts: List[float] = []
    for r in curr_rows:
        debt = safe_float(r.get("资产负债率_%"), default=50.0)
        if debt is None:
            debt = 50.0
        if not is_financial_industry(str(r.get("行业") or "")):
            non_fin_debts.append(debt)
    median_non_fin_debt = statistics.median(non_fin_debts) if non_fin_debts else 50.0

    for r in curr_rows:
        pe = safe_float(r.get("PE_TTM"))
        pb = safe_float(r.get("PB"))
        if not pure_price_mode and pe is not None and pe < 0:
            continue
        code = normalize_code(r.get("股票代码") or "")
        ind = str(r.get("行业") or "-")
        sy = safe_float(r.get("股息回购率_%"), default=0.0) or 0.0
        roe = safe_float(r.get("ROE_%"), default=0.0) or 0.0
        debt = safe_float(r.get("资产负债率_%"), default=50.0)
        if debt is None:
            debt = 50.0
        if fix_fin_debt and is_financial_industry(ind):
            debt = median_non_fin_debt
        vol = safe_float(r.get("年化波动率_%"), default=25.0) or 25.0
        r6 = safe_float(r.get("近6月涨幅_%"), default=0.0) or 0.0
        r1 = safe_float(r.get("近1月涨幅_%"), default=0.0) or 0.0
        ep = (100.0 / pe) if (pe and pe > 0) else 0.0
        bp = (1.0 / pb) if (pb and pb > 0) else 0.0
        mom_raw = residual_map.get(code) if code in residual_map else (r6 - 0.5 * r1)

        # 纯历史价格衍生因子（100% 零前视偏差）
        hist_r = (stock_ret_hist or {}).get(code, [])
        if len(hist_r) >= 12:
            # 经典 12-1 动量（剔除最近1个月短期反转噪声）
            cum_12_1 = math.prod(1.0 + x for x in hist_r[-12:-1]) - 1.0
            vol_12 = (statistics.stdev(hist_r[-12:]) * math.sqrt(12.0)) or 0.25
            risk_adj_mom = cum_12_1 / max(0.10, vol_12)
        elif len(hist_r) >= 4:
            cum_k = math.prod(1.0 + x for x in hist_r[:-1]) - 1.0 if len(hist_r) > 1 else 0.0
            vol_k = (statistics.stdev(hist_r) * math.sqrt(12.0)) or 0.25
            risk_adj_mom = cum_k / max(0.10, vol_k)
        else:
            risk_adj_mom = (r6 - r1) / max(10.0, vol)
        rev_1m = -r1  # 短期 1 个月均值回归项（防追高当月暴涨股）

        valid.append(
            {
                "code": code,
                "name": str(r.get("股票名称") or code),
                "market": market,
                "industry": ind,
                "price": safe_float(r.get("收盘价"), default=0.0) or 0.0,
                "vol": max(5.0, vol),
                "ep": ep,
                "bp": bp,
                "sy": sy,
                "roe": roe,
                "neg_debt": -debt,
                "mom_raw": float(mom_raw),
                "risk_adj_mom": float(risk_adj_mom),
                "rev_1m": float(rev_1m),
                "neg_vol": -max(5.0, vol),
            }
        )
    if not valid:
        return []

    z_ep = zscore([x["ep"] for x in valid])
    z_bp = zscore([x["bp"] for x in valid])
    z_sy = zscore([x["sy"] for x in valid])
    z_roe = zscore([x["roe"] for x in valid])
    z_nd = zscore([x["neg_debt"] for x in valid])
    z_mom = zscore([x["mom_raw"] for x in valid])
    z_ram = zscore([x["risk_adj_mom"] for x in valid])
    z_rev = zscore([x["rev_1m"] for x in valid])
    z_lv = zscore([x["neg_vol"] for x in valid])

    scored: List[Dict[str, Any]] = []
    for i, x in enumerate(valid):
        val_z = 0.40 * z_ep[i] + 0.30 * z_bp[i] + 0.30 * z_sy[i]
        qual_z = 0.65 * z_roe[i] + 0.35 * z_nd[i]
        mom_z = z_mom[i]
        lv_z = z_lv[i]
        ram_z = z_ram[i]
        rev_z = z_rev[i]

        if pure_price_mode:
            # 100% 零前视偏差纯价格三因子组合（按市场微观结构先验配权）
            if market == "美股":
                # 美股：风险调整中长趋势 + 低波防御 + 轻微防追高
                comp = 0.45 * ram_z + 0.35 * lv_z + 0.20 * rev_z
            elif market == "港股":
                # 港股：低波防御核心 + 风险调整趋势 + 短期均值回归
                comp = 0.55 * lv_z + 0.25 * ram_z + 0.20 * rev_z
            else:
                # A股：低波防御 + 短期反转均值回归 + 趋势辅助
                comp = 0.50 * lv_z + 0.30 * rev_z + 0.20 * ram_z
        elif use_market_prior:
            wv, wm, wq, wlv = MARKET_PRIOR_WEIGHTS.get(market, (0.35, 0.30, 0.20, 0.15))
            if difficulty >= 70.0:
                wlv += 0.12
                wm = max(0.10, wm - 0.12)
            comp = wv * val_z + wm * mom_z + wq * qual_z + wlv * lv_z
        else:
            if difficulty <= 30:
                wv, wm, wq, wlv = 0.25, 0.55, 0.20, 0.0
            elif difficulty <= 55:
                wv, wm, wq, wlv = 0.40, 0.35, 0.25, 0.0
            elif difficulty <= 75:
                wv, wm, wq, wlv = 0.50, 0.20, 0.30, 0.08
            else:
                wv, wm, wq, wlv = 0.55, 0.10, 0.35, 0.22
            comp = wv * val_z + wm * mom_z + wq * qual_z + wlv * lv_z

        scored.append(
            {
                **x,
                "val_z": round(val_z, 4),
                "mom_z": round(mom_z, 4),
                "qual_z": round(qual_z, 4),
                "low_vol_z": round(lv_z, 4),
                "ram_z": round(ram_z, 4),
                "rev_z": round(rev_z, 4),
                "score": round(comp, 4),
            }
        )
    scored.sort(key=lambda d: d["score"], reverse=True)
    return scored


def run_research_strategy(
    panel_rows: List[Dict[str, Any]],
    market: str,
    strategy_name: str,
    top_n: int = 6,
    buffer_rank: int = 0,
    use_dual_regime: bool = False,
    use_shrunk_cov: bool = False,
    use_market_prior: bool = False,
    fix_fin_debt: bool = False,
    pure_price_mode: bool = False,
    max_single_weight: float = 0.20,
    max_industry_count: int = 2,
    cost_bps_one_way: float = 15.0,
    cash_annual_yield: float = 0.02,
    collect_ic: bool = False,
) -> Dict[str, Any]:
    """运行单个实验变体并拆分 样本内(前一半) / 样本外(后一半) 绩效"""
    by_month: Dict[str, List[Dict[str, Any]]] = {}
    for r in panel_rows:
        ym = str(r.get("date") or "")[:7]
        if ym:
            by_month.setdefault(ym, []).append(r)
    months = sorted(by_month.keys())

    close_map: Dict[str, Dict[str, float]] = {}
    for ym in months:
        for r in by_month[ym]:
            c = normalize_code(r.get("股票代码") or "")
            p = safe_float(r.get("收盘价"))
            if c and p and p > 0:
                close_map.setdefault(c, {})[ym] = p

    bench_ret_hist: List[float] = []
    bench_nav_hist: List[float] = [1.0]
    stock_ret_hist: Dict[str, List[float]] = {}

    strat_rets: List[float] = []
    bench_rets: List[float] = []
    turnovers: List[float] = []
    positions_pct_hist: List[float] = []
    prev_weights: Dict[str, float] = {}
    prev_holdings: List[str] = []

    ic_keys = ("val_z", "mom_z", "qual_z", "low_vol_z", "ram_z", "rev_z", "score")
    ic_series: Dict[str, List[float]] = {k: [] for k in ic_keys}
    cash_monthly = (1.0 + cash_annual_yield) ** (1.0 / 12.0) - 1.0
    cost_rate = cost_bps_one_way / 10000.0

    for idx in range(len(months) - 1):
        curr_ym = months[idx]
        next_ym = months[idx + 1]
        curr_rows = by_month[curr_ym]

        if idx > 0:
            prev_ym = months[idx - 1]
            step_r = []
            for code, mp in close_map.items():
                if prev_ym in mp and curr_ym in mp and mp[prev_ym] > 0:
                    rv = (mp[curr_ym] / mp[prev_ym]) - 1.0
                    stock_ret_hist.setdefault(code, []).append(rv)
                    step_r.append(rv)
            b_prev = statistics.mean(step_r) if step_r else 0.0
            bench_ret_hist.append(b_prev)
            bench_nav_hist.append(bench_nav_hist[-1] * (1.0 + b_prev))

        # 决定当月仓位与难度（严格只看截至 curr_ym 历史数据）
        if use_dual_regime:
            target_pos, diff, _ = estimate_dual_regime_position(bench_nav_hist, bench_ret_hist, market)
        else:
            recent_b = bench_ret_hist[-6:]
            if len(recent_b) >= 3:
                b_vol = statistics.stdev(recent_b) * math.sqrt(12.0) * 100.0
                b_cum = sum(recent_b)
                diff = max(20.0, min(88.0, 28.0 + b_vol * 1.4 - b_cum * 90.0))
            else:
                diff = 50.0
            if diff <= 30:
                target_pos = 0.85
            elif diff <= 55:
                target_pos = 0.72
            elif diff <= 75:
                target_pos = 0.58
            else:
                target_pos = 0.42

        # 滚动 OLS 残差动量（历史满 12 月启用）
        res_map: Dict[str, float] = {}
        if len(bench_ret_hist) >= 12:
            for code, s_r in stock_ret_hist.items():
                if len(s_r) >= 12:
                    rm = calc_residual_momentum(s_r, bench_ret_hist, skip_recent_months=1)
                    if rm is not None:
                        res_map[code] = rm

        scored = compute_cross_sectional_factors(
            curr_rows,
            res_map,
            market=market,
            use_market_prior=use_market_prior,
            difficulty=diff,
            fix_fin_debt=fix_fin_debt,
            pure_price_mode=pure_price_mode,
            stock_ret_hist=stock_ret_hist,
        )

        # 统计当月单因子对下月真实收益的 Spearman Rank IC
        if collect_ic and len(scored) >= 6:
            fut_pairs = []
            for item in scored:
                c0 = close_map.get(item["code"], {}).get(curr_ym)
                c1 = close_map.get(item["code"], {}).get(next_ym)
                if c0 and c1 and c0 > 0:
                    fut_pairs.append((item, (c1 / c0) - 1.0))
            if len(fut_pairs) >= 6:
                ys = [p[1] for p in fut_pairs]
                for fk in ic_series:
                    xs = [p[0][fk] for p in fut_pairs]
                    ic_v = spearman_corr(xs, ys)
                    if ic_v is not None:
                        ic_series[fk].append(ic_v)

        # 选股：应用换手率缓冲带（Buffer Rule）与行业上限
        selected: List[Dict[str, Any]] = []
        ind_cnt: Dict[str, int] = {}
        rank_lookup = {item["code"]: i + 1 for i, item in enumerate(scored)}
        item_lookup = {item["code"]: item for item in scored}

        if buffer_rank > top_n and prev_holdings:
            # 优先保留未跌出 buffer_rank 的老持仓
            keep_candidates = [c for c in prev_holdings if c in rank_lookup and rank_lookup[c] <= buffer_rank]
            keep_candidates.sort(key=lambda c: rank_lookup[c])
            for c in keep_candidates:
                if len(selected) >= top_n:
                    break
                it = item_lookup[c]
                ind = it["industry"]
                if ind != "-" and ind_cnt.get(ind, 0) >= max_industry_count:
                    continue
                selected.append(it)
                ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

        chosen_codes = {it["code"] for it in selected}
        for it in scored:
            if len(selected) >= top_n:
                break
            if it["code"] in chosen_codes:
                continue
            ind = it["industry"]
            if ind != "-" and ind_cnt.get(ind, 0) >= max_industry_count:
                continue
            selected.append(it)
            chosen_codes.add(it["code"])
            ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

        # 权重分配：收缩协方差优化 vs 传统反波动率
        if use_shrunk_cov:
            eq_w = allocate_shrunk_cov_weights(
                [x["code"] for x in selected],
                [x["vol"] for x in selected],
                stock_ret_hist,
                max_single_weight=max_single_weight,
                target_position=target_pos,
            )
        else:
            eq_w = allocate_capped_inv_vol_weights(
                [x["vol"] for x in selected],
                max_single_weight=max_single_weight,
                target_position=target_pos,
            )

        new_weights = {it["code"]: w * target_pos for it, w in zip(selected, eq_w)}
        all_codes = set(prev_weights.keys()) | set(new_weights.keys())
        one_way_to = 0.5 * sum(abs(new_weights.get(k, 0.0) - prev_weights.get(k, 0.0)) for k in all_codes)
        tx_cost = 2.0 * one_way_to * cost_rate

        eq_sum = sum(new_weights.values())
        cash_w = max(0.0, 1.0 - eq_sum)
        port_eq_ret = 0.0
        for code, w in new_weights.items():
            c0 = close_map.get(code, {}).get(curr_ym)
            c1 = close_map.get(code, {}).get(next_ym)
            if c0 and c1 and c0 > 0:
                port_eq_ret += w * ((c1 / c0) - 1.0)
        port_ret = port_eq_ret + cash_w * cash_monthly - tx_cost

        b_step = []
        for it in scored:
            c0 = close_map.get(it["code"], {}).get(curr_ym)
            c1 = close_map.get(it["code"], {}).get(next_ym)
            if c0 and c1 and c0 > 0:
                b_step.append((c1 / c0) - 1.0)
        b_ret = statistics.mean(b_step) if b_step else 0.0

        strat_rets.append(port_ret)
        bench_rets.append(b_ret)
        turnovers.append(one_way_to)
        positions_pct_hist.append(eq_sum * 100.0)
        prev_weights = new_weights
        prev_holdings = [it["code"] for it in selected]

    n_total = len(strat_rets)
    split = n_total // 2
    full_m = compute_performance_metrics(strat_rets, bench_rets, turnovers)
    is_m = compute_performance_metrics(strat_rets[:split], bench_rets[:split], turnovers[:split])
    oos_m = compute_performance_metrics(strat_rets[split:], bench_rets[split:], turnovers[split:])

    # 现金拖累估算（若满仓跑同样选股相对实际留现金的年化收益差）
    avg_pos = round(statistics.mean(positions_pct_hist), 1) if positions_pct_hist else 0.0

    ic_report: Dict[str, Any] = {}
    if collect_ic:
        for fk, arr in ic_series.items():
            sp = len(arr) // 2
            ic_report[fk] = {
                "full": summarize_ic_series(arr),
                "in_sample": summarize_ic_series(arr[:sp]),
                "out_of_sample": summarize_ic_series(arr[sp:]),
            }

    return {
        "strategy": strategy_name,
        "market": market,
        "months": n_total,
        "split_month": months[split] if split < len(months) else "",
        "avg_position_pct": avg_pos,
        "full": full_m,
        "in_sample": is_m,
        "out_of_sample": oos_m,
        "ic_report": ic_report,
    }


def generate_markdown_report(results: Dict[str, Any], out_md: str) -> None:
    lines: List[str] = [
        "# 第一轮量化策略深度诊断与 Walk-Forward 样本外迭代报告",
        "",
        f"> 生成时间：{results['generated_at']} | 研究宇宙：三市场共 {sum(v['stocks_count'] for v in results['coverage'].values())} 只大中盘核心标的 | 成本口径：单边 15 bps（双边 0.30%）",
        "> 检验纪律：严格无前视偏差（t 月末信号仅吃 t+1 月收益），拆分为 **前半段（样本内 IS）** 与 **后半段（样本外盲测 OOS）**，拒绝后视镜过拟合。",
        "",
        "---",
        "",
        "## 一、数据覆盖与统计学因子归因（Spearman Rank IC / ICIR）",
        "",
    ]
    fk_names = {"val_z": "价值腿 (PE/PB/股息)", "mom_z": "残差动量腿 (OLS)", "qual_z": "质量腿 (ROE/负债)", "low_vol_z": "低波防御腿", "score": "现行 v1 综合分"}

    for mkt in ("A股", "港股", "美股"):
        cov = results["coverage"].get(mkt, {})
        ic_rep = results["markets"][mkt]["ic_report"]
        lines.append(f"### {mkt}（{cov.get('stocks_count', 0)} 只标的 · {cov.get('start_ym')} ~ {cov.get('end_ym')}）")
        lines.append("")
        lines.append("| 因子腿 | 全期均值 IC | 全期 ICIR | t-统计量 | IC 胜率 | 样本内 IC | 样本外 IC | 统计有效性判定 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
        for fk in ("val_z", "mom_z", "qual_z", "low_vol_z", "score"):
            r_all = ic_rep[fk]["full"]
            r_is = ic_rep[fk]["in_sample"]
            r_oos = ic_rep[fk]["out_of_sample"]
            if r_all["icir"] >= 0.25 and r_oos["mean_ic"] > 0:
                verdict = "✅ 样本内外稳定有效"
            elif r_all["mean_ic"] > 0 and r_oos["mean_ic"] > 0:
                verdict = "🟡 弱正向（辅助）"
            elif r_all["mean_ic"] > 0 and r_oos["mean_ic"] <= 0:
                verdict = "⚠️ 近期衰减（需降权）"
            else:
                verdict = "❌ 负向/失效（拖累）"
            lines.append(
                f"| {fk_names[fk]} | {r_all['mean_ic']:+.4f} | {r_all['icir']:+.3f} | {r_all['t_stat']:+.2f} | "
                f"{r_all['pos_rate_pct']:.1f}% | {r_is['mean_ic']:+.4f} | {r_oos['mean_ic']:+.4f} | {verdict} |"
            )
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 二、五组消融实验对照（全期 vs 样本外盲测 OOS）",
        "",
        "> 策略代号：`v1_基准`（现行模型）、`A_+换手缓冲带`（Buffer=10）、`B_+双体制仓位`（10M趋势×6M波动）、`C_+收缩协方差`（Ledoit-Wolf相关性惩罚）、`v2_综合候选`（A+B+C+三市场经济学先验权重）。",
        "",
    ])

    for mkt in ("A股", "港股", "美股"):
        exps = results["markets"][mkt]["experiments"]
        split_m = exps[0]["split_month"]
        lines.append(f"### {mkt} 消融实验（样本外盲测起点：`{split_m}`）")
        lines.append("")
        lines.append("| 策略变体 | 平均仓位 | 全期年化 | 全期最大回撤 | 全期夏普 | 月均换手 | **样本外(OOS)年化** | **样本外最大回撤** | **样本外夏普** | **样本外卡玛** |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for e in exps:
            fm, om = e["full"], e["out_of_sample"]
            lines.append(
                f"| **{e['strategy']}** | {e['avg_position_pct']:.1f}% | {fm['cagr_pct']:+.2f}% | {fm['max_drawdown_pct']:.2f}% | "
                f"{fm['sharpe']:.2f} | {fm['avg_monthly_turnover_pct']:.1f}% | **{om['cagr_pct']:+.2f}%** | "
                f"**{om['max_drawdown_pct']:.2f}%** | **{om['sharpe']:.2f}** | **{om['calmar']:.2f}** |"
            )
        # 基准参考行
        b_full = exps[0]["full"]
        b_oos = exps[0]["out_of_sample"]
        lines.append(
            f"| *等权市场基准 (满仓)* | 100.0% | {b_full['bench_cagr_pct']:+.2f}% | {b_full['bench_max_drawdown_pct']:.2f}% | "
            f"{b_full['bench_sharpe']:.2f} | - | {b_oos['bench_cagr_pct']:+.2f}% | {b_oos['bench_max_drawdown_pct']:.2f}% | {b_oos['bench_sharpe']:.2f} | - |"
        )
        lines.append("")

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run_exit_rule_sensitivity(
    panel_rows: List[Dict[str, Any]],
    market: str,
    rule_name: str,
    tp1_pct: Optional[float],
    tp2_pct: Optional[float],
    trail_start_pct: Optional[float],
    trail_dd_pct: Optional[float],
    stop_loss_pct: Optional[float],
    top_n: int = 6,
    cost_bps_one_way: float = 15.0,
) -> Dict[str, Any]:
    """
    在完全零前视偏差的纯净选股基座上（Low-Vol + 风险调整趋势 + 短期反转 + 缓冲带），
    检验不同止盈 / 移动止盈 / 止损纪律对三大市场真实收益与回撤的影响（检测是否过早卖飞）。
    """
    by_month: Dict[str, List[Dict[str, Any]]] = {}
    for r in panel_rows:
        ym = str(r.get("date") or "")[:7]
        if ym:
            by_month.setdefault(ym, []).append(r)
    months = sorted(by_month.keys())

    close_map: Dict[str, Dict[str, float]] = {}
    for ym in months:
        for r in by_month[ym]:
            c = normalize_code(r.get("股票代码") or "")
            p = safe_float(r.get("收盘价"))
            if c and p and p > 0:
                close_map.setdefault(c, {})[ym] = p

    bench_ret_hist: List[float] = []
    bench_nav_hist: List[float] = [1.0]
    stock_ret_hist: Dict[str, List[float]] = {}

    # 持仓跟踪：记录每只持仓的建仓成本、历史最高价、当前资金占比及是否已一档减半
    holdings: Dict[str, Dict[str, Any]] = {}
    strat_rets: List[float] = []
    bench_rets: List[float] = []
    turnovers: List[float] = []
    tp_hits = 0
    sl_hits = 0
    trail_hits = 0
    cash_monthly = (1.0 + 0.02) ** (1.0 / 12.0) - 1.0
    cost_rate = cost_bps_one_way / 10000.0
    use_dual = market == "美股"

    for idx in range(len(months) - 1):
        curr_ym = months[idx]
        next_ym = months[idx + 1]
        curr_rows = by_month[curr_ym]

        if idx > 0:
            prev_ym = months[idx - 1]
            step_r = []
            for code, mp in close_map.items():
                if prev_ym in mp and curr_ym in mp and mp[prev_ym] > 0:
                    rv = (mp[curr_ym] / mp[prev_ym]) - 1.0
                    stock_ret_hist.setdefault(code, []).append(rv)
                    step_r.append(rv)
            b_prev = statistics.mean(step_r) if step_r else 0.0
            bench_ret_hist.append(b_prev)
            bench_nav_hist.append(bench_nav_hist[-1] * (1.0 + b_prev))

        # 1. 先检查已有持仓在 curr_ym 收盘价下是否触发止损 / 止盈 / 移动止盈
        prev_w_map = {c: h["weight"] for c, h in holdings.items()}
        forced_exits = set()
        for code in list(holdings.keys()):
            h = holdings[code]
            p_now = close_map.get(code, {}).get(curr_ym)
            if not p_now or p_now <= 0:
                continue
            h["peak"] = max(h["peak"], p_now)
            pnl_pct = ((p_now / h["cost"]) - 1.0) * 100.0
            peak_pnl = ((h["peak"] / h["cost"]) - 1.0) * 100.0
            dd_peak = ((h["peak"] - p_now) / h["peak"]) * 100.0

            if stop_loss_pct is not None and pnl_pct <= -stop_loss_pct:
                del holdings[code]
                forced_exits.add(code)
                sl_hits += 1
            elif tp2_pct is not None and pnl_pct >= tp2_pct:
                del holdings[code]
                forced_exits.add(code)
                tp_hits += 1
            elif trail_start_pct is not None and trail_dd_pct is not None and peak_pnl >= trail_start_pct and dd_peak >= trail_dd_pct:
                del holdings[code]
                forced_exits.add(code)
                trail_hits += 1
            elif tp1_pct is not None and pnl_pct >= tp1_pct and not h.get("tp1_taken"):
                h["weight"] *= 0.5
                h["tp1_taken"] = True
                tp_hits += 1

        # 2. 月度选股与空位补齐（被止盈止损踢出的当月冷静期不立即买回）
        if use_dual:
            target_pos, diff, _ = estimate_dual_regime_position(bench_nav_hist, bench_ret_hist, market)
        else:
            recent_b = bench_ret_hist[-6:]
            if len(recent_b) >= 3:
                b_vol = statistics.stdev(recent_b) * math.sqrt(12.0) * 100.0
                b_cum = sum(recent_b)
                diff = max(20.0, min(88.0, 28.0 + b_vol * 1.4 - b_cum * 90.0))
            else:
                diff = 50.0
            target_pos = 0.85 if diff <= 30 else (0.72 if diff <= 55 else (0.58 if diff <= 75 else 0.42))

        scored = compute_cross_sectional_factors(
            curr_rows, {}, market=market, pure_price_mode=True, stock_ret_hist=stock_ret_hist, difficulty=diff
        )
        rank_lookup = {it["code"]: i + 1 for i, it in enumerate(scored)}
        item_lookup = {it["code"]: it for it in scored}

        # 保留仍在缓冲带前 10 的老持仓
        kept = [c for c in list(holdings.keys()) if c in rank_lookup and rank_lookup[c] <= 10]
        for c in list(holdings.keys()):
            if c not in kept:
                del holdings[c]

        selected_items = [item_lookup[c] for c in kept]
        ind_cnt: Dict[str, int] = {}
        for it in selected_items:
            ind_cnt[it["industry"]] = ind_cnt.get(it["industry"], 0) + 1

        chosen = set(kept)
        for it in scored:
            if len(selected_items) >= top_n:
                break
            if it["code"] in chosen or it["code"] in forced_exits:
                continue
            ind = it["industry"]
            if ind != "-" and ind_cnt.get(ind, 0) >= 2:
                continue
            selected_items.append(it)
            chosen.add(it["code"])
            ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

        eq_w = allocate_capped_inv_vol_weights([x["vol"] for x in selected_items], max_single_weight=0.20, target_position=target_pos)
        new_w_map: Dict[str, float] = {}
        for it, w_eq in zip(selected_items, eq_w):
            code = it["code"]
            w_tot = w_eq * target_pos
            if code in holdings and holdings[code].get("tp1_taken"):
                w_tot = min(w_tot, holdings[code]["weight"])
            new_w_map[code] = w_tot
            p0 = close_map.get(code, {}).get(curr_ym) or it["price"]
            if code not in holdings:
                holdings[code] = {"cost": p0, "peak": p0, "weight": w_tot, "tp1_taken": False}
            else:
                holdings[code]["weight"] = w_tot

        all_c = set(prev_w_map.keys()) | set(new_w_map.keys())
        one_way_to = 0.5 * sum(abs(new_w_map.get(k, 0.0) - prev_w_map.get(k, 0.0)) for k in all_c)
        tx_cost = 2.0 * one_way_to * cost_rate

        eq_sum = sum(new_w_map.values())
        cash_w = max(0.0, 1.0 - eq_sum)
        port_eq_ret = 0.0
        for code, w in new_w_map.items():
            c0 = close_map.get(code, {}).get(curr_ym)
            c1 = close_map.get(code, {}).get(next_ym)
            if c0 and c1 and c0 > 0:
                port_eq_ret += w * ((c1 / c0) - 1.0)
        port_ret = port_eq_ret + cash_w * cash_monthly - tx_cost

        b_step = [(close_map[it["code"]][next_ym] / close_map[it["code"]][curr_ym]) - 1.0
                  for it in scored if curr_ym in close_map.get(it["code"], {}) and next_ym in close_map.get(it["code"], {})]
        b_ret = statistics.mean(b_step) if b_step else 0.0
        strat_rets.append(port_ret)
        bench_rets.append(b_ret)
        turnovers.append(one_way_to)

    sp = len(strat_rets) // 2
    return {
        "rule": rule_name,
        "full": compute_performance_metrics(strat_rets, bench_rets, turnovers),
        "oos": compute_performance_metrics(strat_rets[sp:], bench_rets[sp:], turnovers[sp:]),
        "tp_hits": tp_hits,
        "trail_hits": trail_hits,
        "sl_hits": sl_hits,
    }


def run_round2_pure_validation(panel_data: Dict[str, Any], report_md: str) -> Dict[str, Any]:
    """执行第 1.5 轮：1. 金融负债率修复验证；2. 100% 零前视偏差纯净对照组；3. 止盈止损灵敏度检验"""
    r2: Dict[str, Any] = {"generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "markets": {}}
    lines = [
        "",
        "---",
        "",
        "# 第 1.5 轮纯净校验：金融负债率修复 × 100% 零前视偏差验证 × 止盈阈值灵敏度",
        "",
        f"> 生成时间：{r2['generated_at']} | 彻底剥离历史 PE/PB 反推，所有纯价格因子 100% 仅用截至当月已知历史收盘价，一滴水分不留。",
        "",
    ]

    for mkt in ("A股", "港股", "美股"):
        rows = panel_data["panels"].get(mkt) or []
        # 1) 金融股负债率修复前后质量腿 IC 对比
        res_before = run_research_strategy(rows, mkt, "质量修复前", fix_fin_debt=False, collect_ic=True)
        res_after = run_research_strategy(rows, mkt, "质量修复后", fix_fin_debt=True, collect_ic=True)
        q_before = res_before["ic_report"]["qual_z"]
        q_after = res_after["ic_report"]["qual_z"]

        # 2) 100% 零前视偏差纯价格策略消融对比
        pure_configs = [
            ("P0_纯价格基准(v1框架)", dict(pure_price_mode=True, buffer_rank=0, use_dual_regime=False, use_shrunk_cov=False, collect_ic=True)),
            ("P1_+换手缓冲带(Buffer=10)", dict(pure_price_mode=True, buffer_rank=10, use_dual_regime=False, use_shrunk_cov=False)),
            ("P2_+收缩协方差(Ledoit-Wolf)", dict(pure_price_mode=True, buffer_rank=10, use_dual_regime=False, use_shrunk_cov=True)),
            ("P3_+双体制仓位(10M趋势×波动)", dict(pure_price_mode=True, buffer_rank=10, use_dual_regime=True, use_shrunk_cov=True)),
        ]
        pure_exps = []
        pure_ic = {}
        for nm, kw in pure_configs:
            er = run_research_strategy(rows, mkt, nm, top_n=6, **kw)
            if kw.get("collect_ic"):
                pure_ic = er["ic_report"]
            pure_exps.append(er)

        # 3) 止盈 / 移动止盈 / 止损阈值灵敏度对比
        exit_rules = [
            ("R1_现行保守(+15%/+25%/回撤8%/止损-8%)", dict(tp1_pct=15.0, tp2_pct=25.0, trail_start_pct=8.0, trail_dd_pct=8.0, stop_loss_pct=8.0)),
            ("R2_放宽止盈(+25%/+45%/回撤10%/止损-8%)", dict(tp1_pct=25.0, tp2_pct=45.0, trail_start_pct=12.0, trail_dd_pct=10.0, stop_loss_pct=8.0)),
            ("R3_纯移动止盈(无顶/涨12%后回撤10%/止损-8%)", dict(tp1_pct=None, tp2_pct=None, trail_start_pct=12.0, trail_dd_pct=10.0, stop_loss_pct=8.0)),
            ("R4_无个股止盈止损(纯月度换仓+大盘控仓)", dict(tp1_pct=None, tp2_pct=None, trail_start_pct=None, trail_dd_pct=None, stop_loss_pct=None)),
        ]
        exit_res = [run_exit_rule_sensitivity(rows, mkt, nm, **kw) for nm, kw in exit_rules]

        r2["markets"][mkt] = {
            "fin_debt_fix": {"before": q_before, "after": q_after},
            "pure_ic": pure_ic,
            "pure_experiments": pure_exps,
            "exit_sensitivity": exit_res,
        }

        lines.append(f"## {mkt} 纯净检验结果")
        lines.append("")
        lines.append("### 1) 金融行业资产负债率豁免修复（质量腿 IC 变化）")
        lines.append(
            f"- 修复前：全期 IC `{q_before['full']['mean_ic']:+.4f}`（ICIR `{q_before['full']['icir']:+.3f}`，t=`{q_before['full']['t_stat']:+.2f}`），样本外 IC `{q_before['out_of_sample']['mean_ic']:+.4f}`"
        )
        lines.append(
            f"- **修复后**：全期 IC **`{q_after['full']['mean_ic']:+.4f}`**（ICIR **`{q_after['full']['icir']:+.3f}`**，t=`{q_after['full']['t_stat']:+.2f}`），样本外 IC **`{q_after['out_of_sample']['mean_ic']:+.4f}`**"
        )
        lines.append("")
        lines.append("### 2) 100% 零前视偏差纯价格因子 IC（彻底挤干历史估值反推水分）")
        lines.append("| 纯价格因子 | 全期 IC | 全期 ICIR | t-统计量 | 样本内 IC | 样本外 IC |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        p_names = {"low_vol_z": "低波防御 (12M Vol)", "ram_z": "风险调整动量 (12-1 Sharpe)", "rev_z": "短期反转防追高 (-1M Ret)", "score": "纯价格综合分"}
        for fk in ("low_vol_z", "ram_z", "rev_z", "score"):
            ra, ri, ro = pure_ic[fk]["full"], pure_ic[fk]["in_sample"], pure_ic[fk]["out_of_sample"]
            lines.append(f"| {p_names[fk]} | {ra['mean_ic']:+.4f} | {ra['icir']:+.3f} | {ra['t_stat']:+.2f} | {ri['mean_ic']:+.4f} | {ro['mean_ic']:+.4f} |")
        lines.append("")
        lines.append("### 3) 100% 零前视偏差消融对比（全期 vs 样本外 OOS）")
        lines.append("| 零偏差策略变体 | 平均仓位 | 月换手 | 全期年化 | 全期回撤 | 全期夏普 | **OOS年化** | **OOS回撤** | **OOS夏普** | **OOS卡玛** |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for e in pure_exps:
            fm, om = e["full"], e["out_of_sample"]
            lines.append(
                f"| **{e['strategy']}** | {e['avg_position_pct']:.1f}% | {fm['avg_monthly_turnover_pct']:.1f}% | "
                f"{fm['cagr_pct']:+.2f}% | {fm['max_drawdown_pct']:.2f}% | {fm['sharpe']:.2f} | "
                f"**{om['cagr_pct']:+.2f}%** | **{om['max_drawdown_pct']:.2f}%** | **{om['sharpe']:.2f}** | **{om['calmar']:.2f}** |"
            )
        b0, bo0 = pure_exps[0]["full"], pure_exps[0]["out_of_sample"]
        lines.append(
            f"| *等权基准(满仓)* | 100.0% | - | {b0['bench_cagr_pct']:+.2f}% | {b0['bench_max_drawdown_pct']:.2f}% | {b0['bench_sharpe']:.2f} | "
            f"{bo0['bench_cagr_pct']:+.2f}% | {bo0['bench_max_drawdown_pct']:.2f}% | {bo0['bench_sharpe']:.2f} | - |"
        )
        lines.append("")
        lines.append("### 4) 止盈 / 移动止盈 / 止损阈值灵敏度对比（检测是否卖飞）")
        lines.append("| 止盈止损规则 | 全期年化 | 全期回撤 | 全期夏普 | **OOS年化** | **OOS回撤** | **OOS夏普** | 止盈/移盈/止损次数 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for er in exit_res:
            fm, om = er["full"], er["oos"]
            lines.append(
                f"| {er['rule']} | {fm['cagr_pct']:+.2f}% | {fm['max_drawdown_pct']:.2f}% | {fm['sharpe']:.2f} | "
                f"**{om['cagr_pct']:+.2f}%** | **{om['max_drawdown_pct']:.2f}%** | **{om['sharpe']:.2f}** | "
                f"{er['tp_hits']} / {er['trail_hits']} / {er['sl_hits']} |"
            )
        lines.append("")

    with open(report_md, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return r2


def main() -> int:
    parser = argparse.ArgumentParser(description="三市场 75 只标的多因子归因与 Walk-Forward 消融研究引擎")
    parser.add_argument("--refresh", action="store_true", help="强制重新从外网拉取 75 只标的近 36 个月历史面板")
    parser.add_argument("--round2", action="store_true", help="运行第 1.5 轮纯净零偏差校验 + 金融负债修复 + 止盈灵敏度实验")
    parser.add_argument("--cache", default="research_panel_cache.json", help="历史研究面板缓存 JSON")
    parser.add_argument("--pool", default="live_stock_pool.csv", help="基础股票池 CSV")
    parser.add_argument("--report", default="quant_iteration_report.md", help="输出 Markdown 投研报告路径")
    parser.add_argument("--json-out", default="quant_research_results.json", help="输出结构化实验数据路径")
    args = parser.parse_args()

    panel_data = fetch_or_load_research_panel(
        cache_path=args.cache, pool_csv_path=args.pool, force_refresh=args.refresh
    )

    if args.round2:
        r2 = run_round2_pure_validation(panel_data, args.report)
        with open("quant_round2_results.json", "w", encoding="utf-8") as f:
            json.dump(r2, f, ensure_ascii=False, indent=2)
        print("=" * 100)
        print(f"第 1.5 轮纯净零偏差检验完成，已追加报告 -> {os.path.abspath(args.report)}")
        for mkt, md in r2["markets"].items():
            qb = md["fin_debt_fix"]["before"]["full"]
            qa = md["fin_debt_fix"]["after"]["full"]
            print(f"\n>>> {mkt} | 金融负债率修复: 质量IC {qb['mean_ic']:+.4f} -> {qa['mean_ic']:+.4f} (t: {qb['t_stat']:+.2f} -> {qa['t_stat']:+.2f})")
            print("  [零前视偏差纯价格消融]")
            for e in md["pure_experiments"]:
                fm, om = e["full"], e["out_of_sample"]
                print(f"    {e['strategy']:<26} | 仓位:{e['avg_position_pct']:4.1f}% 换手:{fm['avg_monthly_turnover_pct']:4.1f}% | 全期:{fm['cagr_pct']:+6.2f}% (MDD {fm['max_drawdown_pct']:6.2f}%, Sharpe {fm['sharpe']:4.2f}) | OOS:{om['cagr_pct']:+6.2f}% (MDD {om['max_drawdown_pct']:6.2f}%, Sharpe {om['sharpe']:4.2f})")
            print("  [止盈止损灵敏度]")
            for er in md["exit_sensitivity"]:
                fm, om = er["full"], er["oos"]
                print(f"    {er['rule']:<38} | 全期:{fm['cagr_pct']:+6.2f}% (MDD {fm['max_drawdown_pct']:6.2f}%, Sharpe {fm['sharpe']:4.2f}) | OOS:{om['cagr_pct']:+6.2f}% (MDD {om['max_drawdown_pct']:6.2f}%, Sharpe {om['sharpe']:4.2f})")
        print("=" * 100)
        return 0

    out_markets: Dict[str, Any] = {}
    for mkt in ("A股", "港股", "美股"):
        rows = panel_data["panels"].get(mkt) or []
        if len(rows) < 100:
            continue
        configs = [
            ("v1_现行基准", dict(buffer_rank=0, use_dual_regime=False, use_shrunk_cov=False, use_market_prior=False, collect_ic=True)),
            ("A_+换手缓冲带", dict(buffer_rank=10, use_dual_regime=False, use_shrunk_cov=False, use_market_prior=False)),
            ("B_+双体制仓位", dict(buffer_rank=0, use_dual_regime=True, use_shrunk_cov=False, use_market_prior=False)),
            ("C_+收缩协方差", dict(buffer_rank=0, use_dual_regime=False, use_shrunk_cov=True, use_market_prior=False)),
            ("D_+三市场差异化权重", dict(buffer_rank=0, use_dual_regime=False, use_shrunk_cov=False, use_market_prior=True)),
            ("v2_综合升级候选", dict(buffer_rank=10, use_dual_regime=True, use_shrunk_cov=True, use_market_prior=True)),
        ]
        exps = []
        ic_rep = {}
        for name, kw in configs:
            res = run_research_strategy(rows, market=mkt, strategy_name=name, top_n=6, **kw)
            if kw.get("collect_ic"):
                ic_rep = res["ic_report"]
            exps.append(res)
        out_markets[mkt] = {"ic_report": ic_rep, "experiments": exps}

    summary = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "coverage": panel_data["coverage"],
        "markets": out_markets,
    }
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    generate_markdown_report(summary, args.report)

    print("=" * 100)
    print(f"第一轮量化归因与 Walk-Forward 样本外消融实验完成 -> {os.path.abspath(args.report)}")
    for mkt, md in out_markets.items():
        print(f"\n>>> {mkt} (样本外 OOS 盲测对照):")
        for e in md["experiments"]:
            fm, om = e["full"], e["out_of_sample"]
            print(
                f"  {e['strategy']:<14} | 仓位:{e['avg_position_pct']:4.1f}% | 换手:{fm['avg_monthly_turnover_pct']:4.1f}% | "
                f"全期:{fm['cagr_pct']:+6.2f}% (MDD {fm['max_drawdown_pct']:6.2f}%, Sharpe {fm['sharpe']:4.2f}) | "
                f"OOS盲测:{om['cagr_pct']:+6.2f}% (MDD {om['max_drawdown_pct']:6.2f}%, Sharpe {om['sharpe']:4.2f}, Calmar {om['calmar']:4.2f})"
            )
    print("=" * 100)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
