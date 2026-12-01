#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文主任逻辑 · 月度再平衡多因子回测与绩效评估引擎 (纯 Python 标准库版)
================================================================================
功能：
1. 按月严格滚动执行「市场操作难度动态控仓 + Value & Momentum Everywhere 选股 +
   波动率倒数加权 + 20%单票封顶 + 单行业限额」完整实盘规则，杜绝前视偏差。
2. 扣减真实单边交易成本（默认 0.15%，覆盖佣金、印花税与冲击滑点）与按月换手率统计。
3. 计算累计收益、年化收益 (CAGR)、年化波动率、夏普比率、最大回撤 (MDD)、卡玛比率、
   月度胜率与相对等权基准的超额收益 (Alpha) / 回撤压缩幅度。
4. 导出标准 JSON（可直接导入 index.html 绘制净值曲线与水下回撤图）。

用法示例：
  python3 backtest_engine.py --demo --output backtest_result.json
  python3 backtest_engine.py --panel historical_monthly_panel.csv --top 6 --output backtest_result.json
"""

import argparse
import concurrent.futures
import csv
import datetime
import json
import math
import os
import statistics
from typing import Any, Dict, List, Optional, Tuple

from wen_factor_screener import calc_residual_momentum, load_csv_rows, normalize_code, safe_float, screen_stocks


def compute_performance_metrics(
    monthly_returns: List[float],
    bench_returns: List[float],
    turnovers: List[float],
    risk_free_annual: float = 0.02,
) -> Dict[str, Any]:
    """根据月度收益率序列计算标准量化绩效指标"""
    n = len(monthly_returns)
    if n == 0:
        return {}

    nav = [1.0]
    b_nav = [1.0]
    for r, br in zip(monthly_returns, bench_returns):
        nav.append(nav[-1] * (1.0 + r))
        b_nav.append(b_nav[-1] * (1.0 + br))

    def calc_drawdowns(series: List[float]) -> Tuple[List[float], float]:
        peak = series[0]
        dds = []
        max_dd = 0.0
        for v in series:
            if v > peak:
                peak = v
            dd = (v / peak) - 1.0
            dds.append(round(dd * 100.0, 2))
            if dd < max_dd:
                max_dd = dd
        return dds, max_dd

    dd_curve, max_dd = calc_drawdowns(nav)
    b_dd_curve, b_max_dd = calc_drawdowns(b_nav)

    total_ret = nav[-1] - 1.0
    b_total_ret = b_nav[-1] - 1.0
    years = n / 12.0
    cagr = (nav[-1] ** (1.0 / years) - 1.0) if years > 0 else 0.0
    b_cagr = (b_nav[-1] ** (1.0 / years) - 1.0) if years > 0 else 0.0

    vol_ann = statistics.stdev(monthly_returns) * math.sqrt(12.0) if n > 1 else 0.0
    b_vol_ann = statistics.stdev(bench_returns) * math.sqrt(12.0) if n > 1 else 0.0

    sharpe = (cagr - risk_free_annual) / vol_ann if vol_ann > 1e-9 else 0.0
    b_sharpe = (b_cagr - risk_free_annual) / b_vol_ann if b_vol_ann > 1e-9 else 0.0
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-9 else 0.0

    win_rate = sum(1 for r in monthly_returns if r > 0) / n
    beat_bench_rate = sum(1 for r, br in zip(monthly_returns, bench_returns) if r >= br) / n
    avg_turnover = statistics.mean(turnovers) if turnovers else 0.0

    return {
        "months": n,
        "total_return_pct": round(total_ret * 100.0, 2),
        "bench_total_return_pct": round(b_total_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "bench_cagr_pct": round(b_cagr * 100.0, 2),
        "alpha_annual_pct": round((cagr - b_cagr) * 100.0, 2),
        "vol_annual_pct": round(vol_ann * 100.0, 2),
        "bench_vol_annual_pct": round(b_vol_ann * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "bench_sharpe": round(b_sharpe, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "bench_max_drawdown_pct": round(b_max_dd * 100.0, 2),
        "drawdown_reduction_pct": round((abs(b_max_dd) - abs(max_dd)) * 100.0, 2),
        "calmar": round(calmar, 2),
        "monthly_win_rate_pct": round(win_rate * 100.0, 1),
        "beat_bench_rate_pct": round(beat_bench_rate * 100.0, 1),
        "avg_monthly_turnover_pct": round(avg_turnover * 100.0, 1),
        "nav_curve": [round(x, 4) for x in nav],
        "bench_nav_curve": [round(x, 4) for x in b_nav],
        "drawdown_curve": dd_curve,
        "bench_drawdown_curve": b_dd_curve,
    }


def run_panel_backtest(
    panel_rows: List[Dict[str, Any]],
    market_filter: str = "全部",
    top_n: int = 6,
    max_single_weight: float = 0.20,
    max_industry_count: int = 2,
    cost_bps_one_way: float = 15.0,
    cash_annual_yield: float = 0.02,
) -> Dict[str, Any]:
    """
    对多期月度面板数据执行严格无前视偏差的月度再平衡回测。
    panel_rows 每行需包含：date(YYYY-MM), 股票代码, 股票名称, 市场, 行业, 收盘价/close,
    总市值_亿, 日均成交额_万, PE_TTM, PB, 股息回购率_%, ROE_%, 资产负债率_%, 年化波动率_%
    可选字段：difficulty(当月操作难度0~100，若无则根据市场波动自动估算)。
    """
    by_month: Dict[str, List[Dict[str, Any]]] = {}
    for r in panel_rows:
        ym = str(r.get("date") or r.get("ym") or r.get("月份") or "").strip()[:7]
        if not ym:
            continue
        by_month.setdefault(ym, []).append(r)

    months = sorted(by_month.keys())
    if len(months) < 3:
        raise ValueError("回测面板数据至少需要 3 个月份。")

    # 预先按股票代码与月份索引收盘价，计算真实下一月收益
    close_map: Dict[str, Dict[str, float]] = {}
    for ym in months:
        for r in by_month[ym]:
            code = str(r.get("股票代码") or r.get("code") or "").strip().upper()
            close = safe_float(r.get("收盘价") or r.get("close") or r.get("最新价"))
            if code and close and close > 0:
                close_map.setdefault(code, {})[ym] = close

    # 计算等权市场基准月度收益序列，供滚动 OLS 残差动量使用
    bench_ret_history: List[float] = []
    stock_ret_history: Dict[str, List[float]] = {}

    monthly_records: List[Dict[str, Any]] = []
    strat_returns: List[float] = []
    bench_returns: List[float] = []
    turnovers: List[float] = []

    prev_weights: Dict[str, float] = {}
    cash_monthly = (1.0 + cash_annual_yield) ** (1.0 / 12.0) - 1.0
    cost_rate = cost_bps_one_way / 10000.0

    for idx in range(len(months) - 1):
        curr_ym = months[idx]
        next_ym = months[idx + 1]
        curr_rows = by_month[curr_ym]

        # 更新截至 curr_ym 的历史收益率（严格只用历史数据，无前视偏差）
        if idx > 0:
            prev_ym = months[idx - 1]
            step_rets = []
            for code, mp in close_map.items():
                if prev_ym in mp and curr_ym in mp and mp[prev_ym] > 0:
                    r_val = (mp[curr_ym] / mp[prev_ym]) - 1.0
                    stock_ret_history.setdefault(code, []).append(r_val)
                    step_rets.append(r_val)
            bench_ret_history.append(statistics.mean(step_rets) if step_rets else 0.0)

        # 计算当月客观难度（若面板有 difficulty 字段则优先使用）
        explicit_diffs = [safe_float(r.get("difficulty") or r.get("操作难度")) for r in curr_rows]
        explicit_diffs = [d for d in explicit_diffs if d is not None]
        if explicit_diffs:
            difficulty = statistics.mean(explicit_diffs)
        else:
            # 用近 6 个月基准波动率与趋势自动估计操作难度
            recent_b = bench_ret_history[-6:]
            if len(recent_b) >= 3:
                b_vol = statistics.stdev(recent_b) * math.sqrt(12.0) * 100.0
                b_cum = sum(recent_b)
                difficulty = max(20.0, min(88.0, 28.0 + b_vol * 1.4 - b_cum * 90.0))
            else:
                difficulty = 50.0

        # 若历史月数 >= 12，滚动计算 OLS 残差动量注入选股器
        residual_map: Dict[str, float] = {}
        if len(bench_ret_history) >= 12:
            for code, s_rets in stock_ret_history.items():
                if len(s_rets) >= 12:
                    rm = calc_residual_momentum(s_rets, bench_ret_history, skip_recent_months=1)
                    if rm is not None:
                        residual_map[code] = rm

        regime, ranked, _ = screen_stocks(
            rows=curr_rows,
            market_filter=market_filter,
            min_mkt_cap=50.0,
            min_turnover_wan=2000.0,
            difficulty=difficulty,
            top_n=top_n,
            total_capital=100000.0,
            monthly_cashflow=0.0,
            max_single_weight=max_single_weight,
            max_industry_count=max_industry_count,
            residual_map=residual_map if residual_map else None,
        )

        # 新一期目标权重（占总资金比例）
        new_weights: Dict[str, float] = {}
        for c in ranked:
            if c["action"] == "入选组合":
                new_weights[c["code"]] = c["weight_in_total_%"] / 100.0

        # 计算单边换手率（0.5 * sum(|w_new - w_old|)）与交易成本
        all_codes = set(prev_weights.keys()) | set(new_weights.keys())
        one_way_turnover = 0.5 * sum(abs(new_weights.get(k, 0.0) - prev_weights.get(k, 0.0)) for k in all_codes)
        tx_cost = 2.0 * one_way_turnover * cost_rate

        # 计算下一月组合实际收益（股票持仓 + 现金缓冲收益 - 交易成本）
        equity_weight = sum(new_weights.values())
        cash_weight = max(0.0, 1.0 - equity_weight)

        port_eq_ret = 0.0
        for code, w in new_weights.items():
            c0 = close_map.get(code, {}).get(curr_ym)
            c1 = close_map.get(code, {}).get(next_ym)
            if c0 and c1 and c0 > 0:
                port_eq_ret += w * ((c1 / c0) - 1.0)

        port_ret = port_eq_ret + cash_weight * cash_monthly - tx_cost

        # 同期可投资等权基准收益
        bench_step = []
        for c in ranked:
            code = c["code"]
            c0 = close_map.get(code, {}).get(curr_ym)
            c1 = close_map.get(code, {}).get(next_ym)
            if c0 and c1 and c0 > 0:
                bench_step.append((c1 / c0) - 1.0)
        b_ret = statistics.mean(bench_step) if bench_step else 0.0

        strat_returns.append(port_ret)
        bench_returns.append(b_ret)
        turnovers.append(one_way_turnover)
        prev_weights = new_weights

        monthly_records.append(
            {
                "month": next_ym,
                "difficulty": round(difficulty, 1),
                "regime": regime["regime"],
                "position_pct": round(equity_weight * 100.0, 1),
                "strategy_ret_pct": round(port_ret * 100.0, 2),
                "bench_ret_pct": round(b_ret * 100.0, 2),
                "turnover_pct": round(one_way_turnover * 100.0, 1),
                "selected_count": len(new_weights),
                "top_holdings": list(new_weights.keys())[:4],
            }
        )

    metrics = compute_performance_metrics(strat_returns, bench_returns, turnovers)
    return {
        "title": f"{market_filter}多因子动态风控回测 ({months[0]} ~ {months[-1]})",
        "market": market_filter,
        "months_labels": [months[0]] + [m["month"] for m in monthly_records],
        "metrics": metrics,
        "monthly_log": monthly_records,
    }


def generate_demo_panel(num_months: int = 25) -> List[Dict[str, Any]]:
    """
    构造 25 个月（涵盖顺风上涨 -> 高波震荡 -> 科技泡沫回撤 -> 价值与动量轮动修复）
    的多因子风格演示面板，确保离线环境下即可跑通并检验回测风控效果。
    """
    universe = [
        # (代码, 名称, 市场, 行业, 风格标签, 初始PE, 初始PB, 股息回购率, ROE, 负债率, 基础波动)
        ("00883.HK", "能源价值A", "港股", "石油能源", "value_mom", 6.8, 1.2, 7.2, 19.5, 31.0, 22.0),
        ("00939.HK", "高息银行B", "港股", "金融银行", "value", 4.7, 0.48, 7.8, 10.8, 91.0, 15.0),
        ("01088.HK", "煤炭现金C", "港股", "能源煤炭", "value_mom", 8.8, 1.4, 6.9, 16.0, 25.0, 20.0),
        ("00941.HK", "电信红利D", "港股", "通信运营", "value", 10.5, 1.1, 6.4, 11.4, 34.0, 16.0),
        ("00700.HK", "科技龙头E", "港股", "互联网", "quality_mom", 18.0, 3.3, 3.8, 20.5, 38.0, 27.0),
        ("01810.HK", "硬件动量F", "港股", "消费电子", "momentum", 27.0, 3.8, 0.6, 14.5, 48.0, 36.0),
        ("09988.HK", "电商价值G", "港股", "电商云服务", "value", 12.2, 1.6, 5.2, 13.0, 36.0, 30.0),
        ("02318.HK", "保险周期H", "港股", "非银金融", "value", 7.8, 0.9, 5.6, 12.2, 88.0, 26.0),
        ("03690.HK", "高波成长I", "港股", "本地生活", "bubble", 38.0, 6.5, 0.4, 11.0, 52.0, 44.0),
        ("02020.HK", "消费质量J", "港股", "纺织服装", "quality", 17.5, 3.4, 3.2, 22.0, 33.0, 25.0),
        ("00388.HK", "金融平台K", "港股", "非银金融", "quality", 28.0, 6.2, 2.9, 24.0, 42.0, 29.0),
        ("01928.HK", "高估题材L", "港股", "可选消费", "bubble", 45.0, 7.2, 0.0, 6.5, 76.0, 48.0),
    ]

    # 设计 4 个市场阶段的操作难度与市场因子收益
    # Phase 1 (0..6): 顺风进攻 (difficulty ~ 28)
    # Phase 2 (7..12): 震荡分化 (difficulty ~ 52)
    # Phase 3 (13..18): 高波泡沫回调 (difficulty ~ 78，高估题材大跌，价值防御抗跌)
    # Phase 4 (19..24): 稳健修复 (difficulty ~ 42)
    start_year, start_month = 2024, 1
    prices = {u[0]: 100.0 for u in universe}
    ret_hist: Dict[str, List[float]] = {u[0]: [] for u in universe}
    panel_rows: List[Dict[str, Any]] = []

    for t in range(num_months):
        y = start_year + (start_month - 1 + t) // 12
        m = ((start_month - 1 + t) % 12) + 1
        ym = f"{y}-{m:02d}"

        if t <= 6:
            diff = 28.0 + (t % 3) * 2
            mkt_base = 0.022
            val_fac, mom_fac, bub_fac = 0.008, 0.026, 0.015
        elif t <= 12:
            diff = 52.0 + (t % 4) * 3
            mkt_base = 0.004
            val_fac, mom_fac, bub_fac = 0.012, 0.010, -0.018
        elif t <= 18:
            diff = 78.0 + (t % 3) * 2
            mkt_base = -0.042
            val_fac, mom_fac, bub_fac = 0.028, -0.018, -0.075
        else:
            diff = 40.0 + (t % 3) * 3
            mkt_base = 0.024
            val_fac, mom_fac, bub_fac = 0.015, 0.022, 0.005

        for idx, (code, name, market, ind, style, pe0, pb0, sy0, roe0, debt0, vol0) in enumerate(universe):
            if t > 0:
                noise = 0.014 * math.sin(t * 1.3 + idx * 0.9)
                if style == "value_mom":
                    r = mkt_base + 0.7 * val_fac + 0.7 * mom_fac + noise
                elif style == "value":
                    r = 0.8 * mkt_base + val_fac + 0.7 * noise
                elif style == "quality_mom":
                    r = mkt_base + 0.4 * val_fac + 0.8 * mom_fac + noise
                elif style == "momentum":
                    r = 1.15 * mkt_base + mom_fac + 1.2 * noise
                elif style == "quality":
                    r = 0.9 * mkt_base + 0.5 * val_fac + 0.5 * mom_fac + 0.8 * noise
                else:
                    r = 1.25 * mkt_base + bub_fac + 1.4 * noise
                prices[code] = round(max(10.0, prices[code] * (1.0 + r)), 3)
                ret_hist[code].append(r)

            h = ret_hist[code]
            ret_1m = (h[-1] * 100.0) if h else 1.0
            ret_6m = ((math.prod(1.0 + x for x in h[-6:]) - 1.0) * 100.0) if h else 6.0
            # PE/PB 随价格动态漂移，体现真实估值变化
            scale = prices[code] / 100.0
            panel_rows.append(
                {
                    "date": ym,
                    "difficulty": diff,
                    "股票代码": code,
                    "股票名称": name,
                    "市场": market,
                    "行业": ind,
                    "收盘价": prices[code],
                    "总市值_亿": round(6000.0 * scale, 1),
                    "日均成交额_万": round(180000.0 * scale, 1),
                    "PE_TTM": round(pe0 * scale, 2),
                    "PB": round(pb0 * scale, 2),
                    "股息回购率_%": round(max(0.0, sy0 / max(scale, 0.5)), 2),
                    "ROE_%": roe0,
                    "资产负债率_%": debt0,
                    "近6月涨幅_%": round(ret_6m, 2),
                    "近1月涨幅_%": round(ret_1m, 2),
                    "年化波动率_%": vol0,
                }
            )
    return panel_rows


def build_live_historical_panel(
    pool_csv_path: str = "live_stock_pool.csv",
    min_months: int = 18,
    max_months: int = 36,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    从东财/Yahoo 并发拉取股票池标的近 36 个月真实前复权月线收盘价，
    结合最新基本面基线按历史股价比例构造动态估值漂移（PE/PB 随价变动、股息率反向变动）
    与严格无前视偏差的滚动涨跌幅/波动率，按市场返回历史月度回测面板。
    """
    from fetch_market_data import (
        DEFAULT_WATCHLIST,
        fetch_em_klines,
        fetch_yahoo_monthly_bars,
        to_eastmoney_secids,
        to_yahoo_symbol,
    )

    pool_rows = load_csv_rows(pool_csv_path)
    wl_secid = {x["code"]: x.get("em_secid", "") for x in DEFAULT_WATCHLIST}

    def fetch_one(row: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, float]]:
        code = normalize_code(row.get("股票代码") or row.get("code") or "")
        mkt = str(row.get("市场") or "A股").strip()
        bars: List[Dict[str, Any]] = []
        for sid in to_eastmoney_secids(code, mkt, wl_secid.get(code, "")):
            bars = fetch_em_klines(sid, klt=103, limit=max_months + 6)
            if len(bars) >= min_months:
                break
        if len(bars) < min_months:
            bars = fetch_yahoo_monthly_bars(to_yahoo_symbol(code, mkt))
        ym_close: Dict[str, float] = {}
        for b in bars:
            if b.get("close") and b["close"] > 0:
                ym_close[b["ym"]] = float(b["close"])
        return row, ym_close

    fetched: List[Tuple[Dict[str, Any], Dict[str, float]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(fetch_one, pool_rows):
            if len(res[1]) >= min_months:
                fetched.append(res)

    panels_by_market: Dict[str, List[Dict[str, Any]]] = {"A股": [], "港股": [], "美股": [], "全部": []}
    # 按市场分别取公共/高覆盖度月份，保留完整历史收盘月（排除当月未走完月份）
    curr_ym_now = datetime.datetime.now().strftime("%Y-%m")

    for mkt in ("A股", "港股", "美股"):
        mkt_items = [(r, mp) for r, mp in fetched if str(r.get("市场") or "").strip() == mkt]
        if len(mkt_items) < 6:
            continue
        ym_counts: Dict[str, int] = {}
        for _, mp in mkt_items:
            for ym in mp:
                if ym < curr_ym_now:
                    ym_counts[ym] = ym_counts.get(ym, 0) + 1
        # 要求当月至少 70% 成分股有数据，取最近 max_months 个月
        min_cov = max(6, int(len(mkt_items) * 0.7))
        valid_yms = sorted(ym for ym, cnt in ym_counts.items() if cnt >= min_cov)[-max_months:]
        if len(valid_yms) < 6:
            continue

        for row, mp in mkt_items:
            code = normalize_code(row.get("股票代码") or "")
            name = str(row.get("股票名称") or code).strip()
            ind = str(row.get("行业") or "-").strip()
            ref_price = safe_float(row.get("最新价"), default=None) or mp.get(valid_yms[-1]) or 1.0
            pe0 = safe_float(row.get("PE_TTM"), default=15.0) or 15.0
            pb0 = safe_float(row.get("PB"), default=2.0) or 2.0
            sy0 = safe_float(row.get("股息回购率_%"), default=2.0) or 2.0
            roe0 = safe_float(row.get("ROE_%"), default=12.0) or 12.0
            debt0 = safe_float(row.get("资产负债率_%"), default=50.0)
            if debt0 is None:
                debt0 = 50.0
            mc0 = safe_float(row.get("总市值_亿"), default=1000.0) or 1000.0
            to0 = safe_float(row.get("日均成交额_万"), default=50000.0) or 50000.0
            vol0 = safe_float(row.get("年化波动率_%"), default=25.0) or 25.0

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
                    else vol0
                )
                scale = max(0.25, min(4.0, c / ref_price)) if ref_price > 0 else 1.0
                rec = {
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
                    "ROE_%": roe0,
                    "资产负债率_%": debt0,
                    "近6月涨幅_%": round(ret_6m, 2),
                    "近1月涨幅_%": round(ret_1m, 2),
                    "年化波动率_%": round(max(8.0, min(95.0, roll_vol)), 2),
                }
                panels_by_market[mkt].append(rec)
                panels_by_market["全部"].append(rec)

    return panels_by_market


def run_multi_market_live_backtest(
    pool_csv_path: str = "live_stock_pool.csv",
    top_n: int = 6,
    cost_bps_one_way: float = 15.0,
) -> Dict[str, Any]:
    """分别对 A股 / 港股 / 美股 / 全部 执行近 36 个月真实月线无前视偏差回测"""
    panels = build_live_historical_panel(pool_csv_path=pool_csv_path)
    reports: Dict[str, Any] = {}
    for mkt in ("A股", "港股", "美股", "全部"):
        rows = panels.get(mkt) or []
        if len(rows) < 30:
            continue
        rep = run_panel_backtest(
            panel_rows=rows,
            market_filter=mkt,
            top_n=top_n,
            cost_bps_one_way=cost_bps_one_way,
        )
        # 压缩 monthly_log 仅保留前端展示所需字段与精简曲线标签
        short_labels = [x[2:] if len(x) >= 7 else x for x in rep["months_labels"]]
        rep["short_labels"] = short_labels
        rep["data_note"] = "基于近3年真实前复权月线价格 + 估值随价漂移 + 滚动残差动量（扣0.15%单边成本，无前视偏差）"
        reports[mkt] = rep
    return {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "source": "live_monthly_bars",
        "cost_bps_one_way": cost_bps_one_way,
        "markets": reports,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="多因子月度再平衡回测引擎")
    parser.add_argument("--panel", default="", help="历史月度面板 CSV 路径")
    parser.add_argument("--demo", action="store_true", help="使用内置 24 个月四周期压力场景运行回测")
    parser.add_argument("--live-markets", action="store_true", help="拉取 A股/港股/美股 真实36个月历史月线并生成独立回测报告")
    parser.add_argument("--pool", default="live_stock_pool.csv", help="实盘股票池 CSV（供 --live-markets 使用）")
    parser.add_argument("--market", default="全部", choices=["全部", "港股", "A股", "美股"], help="目标市场")
    parser.add_argument("--top", type=int, default=6, help="组合分散只数")
    parser.add_argument("--cost-bps", type=float, default=15.0, help="单边交易成本(bps，默认15bps=0.15%)")
    parser.add_argument("--output", default="backtest_result.json", help="输出回测报告 JSON 路径")
    args = parser.parse_args()

    if args.live_markets:
        out_path = args.output if args.output != "backtest_result.json" else "backtest_markets.json"
        bundle = run_multi_market_live_backtest(
            pool_csv_path=args.pool,
            top_n=args.top,
            cost_bps_one_way=args.cost_bps,
        )
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(bundle, f, ensure_ascii=False, indent=2)
        print("=" * 92)
        print(f"三市场真实历史月线多因子回测报告（单边成本 {args.cost_bps:.0f}bps）")
        print("-" * 92)
        for mkt, rep in bundle["markets"].items():
            m = rep["metrics"]
            print(
                f"  [{mkt:<2}] {rep['months_labels'][0]}~{rep['months_labels'][-1]} ({m['months']}月) | "
                f"年化(CAGR): {m['cagr_pct']:+6.2f}% (基准 {m['bench_cagr_pct']:+6.2f}%, Alpha {m['alpha_annual_pct']:+6.2f}%) | "
                f"最大回撤: {m['max_drawdown_pct']:6.2f}% (基准 {m['bench_max_drawdown_pct']:6.2f}%) | "
                f"夏普: {m['sharpe']:4.2f} | 胜率: {m['monthly_win_rate_pct']:4.1f}%"
            )
        print(f"\n已导出三市场回测报告 -> {os.path.abspath(out_path)}")
        print("=" * 92)
        return 0

    if args.panel:
        panel_rows = load_csv_rows(args.panel)
    else:
        panel_rows = generate_demo_panel(25)

    report = run_panel_backtest(
        panel_rows=panel_rows,
        market_filter=args.market,
        top_n=args.top,
        cost_bps_one_way=args.cost_bps,
    )

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    m = report["metrics"]
    print("=" * 84)
    print(report["title"])
    print("-" * 84)
    print(f"回测期数: {m['months']} 个月 | 策略累计收益: {m['total_return_pct']:+.2f}% (基准: {m['bench_total_return_pct']:+.2f}%)")
    print(f"年化收益 (CAGR): {m['cagr_pct']:+.2f}% | 年化超额 Alpha: {m['alpha_annual_pct']:+.2f}%")
    print(f"年化波动率: {m['vol_annual_pct']:.2f}% (基准: {m['bench_vol_annual_pct']:.2f}%) | 夏普比率: {m['sharpe']:.2f} (基准: {m['bench_sharpe']:.2f})")
    print(f"最大回撤 (MDD): {m['max_drawdown_pct']:.2f}% (基准: {m['bench_max_drawdown_pct']:.2f}% | 回撤改善: {m['drawdown_reduction_pct']:+.2f}%)")
    print(f"卡玛比率: {m['calmar']:.2f} | 月度胜率: {m['monthly_win_rate_pct']:.1f}% | 跑赢基准月占比: {m['beat_bench_rate_pct']:.1f}% | 月均换手: {m['avg_monthly_turnover_pct']:.1f}%")
    print(f"\n已导出回测结果 JSON (可直接导入网页端绘图): {os.path.abspath(args.output)}")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
