#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文主任逻辑 · 10 万模拟实盘交易与买卖信号提醒引擎 (纯 Python 标准库版)
================================================================================
核心功能：
1. 默认模拟初始本金 100,000 元，支持按市场手数（A股 100 股、港股标准手数表、美股 1 股）
   精确计算组合建议买入股数、预计金额、预估手续费与现金缓冲。
2. 四大实盘信号提醒：
   - 择时买进信号（顺风直买 / 分批低吸 / 观察等待 + 参考低吸买点价）
   - 止盈信号提醒（+15% 分批止盈 1/2、+25% 强止盈落袋、最高价回撤 8% 移动止盈锁利）
   - 止损信号提醒（跌破成本 -8% 硬止损预警）
   - 止跌企稳提醒（价值安全边际标的回调后短线企稳翻红提示）
3. 完整模拟账户账本（sim_portfolio.json）：记录持仓成本、最高价、实时浮盈、已实现盈亏、
   累计收益率、胜率、最大回撤、历史净值曲线与全部交易流水。

用法示例：
  python3 paper_trader.py plan --input live_stock_pool.csv --market 港股 --difficulty 62 --capital 100000
  python3 paper_trader.py build --input live_stock_pool.csv --market 港股 --difficulty 62 --capital 100000
  python3 paper_trader.py refresh --input live_stock_pool.csv
  python3 paper_trader.py sell --code 00883.HK --ratio 0.5 --reason "分批止盈"
"""

import argparse
import csv
import datetime
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

from wen_factor_screener import (
    allocate_capped_inv_vol_weights,
    infer_market,
    load_csv_rows,
    normalize_code,
    normalize_industry_group,
    safe_float,
    screen_stocks,
)


# 常见港股每手股数表（未命中时默认按 100 股一手）
HK_LOT_SIZES: Dict[str, int] = {
    "00700.HK": 100,
    "09988.HK": 100,
    "03690.HK": 100,
    "01810.HK": 200,
    "00941.HK": 500,
    "00883.HK": 1000,
    "00939.HK": 1000,
    "01398.HK": 1000,
    "01088.HK": 500,
    "02318.HK": 500,
    "00005.HK": 400,
    "00388.HK": 100,
    "01299.HK": 200,
    "02020.HK": 200,
    "09999.HK": 100,
    "02388.HK": 500,
    "03988.HK": 1000,
    "01288.HK": 1000,
    "00857.HK": 2000,
    "00002.HK": 500,
    "00003.HK": 1000,
    "00006.HK": 500,
    "01024.HK": 100,
    "09618.HK": 50,
    "09633.HK": 200,
}

DEFAULT_SIGNAL_CONFIG: Dict[str, Any] = {
    "tp_mode": "tiered",           # v1: 梯度止盈 (+15%/+25%) + 移动止盈(8%) + 止损(-8%)
    "tp1_pct": 15.0,               # 梯度止盈一档：浮盈 >= +15% 提醒分批止盈 1/2
    "tp2_pct": 25.0,               # 梯度止盈二档：浮盈 >= +25% 提醒强止盈落袋
    "trailing_start_pct": 8.0,     # 盈利超过 +8% 后启动移动止盈监控
    "trailing_drawdown_pct": 8.0,  # 从持仓期间最高价回撤 >= 8% 触发移动止盈
    "stop_loss_pct": 8.0,          # 硬止损线：亏损 >= -8% 触发止损提醒
    "fee_rate": 0.0015,            # 模拟单边综合交易费率 0.15%（含佣金与印花税估算）
}

# v2 凸性止盈风控（经零前视偏差止盈灵敏度实验验证：不设盈利硬顶卖飞牛股，涨超12%后10%移动止盈锁利）
V2_SIGNAL_CONFIG: Dict[str, Any] = {
    "tp_mode": "trailing_only",
    "tp1_pct": 999.0,
    "tp2_pct": 999.0,
    "trailing_start_pct": 12.0,
    "trailing_drawdown_pct": 10.0,
    "stop_loss_pct": 8.0,
    "fee_rate": 0.0015,
}


# 市场币种与交易制度元数据（各市场独立核算本币，绝不混账）
MARKET_CURRENCY: Dict[str, Dict[str, Any]] = {
    "A股": {"market": "A股", "currency": "CNY", "symbol": "¥", "name": "人民币", "t_plus": 1, "default_ledger": "sim_portfolio.json"},
    "港股": {"market": "港股", "currency": "HKD", "symbol": "HK$", "name": "港币", "t_plus": 0, "default_ledger": "sim_portfolio_hk.json"},
    "美股": {"market": "美股", "currency": "USD", "symbol": "$", "name": "美元", "t_plus": 0, "default_ledger": "sim_portfolio_us.json"},
}


def get_market_currency(market: Optional[str]) -> Dict[str, Any]:
    m = (market or "A股").strip()
    return MARKET_CURRENCY.get(m, MARKET_CURRENCY["A股"])


def get_lot_size(code: str, market: str) -> int:
    c = normalize_code(code)
    mkt = infer_market(c, market)
    if mkt == "A股":
        return 100
    if mkt == "美股":
        return 1
    return HK_LOT_SIZES.get(c, 100)


def calc_buy_quantity(
    target_amount: float,
    price: Optional[float],
    code: str,
    market: str,
    fee_rate: float = 0.0015,
    allow_odd_lot: bool = False,
) -> Dict[str, Any]:
    """根据目标投入金额、现价与市场手数规则计算精确可买股数与预估金额"""
    lot_size = get_lot_size(code, market)
    if not price or price <= 0 or target_amount <= 0:
        return {
            "lot_size": lot_size,
            "shares": 0,
            "lots": 0,
            "is_odd_lot": False,
            "est_cost": 0.0,
            "fee": 0.0,
            "total_cash_needed": 0.0,
            "note": "缺少现价无法计算股数",
        }

    # 预留手续费后按每手股数向下取整
    usable = target_amount / (1.0 + max(0.0, fee_rate))
    lots = int(usable // (price * lot_size))
    shares = lots * lot_size
    is_odd_lot = False

    if shares == 0 and allow_odd_lot:
        odd_shares = int(usable // price)
        if odd_shares > 0:
            shares = odd_shares
            is_odd_lot = True

    est_cost = round(shares * price, 2)
    fee = round(est_cost * fee_rate, 2)
    total_needed = round(est_cost + fee, 2)

    sym = get_market_currency(infer_market(normalize_code(code), market))["symbol"]
    if shares == 0:
        min_one_lot = round(price * lot_size * (1.0 + fee_rate), 2)
        note = f"不足1手(1手={lot_size}股约需{sym}{min_one_lot:,.0f})"
    elif is_odd_lot:
        min_one_lot = round(price * lot_size, 0)
        note = f"碎股模拟({shares}股；整手需{sym}{min_one_lot:,.0f})"
    else:
        note = f"{lots}手 × {lot_size}股/手" if lot_size > 1 else f"{shares}股(美股1股起)"

    return {
        "lot_size": lot_size,
        "shares": shares,
        "lots": lots,
        "is_odd_lot": is_odd_lot,
        "est_cost": est_cost,
        "fee": fee,
        "total_cash_needed": total_needed,
        "note": note,
    }


def evaluate_entry_signal(
    stock: Dict[str, Any],
    difficulty: float,
    config: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    择时买进信号判断器（结合文主任操作难度 + 短中期涨跌位置 + 波动率与价值安全垫）：
    - 🟢 顺风直买：难度温和、未短线过热，直接按月度纪律建仓
    - 🟡 分批低吸：震荡/防御期或短线偏热，给出首仓比例与参考回调买点
    - 🟠 观察等待：高难度避险期或短线急跌动量转弱，等待企稳
    """
    cfg = {**DEFAULT_SIGNAL_CONFIG, **(config or {})}
    price = float(stock.get("price") or 0.0)
    ret_1m = float(stock.get("ret_1m") or 0.0)
    vol = float(stock.get("vol") or 25.0)
    val_z = float(stock.get("value_z", stock.get("valZ", 0.0)) or 0.0)
    mom_z = float(stock.get("momentum_z", stock.get("momZ", 0.0)) or 0.0)
    diff = float(difficulty)

    if diff >= 76:
        if val_z >= 0.5 and vol <= 26.0:
            signal = "分批低吸"
            level = "amber"
            first_batch_pct = 35
            ref_buy = round(price * 0.96, 3) if price > 0 else 0.0
            reason = "高难度避险期，但具备高价值低波安全垫，建议首仓35%回踩低吸"
        else:
            signal = "观察等待"
            level = "orange"
            first_batch_pct = 0
            ref_buy = round(price * 0.93, 3) if price > 0 else 0.0
            reason = "高难度避险窗口，暂缓主动进攻，等待波动收敛或回踩支撑"
    elif diff <= 30:
        if ret_1m >= 12.0:
            signal = "分批低吸"
            level = "amber"
            first_batch_pct = 50
            ref_buy = round(price * 0.96, 3) if price > 0 else 0.0
            reason = f"市场顺风但近1月已涨{ret_1m:.1f}%，防短线追高，建议先买50%等回踩补齐"
        else:
            signal = "顺风直买"
            level = "green"
            first_batch_pct = 100
            ref_buy = round(price, 3) if price > 0 else 0.0
            reason = "低难度顺风进攻期且短线位置温和，直接按目标仓位建仓"
    else:
        if ret_1m <= -8.0 and mom_z < -0.5:
            signal = "观察等待"
            level = "orange"
            first_batch_pct = 0
            ref_buy = round(price * 0.95, 3) if price > 0 else 0.0
            reason = f"近1月回撤{ret_1m:.1f}%且残差动量偏弱，等待右侧止跌信号"
        elif ret_1m >= 8.0:
            signal = "分批低吸"
            level = "amber"
            first_batch_pct = 50
            ref_buy = round(price * 0.96, 3) if price > 0 else 0.0
            reason = f"近1月涨幅{ret_1m:.1f}%偏热，首仓50%，回调约4%再补第二批"
        elif diff <= 55 and -5.0 < ret_1m < 8.0:
            signal = "顺风直买"
            level = "green"
            first_batch_pct = 100
            ref_buy = round(price, 3) if price > 0 else 0.0
            reason = "均衡复利期且股价处于平稳区间，可按月度纪律直接建仓"
        else:
            signal = "分批低吸"
            level = "amber"
            first_batch_pct = 50
            ref_buy = round(price * 0.97, 3) if price > 0 else 0.0
            reason = "震荡防御期，建议分2批建仓：先买50%，回踩约3%完成剩余配置"

    tp1_price = round(price * (1.0 + cfg["tp1_pct"] / 100.0), 3) if price > 0 else 0.0
    tp2_price = round(price * (1.0 + cfg["tp2_pct"] / 100.0), 3) if price > 0 else 0.0
    sl_price = round(price * (1.0 - cfg["stop_loss_pct"] / 100.0), 3) if price > 0 else 0.0

    return {
        "signal": signal,
        "level": level,
        "first_batch_pct": first_batch_pct,
        "ref_buy_price": ref_buy,
        "tp1_price": tp1_price,
        "tp2_price": tp2_price,
        "stop_loss_price": sl_price,
        "reason": reason,
    }


def evaluate_position_signal(
    pos: Dict[str, Any],
    quote: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    持仓止盈 / 移动止盈 / 止损 / 止跌企稳信号判定：
    优先级：触发止损 > 强止盈落袋 > 移动止盈锁利 > 分批止盈(1/2) > 止跌企稳信号 > 正常持有
    """
    cfg = {**DEFAULT_SIGNAL_CONFIG, **(config or {})}
    cost = float(pos.get("avg_cost") or 0.0)
    curr = float((quote or {}).get("price") or pos.get("current_price") or cost)
    peak = max(float(pos.get("peak_price") or cost), curr, cost)

    pnl_pct = ((curr / cost) - 1.0) * 100.0 if cost > 0 else 0.0
    peak_pnl_pct = ((peak / cost) - 1.0) * 100.0 if cost > 0 else 0.0
    dd_from_peak_pct = ((peak - curr) / peak) * 100.0 if peak > 0 else 0.0

    ret_1m = float((quote or {}).get("ret_1m", pos.get("ret_1m", 0.0)) or 0.0)
    ret_6m = float((quote or {}).get("ret_6m", pos.get("ret_6m", 0.0)) or 0.0)
    pe = safe_float((quote or {}).get("pe", pos.get("pe")), default=None)
    val_z = float((quote or {}).get("value_z", (quote or {}).get("valZ", pos.get("value_z", 0.0))) or 0.0)

    tp1_price = round(cost * (1.0 + cfg["tp1_pct"] / 100.0), 3)
    tp2_price = round(cost * (1.0 + cfg["tp2_pct"] / 100.0), 3)
    sl_price = round(cost * (1.0 - cfg["stop_loss_pct"] / 100.0), 3)
    trailing_stop_price = round(peak * (1.0 - cfg["trailing_drawdown_pct"] / 100.0), 3)

    sym = get_market_currency(pos.get("market") or infer_market(normalize_code(pos.get("code") or ""), ""))["symbol"]
    trailing_only = str(cfg.get("tp_mode") or "tiered") == "trailing_only" or float(cfg.get("tp1_pct") or 15.0) >= 999.0
    if pnl_pct <= -cfg["stop_loss_pct"]:
        signal = "触发止损"
        category = "stop_loss"
        level = "red"
        action_hint = "建议严格执行风控止损（清仓或减仓70%+），保护本金"
    elif (not trailing_only) and pnl_pct >= cfg["tp2_pct"]:
        signal = "强止盈落袋"
        category = "take_profit"
        level = "green"
        action_hint = f"浮盈达{pnl_pct:+.1f}%（≥+{cfg['tp2_pct']:.0f}%），建议落袋70%~100%锁定收益"
    elif peak_pnl_pct >= cfg["trailing_start_pct"] and dd_from_peak_pct >= cfg["trailing_drawdown_pct"]:
        signal = "移动止盈锁利"
        category = "take_profit"
        level = "amber"
        action_hint = f"较最高价{sym}{peak:.2f}已回撤{dd_from_peak_pct:.1f}%，触发移动止盈保护利润"
    elif (not trailing_only) and pnl_pct >= cfg["tp1_pct"]:
        signal = "分批止盈(1/2)"
        category = "take_profit"
        level = "green"
        action_hint = f"浮盈达{pnl_pct:+.1f}%（≥+{cfg['tp1_pct']:.0f}%），建议先止盈一半，余仓跟踪移动止盈"
    elif (pnl_pct <= -3.0 or ret_6m <= -5.0) and ret_1m >= -1.0 and (val_z >= 0.2 or (pe is not None and 0 < pe <= 15.0)):
        signal = "止跌企稳信号"
        category = "stabilize"
        level = "blue"
        action_hint = "估值具备安全垫且近1月跌幅收窄/翻红，出现止跌企稳特征，可持有观察或小幅补仓"
    else:
        signal = "正常持有"
        category = "hold"
        level = "muted"
        if trailing_only:
            action_hint = f"v2凸性持有（不设盈利硬顶 · 盈利≥+{cfg['trailing_start_pct']:.0f}%后启用{cfg['trailing_drawdown_pct']:.0f}%移动止盈 / 止损{sym}{sl_price:.2f}）"
        else:
            action_hint = f"距一档止盈({sym}{tp1_price:.2f}) / 硬止损({sym}{sl_price:.2f})均处于安全区间"

    return {
        "signal": signal,
        "category": category,
        "level": level,
        "current_price": round(curr, 3),
        "peak_price": round(peak, 3),
        "pnl_pct": round(pnl_pct, 2),
        "peak_pnl_pct": round(peak_pnl_pct, 2),
        "dd_from_peak_pct": round(dd_from_peak_pct, 2),
        "tp1_price": tp1_price,
        "tp2_price": tp2_price,
        "stop_loss_price": sl_price,
        "trailing_stop_price": trailing_stop_price,
        "action_hint": action_hint,
    }


def create_empty_portfolio(
    initial_capital: float = 100000.0,
    config: Optional[Dict[str, Any]] = None,
    market: str = "A股",
    strategy_version: str = "v1",
) -> Dict[str, Any]:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    mc = get_market_currency(market)
    ver = "v2" if str(strategy_version).lower() == "v2" else "v1"
    base_cfg = V2_SIGNAL_CONFIG if ver == "v2" else DEFAULT_SIGNAL_CONFIG
    return {
        "strategy_version": ver,
        "market": mc["market"],
        "currency": mc["currency"],
        "currency_symbol": mc["symbol"],
        "created_at": now,
        "updated_at": now,
        "initial_capital": round(float(initial_capital), 2),
        "cash": round(float(initial_capital), 2),
        "realized_pnl": 0.0,
        "total_fees": 0.0,
        "config": {**base_cfg, **(config or {})},
        "positions": {},
        "trades": [],
        "equity_curve": [{"date": now[:10], "equity": round(float(initial_capital), 2), "return_pct": 0.0}],
    }


def compute_portfolio_summary(portfolio: Dict[str, Any]) -> Dict[str, Any]:
    init_cap = float(portfolio.get("initial_capital") or 100000.0)
    cash = float(portfolio.get("cash") or 0.0)
    market_val = 0.0
    unrealized_pnl = 0.0
    signals_summary = {"stop_loss": 0, "take_profit": 0, "stabilize": 0, "hold": 0}

    pos_list = []
    cfg = portfolio.get("config") or DEFAULT_SIGNAL_CONFIG
    for code, p in portfolio.get("positions", {}).items():
        shares = int(p.get("shares") or 0)
        if shares <= 0:
            continue
        sig = evaluate_position_signal(p, config=cfg)
        mv = round(shares * sig["current_price"], 2)
        cost_val = round(shares * float(p.get("avg_cost") or 0.0), 2)
        pnl_amt = round(mv - cost_val, 2)
        market_val += mv
        unrealized_pnl += pnl_amt
        signals_summary[sig["category"]] = signals_summary.get(sig["category"], 0) + 1
        pos_list.append({**p, **sig, "market_value": mv, "cost_value": cost_val, "pnl_amount": pnl_amt})

    total_equity = round(cash + market_val, 2)
    total_pnl = round(total_equity - init_cap, 2)
    total_ret_pct = round((total_pnl / init_cap) * 100.0, 2) if init_cap > 0 else 0.0

    # 统计已平仓交易胜率
    sell_trades = [t for t in portfolio.get("trades", []) if t.get("side") == "SELL"]
    win_trades = sum(1 for t in sell_trades if float(t.get("realized_pnl") or 0.0) > 0)
    win_rate = round((win_trades / len(sell_trades)) * 100.0, 1) if sell_trades else 0.0

    # 计算模拟净值最大回撤
    curve = portfolio.get("equity_curve") or [{"equity": init_cap}]
    peak_eq = curve[0]["equity"]
    max_dd = 0.0
    for pt in curve:
        eq = float(pt["equity"])
        if eq > peak_eq:
            peak_eq = eq
        dd = ((eq / peak_eq) - 1.0) * 100.0 if peak_eq > 0 else 0.0
        if dd < max_dd:
            max_dd = dd

    pf_market = portfolio.get("market")
    if not pf_market and pos_list:
        pf_market = pos_list[0].get("market") or "A股"
    mc = get_market_currency(pf_market or "A股")
    return {
        "market": mc["market"],
        "currency": portfolio.get("currency") or mc["currency"],
        "currency_symbol": portfolio.get("currency_symbol") or mc["symbol"],
        "initial_capital": round(init_cap, 2),
        "cash": round(cash, 2),
        "market_value": round(market_val, 2),
        "total_equity": total_equity,
        "position_pct": round((market_val / total_equity) * 100.0, 1) if total_equity > 0 else 0.0,
        "total_pnl": total_pnl,
        "total_return_pct": total_ret_pct,
        "unrealized_pnl": round(unrealized_pnl, 2),
        "realized_pnl": round(float(portfolio.get("realized_pnl") or 0.0), 2),
        "total_fees": round(float(portfolio.get("total_fees") or 0.0), 2),
        "sell_count": len(sell_trades),
        "win_rate_pct": win_rate,
        "max_drawdown_pct": round(max_dd, 2),
        "signals_summary": signals_summary,
        "positions": pos_list,
    }


def record_equity_snapshot(portfolio: Dict[str, Any], label: Optional[str] = None) -> None:
    summary = compute_portfolio_summary(portfolio)
    dt = label or datetime.datetime.now().strftime("%Y-%m-%d")
    curve = portfolio.setdefault("equity_curve", [])
    point = {"date": dt, "equity": summary["total_equity"], "return_pct": summary["total_return_pct"]}
    if curve and curve[-1]["date"] == dt:
        curve[-1] = point
    else:
        curve.append(point)
    portfolio["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")


def execute_buy(
    portfolio: Dict[str, Any],
    code: str,
    name: str,
    market: str,
    industry: str,
    price: float,
    shares: int,
    reason: str = "多因子建仓",
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """执行模拟买入：校验可用现金、更新加权成本与持仓最高价、记录交易流水"""
    code = normalize_code(code)
    if shares <= 0 or price <= 0:
        return None
    fee_rate = float(portfolio.get("config", {}).get("fee_rate", 0.0015))
    gross = round(shares * price, 2)
    fee = round(gross * fee_rate, 2)
    total_cost = round(gross + fee, 2)
    if total_cost > float(portfolio["cash"]) + 1e-6:
        # 现金不足时按手数自动缩减至可买最大手数
        lot = get_lot_size(code, market)
        max_lots = int((float(portfolio["cash"]) / (1.0 + fee_rate)) // (price * lot))
        shares = max_lots * lot
        if shares <= 0:
            return None
        gross = round(shares * price, 2)
        fee = round(gross * fee_rate, 2)
        total_cost = round(gross + fee, 2)

    portfolio["cash"] = round(float(portfolio["cash"]) - total_cost, 2)
    portfolio["total_fees"] = round(float(portfolio.get("total_fees") or 0.0) + fee, 2)

    positions = portfolio.setdefault("positions", {})
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    if code in positions and positions[code]["shares"] > 0:
        old = positions[code]
        old_sh = int(old["shares"])
        new_sh = old_sh + shares
        new_cost = (old_sh * float(old["avg_cost"]) + gross) / new_sh
        old["shares"] = new_sh
        old["avg_cost"] = round(new_cost, 4)
        old["current_price"] = round(price, 3)
        old["peak_price"] = round(max(float(old.get("peak_price") or price), price), 3)
    else:
        meta = extra_meta or {}
        positions[code] = {
            "code": code,
            "name": name,
            "market": market,
            "industry": industry,
            "shares": shares,
            "avg_cost": round(price, 4),
            "current_price": round(price, 3),
            "peak_price": round(price, 3),
            "buy_date": now[:10],
            "last_quote_date": now[:10],
            "pe": meta.get("pe"),
            "value_z": meta.get("value_z", 0.0),
            "ret_1m": meta.get("ret_1m", 0.0),
            "ret_6m": meta.get("ret_6m", 0.0),
        }

    trade = {
        "time": now,
        "side": "BUY",
        "code": code,
        "name": name,
        "market": market,
        "price": round(price, 3),
        "shares": shares,
        "amount": gross,
        "fee": fee,
        "realized_pnl": 0.0,
        "reason": reason,
    }
    portfolio.setdefault("trades", []).append(trade)
    record_equity_snapshot(portfolio)
    return trade


def execute_sell(
    portfolio: Dict[str, Any],
    code: str,
    ratio: float = 1.0,
    price: Optional[float] = None,
    reason: str = "信号卖出",
) -> Optional[Dict[str, Any]]:
    """执行模拟卖出（支持减半止盈 ratio=0.5 或全清 ratio=1.0）"""
    code = normalize_code(code)
    positions = portfolio.get("positions", {})
    if code not in positions or int(positions[code]["shares"]) <= 0:
        return None
    pos = positions[code]
    curr_shares = int(pos["shares"])
    sell_price = float(price if (price and price > 0) else pos["current_price"])
    lot = get_lot_size(code, pos["market"])

    if ratio >= 0.999:
        sell_shares = curr_shares
    else:
        raw_sell = int(curr_shares * max(0.0, ratio))
        sell_shares = (raw_sell // lot) * lot if lot > 1 else raw_sell
        if sell_shares <= 0:
            sell_shares = min(curr_shares, lot)

    fee_rate = float(portfolio.get("config", {}).get("fee_rate", 0.0015))
    gross = round(sell_shares * sell_price, 2)
    fee = round(gross * fee_rate, 2)
    net_in = round(gross - fee, 2)
    realized = round((sell_price - float(pos["avg_cost"])) * sell_shares - fee, 2)

    portfolio["cash"] = round(float(portfolio["cash"]) + net_in, 2)
    portfolio["realized_pnl"] = round(float(portfolio.get("realized_pnl") or 0.0) + realized, 2)
    portfolio["total_fees"] = round(float(portfolio.get("total_fees") or 0.0) + fee, 2)

    remain = curr_shares - sell_shares
    if remain <= 0:
        del positions[code]
    else:
        pos["shares"] = remain
        pos["current_price"] = round(sell_price, 3)

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    trade = {
        "time": now,
        "side": "SELL",
        "code": code,
        "name": pos["name"],
        "market": pos["market"],
        "price": round(sell_price, 3),
        "shares": sell_shares,
        "amount": gross,
        "fee": fee,
        "realized_pnl": realized,
        "reason": reason,
    }
    portfolio.setdefault("trades", []).append(trade)
    record_equity_snapshot(portfolio)
    return trade


def apply_ex_dividend_adjustment(
    portfolio: Dict[str, Any],
    code: str,
    prev_book_price: float,
    ex_ref_price: float,
    today_str: str,
    live_price: Optional[float] = None,
    chg_pct: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """
    自动识别并记账现金分红除权事件（防止高息股除权缺口触发 -8% 硬止损冤杀，同时把现金红利入账）：
    校验条件：
      1. 同一只标的同一交易日幂等（仅入账一次），且上一记录价来自更早的交易日；
      2. 除权参考价较账本昨收向下跳空 1.5% ~ 25%；
      3. 若提供现价与交易所官方涨跌幅 chg_pct，交叉校验 (live/ex_ref - 1)*100 与 chg_pct 误差 <= 1.2%，
         铁证确认交易所已按 ex_ref_price 除权计价而非真实暴跌。
    """
    code = normalize_code(code)
    positions = portfolio.get("positions", {})
    if code not in positions:
        return None
    pos = positions[code]
    shares = int(pos.get("shares") or 0)
    if shares <= 0 or prev_book_price <= 0 or ex_ref_price <= 0:
        return None
    if pos.get("last_ex_div_date") == today_str:
        return None
    last_q_date = str(pos.get("last_quote_date") or pos.get("buy_date") or "")
    if last_q_date and last_q_date >= today_str:
        return None

    gap = prev_book_price - ex_ref_price
    gap_pct = gap / prev_book_price
    if gap <= 0 or gap_pct < 0.015 or gap_pct > 0.25:
        return None

    if live_price is not None and live_price > 0:
        calc_chg = ((live_price / ex_ref_price) - 1.0) * 100.0
        if abs(calc_chg) > 20.0:
            return None
        if chg_pct is not None and abs(calc_chg - float(chg_pct)) > 1.2:
            return None

    div_per_share = round(gap, 4)
    cash_div = round(div_per_share * shares, 2)
    if cash_div <= 0:
        return None

    portfolio["cash"] = round(float(portfolio.get("cash") or 0.0) + cash_div, 2)
    portfolio["realized_pnl"] = round(float(portfolio.get("realized_pnl") or 0.0) + cash_div, 2)
    pos["avg_cost"] = round(max(0.01, float(pos.get("avg_cost") or ex_ref_price) - div_per_share), 4)
    pos["peak_price"] = round(max(0.01, float(pos.get("peak_price") or ex_ref_price) - div_per_share), 3)
    pos["last_ex_div_date"] = today_str

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    trade = {
        "time": now,
        "side": "DIVIDEND",
        "code": code,
        "name": pos.get("name", code),
        "market": pos.get("market", portfolio.get("market", "A股")),
        "price": round(div_per_share, 4),
        "shares": shares,
        "amount": cash_div,
        "fee": 0.0,
        "realized_pnl": cash_div,
        "reason": f"除权派息自动入账(每股{div_per_share:.3f}，同步下调成本/最高价防误止损)",
    }
    portfolio.setdefault("trades", []).append(trade)
    return trade


def refresh_portfolio_prices(
    portfolio: Dict[str, Any],
    quote_rows: List[Dict[str, Any]],
    snapshot_label: Optional[str] = None,
) -> Dict[str, Any]:
    """用最新行情 CSV 刷新全部持仓现价、最高价及止盈/止损/止跌信号，并追加净值点"""
    quote_map: Dict[str, Dict[str, Any]] = {}
    for r in quote_rows:
        code = normalize_code(r.get("股票代码") or r.get("code") or "")
        if not code:
            continue
        p = safe_float(r.get("最新价") or r.get("现价") or r.get("price"))
        if p and p > 0:
            quote_map[code] = {
                "price": p,
                "pe": safe_float(r.get("PE_TTM") or r.get("pe")),
                "ret_1m": safe_float(r.get("近1月涨幅_%") or r.get("ret_1m"), default=0.0) or 0.0,
                "ret_6m": safe_float(r.get("近6月涨幅_%") or r.get("ret_6m"), default=0.0) or 0.0,
            }

    for code, pos in portfolio.get("positions", {}).items():
        if code in quote_map:
            q = quote_map[code]
            pos["current_price"] = round(q["price"], 3)
            pos["peak_price"] = round(max(float(pos.get("peak_price") or q["price"]), q["price"]), 3)
            pos["pe"] = q.get("pe")
            pos["ret_1m"] = q.get("ret_1m", 0.0)
            pos["ret_6m"] = q.get("ret_6m", 0.0)

    record_equity_snapshot(portfolio, label=snapshot_label)
    return compute_portfolio_summary(portfolio)


def build_purchase_plan(
    rows: List[Dict[str, Any]],
    market: str = "全部",
    difficulty: float = 58.0,
    capital: float = 100000.0,
    top_n: int = 6,
    config: Optional[Dict[str, Any]] = None,
    allow_odd_lot: bool = False,
    skip_unaffordable: bool = False,
    strategy_version: str = "v1",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    生成模拟本金的选股 + 精确购买数量 + 择时买进 + 止盈止损位完整清单（支持 v1 基准与 v2 挑战者策略）。
    """
    ver = "v2" if str(strategy_version).lower() == "v2" else "v1"
    cfg = {**(V2_SIGNAL_CONFIG if ver == "v2" else DEFAULT_SIGNAL_CONFIG), **(config or {})}
    max_single_w = 0.20
    regime, ranked, _ = screen_stocks(
        rows=rows,
        market_filter=market,
        difficulty=difficulty,
        top_n=top_n,
        total_capital=capital,
        monthly_cashflow=0.0,
        max_single_weight=max_single_w,
        max_industry_count=2,
        strategy_version=ver,
    )

    if skip_unaffordable and not allow_odd_lot:
        target_pos = float(regime["target_position"])
        max_single_budget = capital * min(target_pos, max_single_w)
        selected: List[Dict[str, Any]] = []
        ind_counter: Dict[str, int] = {}
        for c in ranked:
            if len(selected) >= top_n:
                break
            price = c.get("price")
            if not price or price <= 0:
                continue
            lot = get_lot_size(c["code"], c["market"])
            min_one_lot = price * lot * (1.0 + cfg["fee_rate"])
            # 1 手门槛超过单票最大允许资金，真实账户买不起 1 手，自动顺延
            if min_one_lot > max_single_budget:
                continue
            ind = normalize_industry_group(c.get("industry") or "-")
            if ind != "-" and ind_counter.get(ind, 0) >= 2:
                continue
            selected.append(dict(c))
            ind_counter[ind] = ind_counter.get(ind, 0) + 1

        eq_weights = allocate_capped_inv_vol_weights(
            [c["vol"] for c in selected],
            max_single_weight=max_single_w,
            target_position=target_pos,
        )
        for c, w_eq in zip(selected, eq_weights):
            w_total = w_eq * target_pos
            c["action"] = "入选组合"
            c["weight_in_total_%"] = round(w_total * 100.0, 2)
            c["target_amount"] = round(capital * w_total, 2)
    else:
        selected = [c for c in ranked if c["action"] == "入选组合"]

    plan = []
    for c in selected:
        qty = calc_buy_quantity(
            target_amount=c["target_amount"],
            price=c.get("price"),
            code=c["code"],
            market=c["market"],
            fee_rate=cfg["fee_rate"],
            allow_odd_lot=allow_odd_lot,
        )
        # 若顺延筛选后某只恰好略差几百元凑够 1 手且不超过单票上限，补足为 1 手确保真实入选
        if skip_unaffordable and not allow_odd_lot and qty["shares"] == 0 and c.get("price"):
            lot = get_lot_size(c["code"], c["market"])
            one_lot_cash = round(c["price"] * lot * (1.0 + cfg["fee_rate"]), 2)
            if one_lot_cash <= capital * max_single_w:
                qty = calc_buy_quantity(one_lot_cash + 1.0, c["price"], c["code"], c["market"], cfg["fee_rate"], False)
        entry = evaluate_entry_signal(c, difficulty=difficulty, config=cfg)
        plan.append({**c, **qty, "entry": entry})
    return regime, plan


def main() -> int:
    parser = argparse.ArgumentParser(description="文主任 10 万模拟实盘与买卖信号提醒引擎")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("plan", "build"):
        p = sub.add_parser(name, help="生成买入计划或直接一键模拟建仓")
        p.add_argument("--input", default="live_stock_pool.csv")
        p.add_argument("--market", default="港股", choices=["全部", "港股", "A股", "美股"])
        p.add_argument("--difficulty", type=float, default=62.0)
        p.add_argument("--capital", type=float, default=100000.0)
        p.add_argument("--top", type=int, default=6)
        p.add_argument("--allow-odd-lot", action="store_true", help="单票预算不足一手时允许碎股模拟")
        p.add_argument("--skip-unaffordable", action="store_true", help="严格整手模式下自动顺延跳过买不起1手的超高价股")
        p.add_argument("--version", default="v1", choices=["v1", "v2"], help="策略版本（v1 现行基准 / v2 升级挑战者）")
        p.add_argument("--ledger", default="sim_portfolio.json")

    p_ref = sub.add_parser("refresh", help="用最新行情刷新模拟持仓与止盈/止损/止跌信号")
    p_ref.add_argument("--input", default="live_stock_pool.csv")
    p_ref.add_argument("--ledger", default="sim_portfolio.json")

    p_sell = sub.add_parser("sell", help="按信号执行模拟卖出")
    p_sell.add_argument("--code", required=True)
    p_sell.add_argument("--ratio", type=float, default=1.0)
    p_sell.add_argument("--price", type=float, default=0.0)
    p_sell.add_argument("--reason", default="按信号卖出")
    p_sell.add_argument("--ledger", default="sim_portfolio.json")

    args = parser.parse_args()

    if args.cmd in ("plan", "build"):
        rows = load_csv_rows(args.input)
        ver = getattr(args, "version", "v1")
        regime, plan = build_purchase_plan(
            rows=rows, market=args.market, difficulty=args.difficulty,
            capital=args.capital, top_n=args.top, allow_odd_lot=args.allow_odd_lot,
            skip_unaffordable=args.skip_unaffordable, strategy_version=ver,
        )
        mc = get_market_currency(args.market)
        sym = mc["symbol"]
        print("=" * 100)
        print(f"多因子模拟建仓 [{ver.upper()}] | 市场: {args.market} ({mc['currency']}) | 本金: {sym}{args.capital:,.0f} | 难度: {args.difficulty:.0f} ({regime['regime']})")
        print(f"{'代码':<10} {'名称':<12} {'现价':>8} {'建议股数':>8} {'预计金额':>10} {'择时信号':<10} {'参考买点':>8} {'一档止盈':>8} {'硬止损位':>8}")
        print("-" * 100)
        for item in plan:
            e = item["entry"]
            tp_disp = "移动止盈" if ver == "v2" else f"{e['tp1_price']:>8.2f}"
            print(
                f"{item['code']:<10} {item['name']:<12} {item.get('price') or 0:>8.2f} {item['shares']:>8} "
                f"{item['est_cost']:>10,.0f} {e['signal']:<10} {e['ref_buy_price']:>8.2f} "
                f"{tp_disp:>8} {e['stop_loss_price']:>8.2f}"
            )
        if args.cmd == "build":
            pf = create_empty_portfolio(args.capital, market=args.market, strategy_version=ver)
            for item in plan:
                if item["shares"] > 0 and item.get("price"):
                    execute_buy(
                        pf, item["code"], item["name"], item["market"], item["industry"],
                        item["price"], item["shares"], reason=f"{ver.upper()}模拟建仓({item['entry']['signal']})",
                        extra_meta=item,
                    )
            with open(args.ledger, "w", encoding="utf-8") as f:
                json.dump(pf, f, ensure_ascii=False, indent=2)
            s = compute_portfolio_summary(pf)
            print("-" * 100)
            print(f"已完成模拟建仓 -> {os.path.abspath(args.ledger)} | 持仓市值: {sym}{s['market_value']:,.2f} | 剩余现金: {sym}{s['cash']:,.2f}")
        print("=" * 100)
        return 0

    if not os.path.exists(args.ledger):
        raise FileNotFoundError(f"未找到模拟账本: {args.ledger}，请先运行 build 建仓。")
    with open(args.ledger, "r", encoding="utf-8") as f:
        pf = json.load(f)

    if args.cmd == "refresh":
        rows = load_csv_rows(args.input)
        summary = refresh_portfolio_prices(pf, rows)
        sym = summary["currency_symbol"]
        with open(args.ledger, "w", encoding="utf-8") as f:
            json.dump(pf, f, ensure_ascii=False, indent=2)
        print(f"[{summary['market']}] 总资产: {sym}{summary['total_equity']:,.2f} | 累计收益: {sym}{summary['total_pnl']:+,.2f} ({summary['total_return_pct']:+.2f}%) | 信号统计: {summary['signals_summary']}")
        for p in summary["positions"]:
            print(f"  {p['code']} {p['name']} | 成本:{p['avg_cost']} 现价:{p['current_price']} 盈亏:{p['pnl_pct']:+.2f}% | [{p['signal']}] {p['action_hint']}")
    elif args.cmd == "sell":
        tr = execute_sell(pf, args.code, ratio=args.ratio, price=args.price or None, reason=args.reason)
        with open(args.ledger, "w", encoding="utf-8") as f:
            json.dump(pf, f, ensure_ascii=False, indent=2)
        print(f"已执行模拟卖出: {tr}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
