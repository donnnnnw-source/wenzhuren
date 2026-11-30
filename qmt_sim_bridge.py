#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
国内 A 股券商 QMT / miniQMT (xtquant) 模拟盘对接桥接器
================================================================================
安全设计红线：
1. 严禁在代码中硬编码券商资金账号、密码或本机路径，全部通过环境变量读取：
     - QMT_USERDATA_PATH   : 券商 QMT/miniQMT 客户端 userdata_mini 路径（Windows）
     - QMT_SIM_ACCOUNT_ID  : 券商分配的【模拟资金账号】
     - QMT_ENV_MODE        : 必须显式设为 "SIMULATE"（代码级安全锁，防止误连实盘）
2. 默认运行在 --dry-run 预演模式，仅打印标准 QMT 委托指令；只有显式传入
   --execute-sim 且 QMT_ENV_MODE=SIMULATE 时，才会调用 xtquant 提交模拟委托。
3. 严格执行 A 股 100 股一手与自动跳过 10 万买不起 1 手的超高价股（如茅台）。

使用前准备（Windows 券商 QMT 模拟盘环境）：
  1. 向开户券商（如国金/华泰/银河/中泰/国信等）申请开通 QMT 模拟盘权限并登录极简版 miniQMT；
  2. 安装对应 Python 版本的 xtquant；
  3. 设置环境变量后先运行预演确认：
       set QMT_ENV_MODE=SIMULATE
       set QMT_USERDATA_PATH=D:\\券商QMT\\userdata_mini
       set QMT_SIM_ACCOUNT_ID=你的模拟账号
       python qmt_sim_bridge.py --input live_stock_pool.csv --capital 100000 --difficulty 60
  4. 核对委托无误后，追加 --execute-sim 执行模拟盘下单：
       python qmt_sim_bridge.py --input live_stock_pool.csv --capital 100000 --difficulty 60 --execute-sim
"""

import argparse
import os
import sys
import time
from typing import Any, Dict, List

from paper_trader import build_purchase_plan
from wen_factor_screener import load_csv_rows


def build_qmt_orders(
    csv_path: str,
    capital: float = 100000.0,
    difficulty: float = 60.0,
    top_n: int = 6,
    price_slippage_pct: float = 0.3,
) -> List[Dict[str, Any]]:
    """生成符合 A 股 100 股整手规则的标准 QMT 限价买入委托列表"""
    rows = load_csv_rows(csv_path)
    _, plan = build_purchase_plan(
        rows=rows,
        market="A股",
        difficulty=difficulty,
        capital=capital,
        top_n=top_n,
        allow_odd_lot=False,
        skip_unaffordable=True,
    )
    orders: List[Dict[str, Any]] = []
    for item in plan:
        shares = int(item.get("shares") or 0)
        price = float(item.get("price") or 0.0)
        if shares <= 0 or price <= 0:
            continue
        # 限价单小幅保护价（默认 +0.3% 防踏空，按 A 股最小变动价位 0.01 元取整）
        limit_price = round(price * (1.0 + price_slippage_pct / 100.0), 2)
        orders.append(
            {
                "stock_code": item["code"],
                "name": item["name"],
                "side": "BUY",
                "volume": shares,
                "last_price": round(price, 2),
                "limit_price": limit_price,
                "est_amount": round(shares * limit_price, 2),
                "signal": item["entry"]["signal"],
                "tp1_price": item["entry"]["tp1_price"],
                "stop_loss_price": item["entry"]["stop_loss_price"],
                "remark": f"MultiFactor_{item['entry']['signal']}",
            }
        )
    return orders


def submit_to_qmt_simulate(orders: List[Dict[str, Any]]) -> int:
    """连接本机/券商 miniQMT 模拟账户并提交模拟委托"""
    env_mode = os.environ.get("QMT_ENV_MODE", "").strip().upper()
    userdata_path = os.environ.get("QMT_USERDATA_PATH", "").strip()
    sim_account_id = os.environ.get("QMT_SIM_ACCOUNT_ID", "").strip()

    if env_mode != "SIMULATE":
        print("[安全拦截] 环境变量 QMT_ENV_MODE 必须显式设为 SIMULATE 才允许执行模拟下单！", file=sys.stderr)
        return 2
    if not userdata_path or not sim_account_id:
        print("[配置缺失] 请先设置环境变量 QMT_USERDATA_PATH 与 QMT_SIM_ACCOUNT_ID。", file=sys.stderr)
        return 2

    try:
        from xtquant.xttrader import XtQuantTrader
        from xtquant.xttype import StockAccount
        from xtquant import xtconstant
    except ImportError:
        print(
            "[环境提示] 当前机器未安装 xtquant（QMT 客户端仅支持 Windows 券商环境）。\n"
            "请先在 Windows 券商 miniQMT 环境中运行本脚本，或在 Mac 上使用 paper_trader.py 本地 10 万模拟盘。",
            file=sys.stderr,
        )
        return 3

    session_id = int(time.time()) % 1000000
    trader = XtQuantTrader(userdata_path, session_id)
    trader.start()
    connect_res = trader.connect()
    if connect_res != 0:
        print(f"[连接失败] 无法连接 miniQMT，返回码: {connect_res}", file=sys.stderr)
        return 4

    acc = StockAccount(sim_account_id, "STOCK")
    sub_res = trader.subscribe(acc)
    if sub_res != 0:
        print(f"[订阅失败] 无法订阅模拟账户，返回码: {sub_res}", file=sys.stderr)
        return 4

    print(f"[已连接 QMT 模拟盘] 开始提交 {len(orders)} 笔 A 股整手模拟委托...")
    for o in orders:
        order_id = trader.order_stock(
            acc,
            o["stock_code"],
            xtconstant.STOCK_BUY,
            o["volume"],
            xtconstant.FIX_PRICE,
            o["limit_price"],
            "MultiFactorSim",
            o["remark"],
        )
        print(
            f"  [已报单] {o['stock_code']} {o['name']} | 买入 {o['volume']} 股 @ ¥{o['limit_price']:.2f} "
            f"| 委托号: {order_id}"
        )
    trader.stop()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="A股券商 QMT / miniQMT 模拟盘对接桥接器")
    parser.add_argument("--input", default="live_stock_pool.csv", help="股票池 CSV 路径")
    parser.add_argument("--capital", type=float, default=100000.0, help="模拟总本金（默认 100000）")
    parser.add_argument("--difficulty", type=float, default=60.0, help="当前 A 股操作难度（默认 60）")
    parser.add_argument("--top", type=int, default=6, help="组合持股只数")
    parser.add_argument("--slippage", type=float, default=0.3, help="限价保护滑点 %（默认 0.3%）")
    parser.add_argument("--execute-sim", action="store_true", help="真正提交至 QMT 模拟盘（不加此参数则仅预演）")
    args = parser.parse_args()

    orders = build_qmt_orders(
        csv_path=args.input,
        capital=args.capital,
        difficulty=args.difficulty,
        top_n=args.top,
        price_slippage_pct=args.slippage,
    )

    total_est = sum(o["est_amount"] for o in orders)
    print("=" * 96)
    print(f"A 股 QMT 模拟盘委托清单 | 模式: {'执行模拟下单' if args.execute_sim else 'DRY-RUN 预演（未发送）'}")
    print(f"模拟本金: ¥{args.capital:,.0f} | 预计成交总额: ¥{total_est:,.2f} | 现金留存: ¥{args.capital - total_est:,.2f}")
    print("-" * 96)
    print(f"{'代码':<10} {'名称':<10} {'方向':<6} {'委托股数':>8} {'现价':>8} {'限价':>8} {'预计金额':>10} {'择时信号':<10} {'止盈/止损'}")
    print("-" * 96)
    for o in orders:
        print(
            f"{o['stock_code']:<10} {o['name']:<10} {o['side']:<6} {o['volume']:>8} "
            f"{o['last_price']:>8.2f} {o['limit_price']:>8.2f} {o['est_amount']:>10,.2f} "
            f"{o['signal']:<10} {o['tp1_price']:.2f}/{o['stop_loss_price']:.2f}"
        )
    print("=" * 96)

    if not args.execute_sim:
        print("提示：当前为 DRY-RUN 预演。确认配置好 Windows QMT 模拟盘环境变量后，加 --execute-sim 执行模拟委托。")
        return 0
    return submit_to_qmt_simulate(orders)


if __name__ == "__main__":
    raise SystemExit(main())
