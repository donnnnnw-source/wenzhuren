#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A 股盘中实时监控与 20 万模拟盘自主买卖引擎 (纯 Python 标准库版)
================================================================================
核心功能：
1. 单次批量 HTTP 请求（ulist.np/get）毫秒级拉取沪深 300 大盘与全部候选池/持仓实时行情，
   适合盘中高频轮询（每 5 / 15 / 30 分钟），不易触发限频。
2. 严格遵守 A 股真实交易制度：
   - T+1 约束：当日买入标的当日不可卖出，次日才可执行止盈/止损卖出；
   - 100 股整手约束：所有自主买入/卖出严格按 100 股整数倍；
   - 防重复分批止盈：触发 +15% 一档分批止盈卖出一半后自动打标 tp1_taken，避免重复减半；
   - 单票总仓 <= 20%、单行业 <= 2 只。
3. 自主交易纪律：
   - 卖出侧：硬止损(-8%清仓) > 强止盈(+25%清仓) > 移动止盈(最高价回撤>=8%锁利) > 一档分批止盈(+15%卖一半)
   - 买入侧：当股票仓位低于目标仓位 10% 以上且非高难度避险期，对出现「顺风直买」或
     「回调触及参考低吸买点 / 止跌企稳」的高分候选股按 100 股一手自主建仓或补仓。
4. 自动输出结构化巡检日志至 monitor_log.md，并更新 sim_portfolio.json。

用法示例：
  python3 auto_monitor_trader.py --once                         # 立即执行一次实时巡检与自主交易
  python3 auto_monitor_trader.py --once --dry-run               # 仅预演监控与信号决策，不改账本
  python3 auto_monitor_trader.py --watch --interval 300         # 交易时段每 5 分钟持续自动盯盘
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from fetch_market_data import DEFAULT_WATCHLIST, fetch_em_batch_quotes, http_get_json
from paper_trader import (
    MARKET_CURRENCY,
    apply_ex_dividend_adjustment,
    calc_buy_quantity,
    compute_portfolio_summary,
    create_empty_portfolio,
    evaluate_entry_signal,
    evaluate_position_signal,
    execute_buy,
    execute_sell,
    get_lot_size,
    get_market_currency,
    record_equity_snapshot,
)
from wen_factor_screener import (
    MARKET_PRESETS,
    load_csv_rows,
    normalize_code,
    normalize_industry_group,
    screen_stocks,
)

try:
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None  # type: ignore


MARKET_MONITOR_CONFIG: Dict[str, Dict[str, Any]] = {
    "A股": {
        "market": "A股",
        "ledger": "sim_portfolio.json",
        "log": "monitor_log.md",
        "v2_ledger": "sim_portfolio_v2_a.json",
        "v2_log": "monitor_log_v2_a.md",
        "index_secid": "1.000300",
        "index_name": "沪深300",
        "yahoo_index": None,
        "t_plus_1": True,
        "default_capital": 200000.0,
        "currency": "CNY",
        "symbol": "¥",
    },
    "港股": {
        "market": "港股",
        "ledger": "sim_portfolio_hk.json",
        "log": "monitor_log_hk.md",
        "v2_ledger": "sim_portfolio_v2_hk.json",
        "v2_log": "monitor_log_v2_hk.md",
        "index_secid": "100.HSI",
        "index_name": "恒生指数",
        "yahoo_index": "^HSI",
        "t_plus_1": False,
        "default_capital": 200000.0,
        "currency": "HKD",
        "symbol": "HK$",
    },
    "美股": {
        "market": "美股",
        "ledger": "sim_portfolio_us.json",
        "log": "monitor_log_us.md",
        "v2_ledger": "sim_portfolio_v2_us.json",
        "v2_log": "monitor_log_v2_us.md",
        "index_secid": "100.SPX",
        "index_name": "标普500",
        "yahoo_index": "^GSPC",
        "t_plus_1": False,
        "default_capital": 200000.0,
        "currency": "USD",
        "symbol": "$",
    },
}


def _to_us_eastern(now: Optional[datetime.datetime] = None) -> datetime.datetime:
    """将本地时间或带时区时间精确转换为美东时间（自动适配夏令/冬令时）"""
    dt = now or datetime.datetime.now().astimezone()
    if dt.tzinfo is None:
        dt = dt.astimezone()
    if ZoneInfo is not None:
        try:
            return dt.astimezone(ZoneInfo("America/New_York"))
        except Exception:
            pass
    # 兜底：美东夏令时大致 3 月中旬至 11 月初为 UTC-4，其余为 UTC-5
    utc_dt = dt.astimezone(datetime.timezone.utc)
    offset_hours = -4 if 4 <= utc_dt.month <= 10 else -5
    return utc_dt.astimezone(datetime.timezone(datetime.timedelta(hours=offset_hours)))


def is_a_share_trading_time(now: Optional[datetime.datetime] = None) -> bool:
    """判断当前是否处于 A 股连续竞价交易时段（周一至周五 09:30-11:30, 13:00-15:00）"""
    dt = now or datetime.datetime.now()
    if dt.weekday() >= 5:
        return False
    hm = dt.hour * 100 + dt.minute
    return (930 <= hm <= 1130) or (1300 <= hm <= 1500)


def is_market_trading_time(market: str, now: Optional[datetime.datetime] = None) -> bool:
    """判断指定市场（A股 / 港股 / 美股）当前是否处于常规交易时段"""
    if market == "A股":
        return is_a_share_trading_time(now)
    if market == "港股":
        dt = now or datetime.datetime.now()
        if dt.weekday() >= 5:
            return False
        hm = dt.hour * 100 + dt.minute
        return (930 <= hm <= 1200) or (1300 <= hm <= 1600)
    if market == "美股":
        et = _to_us_eastern(now)
        if et.weekday() >= 5:
            return False
        hm = et.hour * 100 + et.minute
        return 930 <= hm <= 1600
    return False


def is_market_eod_buy_window(market: str, now: Optional[datetime.datetime] = None) -> bool:
    """
    判断指定市场是否处于收盘前 20 分钟尾盘冷静建仓/补位窗口（防上午盘中脉冲冲动追高）：
    - A股：北京时间 14:40 ~ 15:00
    - 港股：北京时间 15:40 ~ 16:00
    - 美股：美东时间 15:40 ~ 16:00 ET
    """
    if market == "美股":
        et = _to_us_eastern(now)
        if et.weekday() >= 5:
            return False
        hm = et.hour * 100 + et.minute
        return 1540 <= hm <= 1600
    dt = now or datetime.datetime.now()
    if dt.weekday() >= 5:
        return False
    hm = dt.hour * 100 + dt.minute
    if market == "港股":
        return 1540 <= hm <= 1600
    return 1440 <= hm <= 1500


def smooth_target_position_pct(difficulty: float, market: str = "A股", strategy_version: str = "v1") -> float:
    """
    平滑连续的目标仓位曲线（彻底消除 55 分阶梯悬崖导致的 58%->72% 突跳追高 Bug）：
    - 标准模式（v1 全市场 & v2 A/港股）：(20->88%, 40->76%, 60->60%, 75->50%, 90->38%) 分段线性插值
    - 美股 v2 双体制模式：(<=60->90%, 75->72%, 90->40%) 平滑过渡
    """
    d = max(15.0, min(95.0, float(difficulty)))
    if str(strategy_version).lower() == "v2" and market == "美股":
        knots = [(15.0, 90.0), (60.0, 90.0), (75.0, 72.0), (90.0, 40.0), (95.0, 38.0)]
    else:
        knots = [(15.0, 88.0), (20.0, 88.0), (40.0, 76.0), (60.0, 60.0), (75.0, 50.0), (90.0, 38.0), (95.0, 38.0)]
    for i in range(len(knots) - 1):
        x0, y0 = knots[i]
        x1, y1 = knots[i + 1]
        if x0 <= d <= x1:
            t = (d - x0) / max(1e-9, x1 - x0)
            return round(y0 + t * (y1 - y0), 1)
    return knots[-1][1]


def is_market_eod_backup_window(market: str, now: Optional[datetime.datetime] = None) -> Tuple[bool, str]:
    """
    判断指定市场是否进入收盘后无损备份窗口，并返回该市场对应的交易日日期字符串：
    - A股：北京时间 15:05 ~ 15:30
    - 港股：北京时间 16:05 ~ 16:30
    - 美股：美东时间 16:05 ~ 16:30 ET（自动兼容夏/冬令时）
    """
    if market == "美股":
        et = _to_us_eastern(now)
        if et.weekday() >= 5:
            return False, et.strftime("%Y-%m-%d")
        hm = et.hour * 100 + et.minute
        return (1605 <= hm <= 1630), et.strftime("%Y-%m-%d")

    dt = now or datetime.datetime.now()
    if dt.weekday() >= 5:
        return False, dt.strftime("%Y-%m-%d")
    hm = dt.hour * 100 + dt.minute
    if market == "港股":
        return (1605 <= hm <= 1630), dt.strftime("%Y-%m-%d")
    return (1505 <= hm <= 1530), dt.strftime("%Y-%m-%d")


def fetch_market_index_realtime(market: str = "A股", timeout: float = 8.0) -> Optional[Dict[str, Any]]:
    """拉取对应市场基准大盘指数实时点位与涨跌幅（东财优先，美/港失败走 Yahoo 备用）"""
    cfg = MARKET_MONITOR_CONFIG.get(market, MARKET_MONITOR_CONFIG["A股"])
    url = f"https://push2.eastmoney.com/api/qt/ulist.np/get?fltt=2&secids={cfg['index_secid']}&fields=f2,f3,f4,f12,f14,f15,f16,f18"
    resp = http_get_json(url, timeout=timeout)
    diff = (resp or {}).get("data", {}).get("diff") or []
    if diff:
        d = diff[0]
        try:
            last = float(d["f2"])
            if last > 0:
                return {
                    "name": str(d.get("f14") or cfg["index_name"]),
                    "last": last,
                    "chg_pct": float(d.get("f3") or 0.0),
                    "prev_close": float(d.get("f18") or last),
                }
        except (KeyError, TypeError, ValueError):
            pass

    yahoo_sym = cfg.get("yahoo_index")
    if yahoo_sym:
        y_url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_sym}?range=5d&interval=1d"
        y_resp = http_get_json(y_url, timeout=timeout)
        try:
            meta = y_resp["chart"]["result"][0]["meta"]
            last = float(meta["regularMarketPrice"])
            prev = float(meta.get("chartPreviousClose") or meta.get("previousClose") or last)
            chg_pct = ((last / prev) - 1.0) * 100.0 if prev > 0 else 0.0
            return {"name": cfg["index_name"], "last": round(last, 2), "chg_pct": round(chg_pct, 2), "prev_close": round(prev, 2)}
        except Exception:
            pass
    return None


def fetch_hs300_realtime(timeout: float = 8.0) -> Optional[Dict[str, Any]]:
    """拉取沪深 300 指数实时点位与当日涨跌幅"""
    return fetch_market_index_realtime("A股", timeout=timeout)


def estimate_intraday_difficulty(base_difficulty: float, hs300: Optional[Dict[str, Any]]) -> float:
    """根据大盘盘中实时涨跌幅对基础操作难度做温和动态微调"""
    if not hs300:
        return base_difficulty
    chg = float(hs300.get("chg_pct") or 0.0)
    # 大盘暴跌(>2%)上调难度(+8)，温和上涨下调难度(-4)，保持纪律稳定不过度敏感
    delta = max(-6.0, min(10.0, -chg * 3.5))
    return round(max(15.0, min(95.0, base_difficulty + delta)), 1)


def load_objective_difficulty(
    market: str,
    snapshot_path: str = "market_snapshot.json",
    fallback: float = 60.0,
) -> float:
    """
    优先从 market_snapshot.json 读取该市场基于 MA60/MA200 与 20 日波动率计算的客观基础操作难度，
    彻底解除固定 60 分死锁；若快照缺失或字段不全则回退至 fallback。
    """
    try:
        if not snapshot_path or not os.path.exists(snapshot_path):
            return float(fallback)
        with open(snapshot_path, "r", encoding="utf-8") as f:
            snap = json.load(f)
        bm = (snap.get("benchmarks") or {}).get(market) or {}
        if bm.get("objective_difficulty") is not None:
            return round(max(20.0, min(92.0, float(bm["objective_difficulty"]))), 1)
        if bm.get("slider1_vol_score") is not None and bm.get("slider2_trend_score") is not None:
            s_sum = float(bm["slider1_vol_score"]) + float(bm["slider2_trend_score"])
            return round(max(30.0, min(88.0, 30.0 + s_sum * 1.45)), 1)
    except Exception:
        pass
    return float(fallback)


def maybe_refresh_stock_pool(
    repo_dir: str,
    input_csv: str = "live_stock_pool.csv",
    snapshot_path: str = "market_snapshot.json",
    max_age_hours: float = 18.0,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    当股票池 CSV 或宏观快照 JSON 缺失或超过 max_age_hours 未更新时，自动调用 fetch_market_data.py
    进行原子刷新，彻底杜绝静态动量/波动率因子静默过期。失败时保留旧文件不中断盯盘。
    """
    csv_abs = input_csv if os.path.isabs(input_csv) else os.path.join(repo_dir, input_csv)
    snap_abs = snapshot_path if os.path.isabs(snapshot_path) else os.path.join(repo_dir, snapshot_path)
    now_ts = time.time()

    need_refresh = False
    reasons: List[str] = []
    for label, p in [("pool_csv", csv_abs), ("snapshot_json", snap_abs)]:
        if not os.path.exists(p):
            need_refresh = True
            reasons.append(f"{label}缺失")
        else:
            age_h = (now_ts - os.path.getmtime(p)) / 3600.0
            if age_h >= max_age_hours:
                need_refresh = True
                reasons.append(f"{label}已过期({age_h:.1f}h)")

    if not need_refresh:
        return {"refreshed": False, "ok": True, "reason": "数据新鲜无需刷新"}
    if dry_run:
        return {"refreshed": False, "ok": True, "reason": f"dry-run 跳过刷新({','.join(reasons)})"}

    script = os.path.join(repo_dir, "fetch_market_data.py")
    if not os.path.exists(script):
        return {"refreshed": False, "ok": False, "reason": "未找到 fetch_market_data.py"}

    try:
        proc = subprocess.run(
            [sys.executable, script, "--market", "全部", "--output", csv_abs, "--snapshot", snap_abs],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode == 0:
            return {"refreshed": True, "ok": True, "reason": f"自动刷新成功({','.join(reasons)})"}
        err = (proc.stderr or proc.stdout or "").strip()[-240:]
        return {"refreshed": False, "ok": False, "reason": f"刷新失败保留旧文件: {err}"}
    except Exception as exc:
        return {"refreshed": False, "ok": False, "reason": f"刷新异常保留旧文件: {exc}"}


def send_alert_notification(title: str, message: str, enabled: bool = True) -> None:
    """
    成交/除权/风控异常主动通知（绝不阻塞主循环）：
    1. macOS 原生系统通知（osascript）；
    2. 可选环境变量 WEN_ALERT_WEBHOOK_URL（支持飞书/企微/钉钉文本推送，严禁硬编码 URL）。
    """
    if not enabled:
        return
    clean_title = str(title).replace('"', "'").replace("\n", " ")[:80]
    clean_msg = str(message).replace('"', "'").replace("\n", " ")[:240]

    if sys.platform == "darwin":
        try:
            subprocess.run(
                ["osascript", "-e", f'display notification "{clean_msg}" with title "{clean_title}"'],
                capture_output=True,
                text=True,
                timeout=5,
            )
        except Exception:
            pass

    webhook = os.environ.get("WEN_ALERT_WEBHOOK_URL", "").strip()
    if webhook.startswith(("http://", "https://")):
        try:
            payload = json.dumps(
                {"msg_type": "text", "content": {"text": f"[{clean_title}] {clean_msg}"}},
                ensure_ascii=False,
            ).encode("utf-8")
            req = urllib.request.Request(
                webhook,
                data=payload,
                headers={"Content-Type": "application/json; charset=utf-8"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5):
                pass
        except Exception:
            pass


def run_autonomous_cycle(
    portfolio: Dict[str, Any],
    pool_rows: List[Dict[str, Any]],
    live_quotes: Dict[str, Dict[str, Any]],
    hs300: Optional[Dict[str, Any]] = None,
    base_difficulty: float = 60.0,
    today_str: Optional[str] = None,
    allow_auto_buy: bool = True,
    dry_run: bool = False,
    confirm_ticks: int = 2,
    pending_signals: Optional[Dict[str, Dict[str, Any]]] = None,
    market: str = "A股",
    max_positions: int = 6,
    require_eod_buy_window: bool = False,
    now_dt: Optional[datetime.datetime] = None,
) -> Dict[str, Any]:
    """
    核心单次巡检与自主模拟决策引擎（支持 A股/港股/美股 30 秒准实时 + 连续 N 拍确认防盘中毛刺）：
    1. 刷新持仓与候选池实时价格
    2. 扫描持仓卖出信号（A股严格 T+1，港/美股 T+0；防重复分批止盈；连续 confirm_ticks 拍确认）
    3. 扫描仓位缺口与择时买进/补仓机会
    """
    mkt_cfg = MARKET_MONITOR_CONFIG.get(market, MARKET_MONITOR_CONFIG["A股"])
    sym = mkt_cfg["symbol"]
    today = today_str or datetime.datetime.now().strftime("%Y-%m-%d")
    work_pf = json.loads(json.dumps(portfolio)) if dry_run else portfolio
    work_pf.setdefault("market", mkt_cfg["market"])
    work_pf.setdefault("currency", mkt_cfg["currency"])
    work_pf.setdefault("currency_symbol", sym)
    eff_difficulty = estimate_intraday_difficulty(base_difficulty, hs300)
    cfg = work_pf.get("config") or {}
    req_ticks = max(1, int(confirm_ticks))
    sig_tracker = pending_signals if pending_signals is not None else work_pf.setdefault("_pending_signals", {})

    # 1. 将实时报价合并到股票池行中并刷新持仓现价/最高价
    updated_pool: List[Dict[str, Any]] = []
    for r in pool_rows:
        row = dict(r)
        code = normalize_code(row.get("股票代码") or row.get("code") or "")
        q = live_quotes.get(code)
        if q:
            if q.get("price"):
                row["最新价"] = q["price"]
            if q.get("pe") is not None:
                row["PE_TTM"] = q["pe"]
            if q.get("pb") is not None:
                row["PB"] = q["pb"]
            if q.get("div_yield") is not None:
                row["股息回购率_%"] = q["div_yield"]
            if q.get("roe") is not None:
                row["ROE_%"] = q["roe"]
            if q.get("debt") is not None:
                row["资产负债率_%"] = q["debt"]
        updated_pool.append(row)

    actions_taken: List[Dict[str, Any]] = []
    t1_blocked_notes: List[str] = []
    pending_warnings: List[str] = []

    for code, pos in work_pf.get("positions", {}).items():
        q = live_quotes.get(code)
        if q and q.get("price") and q["price"] > 0:
            p = float(q["price"])
            prev_book_price = float(pos.get("current_price") or 0.0)
            ex_ref = q.get("prev_close")
            if prev_book_price > 0 and ex_ref and float(ex_ref) > 0:
                div_tr = apply_ex_dividend_adjustment(
                    work_pf,
                    code=code,
                    prev_book_price=prev_book_price,
                    ex_ref_price=float(ex_ref),
                    today_str=today,
                    live_price=p,
                    chg_pct=q.get("chg_pct"),
                )
                if div_tr:
                    actions_taken.append(div_tr)

            pos["current_price"] = round(p, 3)
            pos["peak_price"] = round(max(float(pos.get("peak_price") or p), p), 3)
            pos["last_quote_date"] = today
            if q.get("pe") is not None:
                pos["pe"] = q["pe"]

    # 2. 执行对应市场多因子打分（自动识别账本中的 v1 / v2 策略版本、分市场阈值与持仓缓冲带）
    strat_ver = str(work_pf.get("strategy_version") or "v1").lower()
    mkt_preset = MARKET_PRESETS.get(mkt_cfg["market"], MARKET_PRESETS["A股"])
    regime, ranked, _ = screen_stocks(
        rows=updated_pool,
        market_filter=mkt_cfg["market"],
        min_mkt_cap=float(mkt_preset["min_cap"]),
        min_turnover_wan=float(mkt_preset["min_turnover"]),
        difficulty=eff_difficulty,
        top_n=8,
        total_capital=compute_portfolio_summary(work_pf)["total_equity"],
        monthly_cashflow=0.0,
        max_single_weight=0.20,
        max_industry_count=2,
        strategy_version=strat_ver,
        existing_holdings=list(work_pf.get("positions", {}).keys()),
    )
    ranked_map = {c["code"]: c for c in ranked}

    # 3. 扫描持仓卖出纪律（止损 > 强止盈 > 移动止盈 > 一档分批止盈）
    for code in list(work_pf.get("positions", {}).keys()):
        pos = work_pf["positions"][code]
        if int(pos.get("shares") or 0) <= 0:
            continue
        quote_info = ranked_map.get(code) or live_quotes.get(code)
        sig = evaluate_position_signal(pos, quote=quote_info, config=cfg)

        if sig["category"] not in {"stop_loss", "take_profit"}:
            # 信号恢复安全区间，立即清零待确认计数（过滤掉盘中瞬间毛刺）
            sig_tracker.pop(code, None)
            continue

        # 仅 A 股受 T+1 限制（港股与美股均为 T+0，当日触发经连续确认即可卖出）
        if mkt_cfg["t_plus_1"] and pos.get("buy_date") == today:
            t1_blocked_notes.append(f"{code} {pos['name']} 触发[{sig['signal']}]，但受 A 股 T+1 限制（今日建仓）需次日执行")
            continue

        if sig["signal"] == "分批止盈(1/2)" and pos.get("tp1_taken"):
            sig_tracker.pop(code, None)
            continue

        # 连续确认防毛刺机制
        prev = sig_tracker.get(code)
        if prev and prev.get("signal") == sig["signal"]:
            hits = int(prev.get("hits", 0)) + 1
        else:
            hits = 1
        sig_tracker[code] = {"signal": sig["signal"], "hits": hits, "price": sig["current_price"]}

        if hits < req_ticks:
            pending_warnings.append(
                f"{code} {pos['name']} 初次触及[{sig['signal']}]（现价{sym}{sig['current_price']:.2f}，防毛刺确认 {hits}/{req_ticks} 拍）"
            )
            continue

        # 已连续确认，执行卖出并清理状态
        sig_tracker.pop(code, None)
        if sig["signal"] == "触发止损":
            tr = execute_sell(work_pf, code, ratio=1.0, price=sig["current_price"], reason="自主风控·硬止损清仓(连续确认)")
            if tr:
                actions_taken.append(tr)
        elif sig["signal"] == "强止盈落袋":
            tr = execute_sell(work_pf, code, ratio=1.0, price=sig["current_price"], reason="自主风控·二档强止盈清仓(连续确认)")
            if tr:
                actions_taken.append(tr)
        elif sig["signal"] == "移动止盈锁利":
            tr = execute_sell(work_pf, code, ratio=1.0, price=sig["current_price"], reason="自主风控·移动止盈锁利(连续确认)")
            if tr:
                actions_taken.append(tr)
        elif sig["signal"] == "分批止盈(1/2)":
            lot = get_lot_size(code, pos["market"])
            if int(pos["shares"]) >= 2 * lot:
                tr = execute_sell(work_pf, code, ratio=0.5, price=sig["current_price"], reason="自主风控·一档分批止盈卖一半(连续确认)")
                if tr:
                    if code in work_pf["positions"]:
                        work_pf["positions"][code]["tp1_taken"] = True
                    actions_taken.append(tr)

    # 4. 扫描自主建仓 / 补仓机会（平滑目标仓位防阶梯悬崖 + 持仓上限 max_positions + 尾盘冷静窗口 + 连续确认 + 每次最多补1只）
    summary_mid = compute_portfolio_summary(work_pf)
    target_pos_pct = smooth_target_position_pct(eff_difficulty, market=mkt_cfg["market"], strategy_version=strat_ver)
    pos_gap_pct = target_pos_pct - summary_mid["position_pct"]
    active_pos_count = sum(1 for p in work_pf.get("positions", {}).values() if int(p.get("shares") or 0) > 0)
    in_buy_window = (not require_eod_buy_window) or is_market_eod_buy_window(mkt_cfg["market"], now_dt)

    buy_ready = (
        allow_auto_buy
        and in_buy_window
        and eff_difficulty < 76.0
        and active_pos_count < max_positions
        and pos_gap_pct >= 12.0
        and summary_mid["cash"] >= 5000.0
    )
    if not buy_ready:
        sig_tracker.pop("__AUTO_BUY__", None)
    else:
        prev_b = sig_tracker.get("__AUTO_BUY__")
        b_hits = (int(prev_b.get("hits", 0)) + 1) if (prev_b and prev_b.get("signal") == "AUTO_BUY") else 1
        sig_tracker["__AUTO_BUY__"] = {"signal": "AUTO_BUY", "hits": b_hits}
        if b_hits < req_ticks:
            pending_warnings.append(
                f"{mkt_cfg['market']} 仓位缺口 {pos_gap_pct:.1f}%（当前{summary_mid['position_pct']:.1f}% < 目标{target_pos_pct:.1f}%），"
                f"补位确认 {b_hits}/{req_ticks} 拍"
            )
        else:
            sig_tracker.pop("__AUTO_BUY__", None)
            max_single_amt = summary_mid["total_equity"] * 0.20
            ind_counter: Dict[str, int] = {}
            for p in work_pf.get("positions", {}).values():
                if int(p.get("shares") or 0) <= 0:
                    continue
                ind_g = normalize_industry_group(p.get("industry") or "-")
                ind_counter[ind_g] = ind_counter.get(ind_g, 0) + 1

            avail_budget = min(summary_mid["cash"], summary_mid["total_equity"] * (pos_gap_pct / 100.0))

            for c in ranked:
                if avail_budget < 4000.0 or active_pos_count >= max_positions:
                    break
                code = c["code"]
                price = c.get("price")
                if not price or price <= 0:
                    continue
                if code in work_pf.get("positions", {}):
                    continue
                ind = c.get("industry") or "-"
                ind_g = c.get("industry_group") or normalize_industry_group(ind)
                if ind_g != "-" and ind_counter.get(ind_g, 0) >= 2:
                    continue

                entry = evaluate_entry_signal(c, difficulty=eff_difficulty, config=cfg)
                if entry["signal"] == "观察等待":
                    continue
                if entry["signal"] == "分批低吸" and entry["first_batch_pct"] <= 0:
                    continue

                alloc_amt = min(avail_budget, max_single_amt, max(c.get("target_amount") or 0.0, max_single_amt * 0.6))
                qty = calc_buy_quantity(alloc_amt, price, code, c["market"], fee_rate=float(cfg.get("fee_rate", 0.0015)), allow_odd_lot=False)
                if qty["shares"] <= 0:
                    continue

                tr = execute_buy(
                    work_pf, code, c["name"], c["market"], ind, price, qty["shares"],
                    reason=f"自主尾盘冷静补位({entry['signal']})", extra_meta=c,
                )
                if tr:
                    actions_taken.append(tr)
                    avail_budget -= qty["total_cash_needed"]
                    ind_counter[ind_g] = ind_counter.get(ind_g, 0) + 1
                    active_pos_count += 1
                    # 单次巡检最多冷静补位 1 只，杜绝盘中脉冲一口气重仓扫货
                    break

    record_equity_snapshot(work_pf, label=today)
    final_summary = compute_portfolio_summary(work_pf)

    return {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "market": mkt_cfg["market"],
        "currency_symbol": sym,
        "index_name": mkt_cfg["index_name"],
        "dry_run": dry_run,
        "hs300": hs300,
        "index_quote": hs300,
        "effective_difficulty": eff_difficulty,
        "regime": regime["regime"],
        "target_position_pct": round(target_pos_pct, 1),
        "actions_taken": actions_taken,
        "pending_warnings": pending_warnings,
        "t1_blocked_notes": t1_blocked_notes,
        "summary": final_summary,
    }


def append_monitor_log(log_path: str, result: Dict[str, Any]) -> None:
    s = result["summary"]
    mkt = result.get("market") or s.get("market") or "A股"
    sym = result.get("currency_symbol") or s.get("currency_symbol") or "¥"
    idx_name = result.get("index_name") or "大盘指数"
    idx_q = result.get("index_quote") or result.get("hs300")
    idx_txt = f"{idx_q['last']:.2f} ({idx_q['chg_pct']:+.2f}%)" if idx_q else "未获取"
    lines = [
        f"### [{result['timestamp']}] {'[预演] ' if result['dry_run'] else ''}{mkt}盘中巡检",
        f"- **{idx_name}**：{idx_txt} | **动态难度**：{result['effective_difficulty']}/100（{result['regime']}，目标仓位 {result['target_position_pct']}%）",
        f"- **20万{mkt}模拟盘状态**：总资产 **{sym}{s['total_equity']:,.2f}** | 累计收益 **{sym}{s['total_pnl']:+,.2f} ({s['total_return_pct']:+.2f}%)** | 仓位 {s['position_pct']}% | 可用现金 {sym}{s['cash']:,.2f}",
        f"- **信号统计**：止损 {s['signals_summary']['stop_loss']} | 止盈 {s['signals_summary']['take_profit']} | 止跌企稳 {s['signals_summary']['stabilize']} | 正常持有 {s['signals_summary']['hold']}",
    ]
    if result["actions_taken"]:
        lines.append("- **本轮自主模拟成交**：")
        for tr in result["actions_taken"]:
            pnl_s = f" | 已实现盈亏 {sym}{tr['realized_pnl']:+,.2f}" if tr["side"] == "SELL" else ""
            lines.append(
                f"  - `{tr['side']}` **{tr['code']} {tr['name']}** {tr['shares']}股 @ {sym}{tr['price']:.2f}（{tr['reason']}{pnl_s}）"
            )
    else:
        lines.append("- **本轮自主模拟成交**：无触发调仓，维持现有持仓。")
    for warn in result.get("pending_warnings", []):
        lines.append(f"- **防毛刺待确认预警**：{warn}")
    for note in result["t1_blocked_notes"]:
        lines.append(f"- **T+1 风控提示**：{note}")
    lines.append("")

    header = f"# 20 万 {mkt}模拟盘盘中自动监控与自主买卖日志\n\n" if not os.path.exists(log_path) else ""
    with open(log_path, "a", encoding="utf-8") as f:
        if header:
            f.write(header)
        f.write("\n".join(lines) + "\n")


def run_once_for_market(
    market: str,
    input_csv: str,
    ledger_path: str,
    log_path: str,
    capital: float,
    difficulty: float,
    allow_auto_buy: bool = True,
    dry_run: bool = False,
    confirm_ticks: int = 2,
    force_log: bool = True,
    today_str: Optional[str] = None,
    require_eod_buy_window: bool = False,
    snapshot_path: str = "market_snapshot.json",
    use_snapshot_difficulty: bool = True,
    notify: bool = False,
) -> Dict[str, Any]:
    mkt_cfg = MARKET_MONITOR_CONFIG.get(market, MARKET_MONITOR_CONFIG["A股"])
    sym = mkt_cfg["symbol"]
    if os.path.exists(ledger_path):
        with open(ledger_path, "r", encoding="utf-8") as f:
            pf = json.load(f)
    else:
        pf = create_empty_portfolio(capital, market=market)

    eff_base_diff = (
        load_objective_difficulty(market, snapshot_path=snapshot_path, fallback=difficulty)
        if use_snapshot_difficulty
        else difficulty
    )

    pool_rows = load_csv_rows(input_csv)
    watch_items = [x for x in DEFAULT_WATCHLIST if x["market"] == market]
    known_codes = {x["code"] for x in watch_items}
    for code, pos in pf.get("positions", {}).items():
        if code not in known_codes and pos.get("market") == market:
            watch_items.append({"code": code, "name": pos["name"], "market": market, "industry": pos.get("industry", "-"), "em_secid": ""})

    idx_quote = fetch_market_index_realtime(market)
    live_quotes = fetch_em_batch_quotes(watch_items)

    res = run_autonomous_cycle(
        portfolio=pf,
        pool_rows=pool_rows,
        live_quotes=live_quotes,
        hs300=idx_quote,
        base_difficulty=eff_base_diff,
        today_str=today_str,
        allow_auto_buy=allow_auto_buy,
        dry_run=dry_run,
        confirm_ticks=confirm_ticks,
        market=market,
        max_positions=6,
        require_eod_buy_window=require_eod_buy_window,
    )

    if not dry_run:
        tmp_ledger = f"{ledger_path}.tmp.{os.getpid()}"
        with open(tmp_ledger, "w", encoding="utf-8") as f:
            json.dump(pf, f, ensure_ascii=False, indent=2)
        os.replace(tmp_ledger, ledger_path)
        if force_log or res["actions_taken"] or res["pending_warnings"] or res["t1_blocked_notes"]:
            append_monitor_log(log_path, res)
        if notify and res["actions_taken"]:
            ver = str(pf.get("strategy_version") or "v1").upper()
            summary_txt = "；".join(
                f"{tr['side']} {tr['code']} {tr['name']} {tr['shares']}股@{sym}{tr['price']:.2f}"
                for tr in res["actions_taken"][:3]
            )
            send_alert_notification(f"多因子模拟盘 · {market} [{ver}] 触发事件", summary_txt, enabled=True)

    s = res["summary"]
    idx_q = res.get("index_quote")
    print("=" * 96, flush=True)
    print(f"[{res['timestamp']}] {market}({mkt_cfg['currency']}) 实时监控与自主模拟盘巡检 {'(DRY-RUN预演)' if dry_run else ''}", flush=True)
    if idx_q:
        print(f"基准指数 {mkt_cfg['index_name']}: {idx_q['last']:.2f} ({idx_q['chg_pct']:+.2f}%) | 动态难度: {res['effective_difficulty']}/100 -> {res['regime']}", flush=True)
    print(
        f"总资产: {sym}{s['total_equity']:,.2f} | 累计盈亏: {sym}{s['total_pnl']:+,.2f} ({s['total_return_pct']:+.2f}%) | "
        f"仓位: {s['position_pct']}% | 现金: {sym}{s['cash']:,.2f}",
        flush=True,
    )
    print(f"信号分布: {s['signals_summary']} | 自主成交: {len(res['actions_taken'])} | 待确认预警: {len(res['pending_warnings'])}", flush=True)
    for tr in res["actions_taken"]:
        print(f"  [成交] {tr['side']} {tr['code']} {tr['name']} {tr['shares']}股 @ {sym}{tr['price']:.2f} ({tr['reason']})", flush=True)
    for warn in res["pending_warnings"]:
        print(f"  [预警] {warn}", flush=True)
    for note in res["t1_blocked_notes"]:
        print(f"  [T+1] {note}", flush=True)
    print("-" * 96, flush=True)
    for p in s["positions"]:
        print(
            f"  {p['code']:<10} {p['name']:<12} {p['shares']:>5}股 | 成本:{p['avg_cost']:>7.2f} 现价:{p['current_price']:>7.2f} "
            f"盈亏:{p['pnl_pct']:>+6.2f}% | [{p['signal']}]",
            flush=True,
        )
    print("=" * 96, flush=True)
    return res


def run_once_from_disk(args: argparse.Namespace, force_log: bool = True) -> Dict[str, Any]:
    mkt = getattr(args, "market", "A股")
    if mkt == "全部":
        mkt = "A股"
    return run_once_for_market(
        market=mkt,
        input_csv=args.input,
        ledger_path=args.ledger,
        log_path=args.log,
        capital=args.capital,
        difficulty=args.difficulty,
        allow_auto_buy=not args.no_auto_buy,
        dry_run=args.dry_run,
        confirm_ticks=args.confirm_ticks,
        force_log=force_log,
    )


def is_eod_backup_window(now: Optional[datetime.datetime] = None) -> bool:
    """判断当前是否处于交易日收盘后自动备份窗口（周一至周五 15:05 ~ 15:30）"""
    dt = now or datetime.datetime.now()
    if dt.weekday() >= 5:
        return False
    hm = dt.hour * 100 + dt.minute
    return 1505 <= hm <= 1530


def eod_lossless_git_backup(
    repo_dir: str,
    files_to_backup: List[str],
    date_str: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    收盘后无损增量备份至 GitHub（严格禁止 --force，仅增量 commit + 普通 push）：
    - 仅暂存指定的数据/日志文件（如 sim_portfolio.json、monitor_log.md），不触碰其他代码文件；
    - 无实际内容变更时跳过提交；
    - 推送失败仅记录错误，不改写或破坏任何本地/远端历史。
    """
    today = date_str or datetime.datetime.now().strftime("%Y-%m-%d")
    existing = [f for f in files_to_backup if os.path.exists(os.path.join(repo_dir, f))]
    if not existing:
        return {"ok": False, "status": "no_files", "message": "未找到可备份的数据文件"}

    if dry_run:
        return {"ok": True, "status": "dry_run", "files": existing, "message": f"预演将无损备份: {existing}"}

    def run_git(cmd: List[str]) -> subprocess.CompletedProcess:
        return subprocess.run(["git"] + cmd, cwd=repo_dir, capture_output=True, text=True)

    add_res = run_git(["add", "--"] + existing)
    if add_res.returncode != 0:
        return {"ok": False, "status": "add_failed", "message": add_res.stderr.strip()}

    diff_res = run_git(["diff", "--cached", "--quiet"])
    if diff_res.returncode == 0:
        return {"ok": True, "status": "no_changes", "message": f"{today} 收盘数据无新变化，跳过提交"}

    commit_msg = f"chore(eod): lossless daily backup {today}"
    cmt_res = run_git(["commit", "-m", commit_msg, "--"] + existing)
    if cmt_res.returncode != 0:
        return {"ok": False, "status": "commit_failed", "message": (cmt_res.stderr or cmt_res.stdout).strip()}

    # 严格使用普通 push，严禁 --force
    push_res = run_git(["push", "origin", "main"])
    if push_res.returncode != 0:
        return {
            "ok": False,
            "status": "push_failed",
            "message": f"本地已无损提交({commit_msg})，但推送远端失败: {(push_res.stderr or push_res.stdout).strip()}",
        }

    return {"ok": True, "status": "pushed", "message": f"已完成 {today} 收盘无损备份并推送至 origin/main"}


def main() -> int:
    parser = argparse.ArgumentParser(description="A股/港股/美股盘中 30 秒准实时监控与 20 万独立模拟盘自主买卖引擎")
    parser.add_argument("--market", default="A股", choices=["A股", "港股", "美股", "全部"], help="监控市场（默认 A股；传 全部 同时监控三市场独立账本）")
    parser.add_argument("--once", action="store_true", help="执行一次实时监控与自主决策")
    parser.add_argument("--watch", action="store_true", help="交易时段持续 30 秒准实时轮询盯盘")
    parser.add_argument("--interval", type=int, default=30, help="持续盯盘间隔秒数（默认 30 秒，最低 15 秒）")
    parser.add_argument("--confirm-ticks", type=int, default=2, help="防毛刺连续确认拍数（默认 2 拍即 60 秒确认）")
    parser.add_argument("--eod-backup", action="store_true", help="各市场收盘后 5 分钟自动无损提交并推送至 GitHub")
    parser.add_argument("--eod-backup-now", action="store_true", help="立即执行一次收盘刷新与无损 GitHub 备份")
    parser.add_argument("--input", default="live_stock_pool.csv", help="基础多因子股票池 CSV")
    parser.add_argument("--snapshot", default="market_snapshot.json", help="宏观趋势难度参考快照 JSON")
    parser.add_argument("--ledger", default="", help="单市场模拟盘账本 JSON（留空则按市场自动匹配默认账本）")
    parser.add_argument("--log", default="", help="单市场监控日志路径（留空则按市场自动匹配默认日志）")
    parser.add_argument("--capital", type=float, default=200000.0, help="若无账本时的初始本金")
    parser.add_argument("--difficulty", type=float, default=60.0, help="快照缺失时的兜底基础操作难度")
    parser.add_argument("--fixed-difficulty", action="store_true", help="强制使用 --difficulty 固定难度，不读取 market_snapshot.json")
    parser.add_argument("--no-auto-buy", action="store_true", help="仅监控与执行止盈/止损卖出，不自动买入")
    parser.add_argument("--no-auto-refresh-pool", action="store_true", help="关闭守护进程跨日自动刷新股票池")
    parser.add_argument("--race-v2", action="store_true", help="开启 v1 基准盘 + v2 升级挑战盘六盘并行赛马监控与自动收盘备份")
    parser.add_argument("--dry-run", action="store_true", help="仅预演不修改账本与日志")
    args = parser.parse_args()

    repo_dir = os.path.dirname(os.path.abspath(__file__))
    markets = ["A股", "港股", "美股"] if args.market == "全部" else [args.market]
    use_snap_diff = not args.fixed_difficulty
    snapshot_abs = args.snapshot if os.path.isabs(args.snapshot) else os.path.join(repo_dir, args.snapshot)

    def get_market_targets(m: str) -> List[Tuple[str, str, str]]:
        """返回该市场需要并行盯盘的 (version_tag, ledger_path, log_path) 列表"""
        cfg = MARKET_MONITOR_CONFIG[m]
        if len(markets) == 1 and not args.race_v2:
            return [("v1", args.ledger or cfg["ledger"], args.log or cfg["log"])]
        targets = [("v1", cfg["ledger"], cfg["log"])]
        if args.race_v2 and os.path.exists(os.path.join(repo_dir, cfg["v2_ledger"])):
            targets.append(("v2", cfg["v2_ledger"], cfg["v2_log"]))
        return targets

    if args.eod_backup_now:
        all_files: List[str] = []
        for m in markets:
            for _, lp, logp in get_market_targets(m):
                run_once_for_market(
                    market=m, input_csv=args.input, ledger_path=lp, log_path=logp,
                    capital=args.capital, difficulty=args.difficulty,
                    allow_auto_buy=not args.no_auto_buy, dry_run=args.dry_run,
                    confirm_ticks=args.confirm_ticks, force_log=True,
                    snapshot_path=snapshot_abs,
                    use_snapshot_difficulty=use_snap_diff,
                )
                all_files.extend([os.path.basename(lp), os.path.basename(logp)])
        bk = eod_lossless_git_backup(repo_dir, all_files, dry_run=args.dry_run)
        print(f"[收盘无损备份] {bk['status']}: {bk['message']}", flush=True)
        return 0 if bk["ok"] else 1

    if args.watch:
        interval = max(15, args.interval)
        race_txt = "v1+v2六盘赛马" if args.race_v2 else "v1标准三盘"
        print(
            f"[启动 30s 多市场准实时守护盯盘({race_txt})] 监控市场: {','.join(markets)} | 每 {interval} 秒轮询（连续 {args.confirm_ticks} 拍防毛刺）| "
            f"动态客观难度: {'开启(读market_snapshot.json)' if use_snap_diff else '固定'} | "
            f"自动刷新股票池: {'开启(18h)' if not args.no_auto_refresh_pool else '关闭'} | "
            f"各市场收盘后自动无损推送GitHub: {'开启(A股15:05 / 港股16:05 / 美股16:05 ET)' if args.eod_backup else '关闭'}...",
            flush=True,
        )
        last_idle_hour = -1
        last_logged_slot: Dict[str, str] = {}
        last_backup_date: Dict[str, str] = {}
        last_pool_check_ts = 0.0
        while True:
            now = datetime.datetime.now().astimezone()
            if (not args.no_auto_refresh_pool) and (time.time() - last_pool_check_ts >= 3600.0):
                last_pool_check_ts = time.time()
                rf = maybe_refresh_stock_pool(
                    repo_dir, input_csv=args.input, snapshot_path=snapshot_abs, max_age_hours=18.0, dry_run=args.dry_run
                )
                if rf.get("refreshed") or (not rf.get("ok")):
                    print(f"[{now.strftime('%Y-%m-%d %H:%M:%S')}] [股票池自动保鲜] {rf['reason']}", flush=True)

            any_active = False
            for m in markets:
                targets = get_market_targets(m)
                if is_market_trading_time(m, now):
                    any_active = True
                    slot = f"{now.strftime('%Y-%m-%d %H')}:{'30' if now.minute >= 30 else '00'}"
                    should_log = slot != last_logged_slot.get(m)
                    try:
                        mkt_today = _to_us_eastern(now).strftime("%Y-%m-%d") if m == "美股" else now.strftime("%Y-%m-%d")
                        for _, lp, logp in targets:
                            run_once_for_market(
                                market=m, input_csv=args.input, ledger_path=lp, log_path=logp,
                                capital=args.capital, difficulty=args.difficulty,
                                allow_auto_buy=not args.no_auto_buy, dry_run=args.dry_run,
                                confirm_ticks=args.confirm_ticks, force_log=should_log,
                                today_str=mkt_today,
                                require_eod_buy_window=True,
                                snapshot_path=snapshot_abs,
                                use_snapshot_difficulty=use_snap_diff,
                                notify=True,
                            )
                        if should_log:
                            last_logged_slot[m] = slot
                    except Exception as exc:
                        print(f"[{now.strftime('%H:%M:%S')}] [{m}] 本轮巡检异常（下轮自动重试）: {exc}", file=sys.stderr, flush=True)
                elif args.eod_backup:
                    in_win, mkt_date = is_market_eod_backup_window(m, now)
                    if in_win and last_backup_date.get(m) != mkt_date:
                        try:
                            print(f"[{now.strftime('%Y-%m-%d %H:%M:%S')}] [{m}] 进入收盘归档窗口({mkt_date})，执行收盘结算与无损 GitHub 备份...", flush=True)
                            bk_files: List[str] = []
                            for _, lp, logp in targets:
                                run_once_for_market(
                                    market=m, input_csv=args.input, ledger_path=lp, log_path=logp,
                                    capital=args.capital, difficulty=args.difficulty,
                                    allow_auto_buy=not args.no_auto_buy, dry_run=args.dry_run,
                                    confirm_ticks=args.confirm_ticks, force_log=True,
                                    today_str=mkt_date,
                                    snapshot_path=snapshot_abs,
                                    use_snapshot_difficulty=use_snap_diff,
                                    notify=True,
                                )
                                bk_files.extend([os.path.basename(lp), os.path.basename(logp)])
                            for extra_data in [os.path.basename(args.input), os.path.basename(snapshot_abs)]:
                                if os.path.exists(os.path.join(repo_dir, extra_data)) and extra_data not in bk_files:
                                    bk_files.append(extra_data)
                            bk = eod_lossless_git_backup(
                                repo_dir, bk_files,
                                date_str=f"{mkt_date}-{m}", dry_run=args.dry_run,
                            )
                            print(f"[{now.strftime('%Y-%m-%d %H:%M:%S')}] [{m} 收盘无损备份] {bk['status']}: {bk['message']}", flush=True)
                            if bk["ok"]:
                                last_backup_date[m] = mkt_date
                            else:
                                send_alert_notification(f"收盘备份失败 · {m}", bk["message"], enabled=True)
                        except Exception as exc:
                            print(f"[{now.strftime('%H:%M:%S')}] [{m}] 收盘备份异常: {exc}", file=sys.stderr, flush=True)
                            send_alert_notification(f"收盘归档异常 · {m}", str(exc), enabled=True)

            if any_active:
                time.sleep(interval)
            else:
                if now.hour != last_idle_hour:
                    print(f"[{now.strftime('%Y-%m-%d %H:%M:%S')}] 当前无开盘市场（{','.join(markets)}），低功耗休眠待命中...", flush=True)
                    last_idle_hour = now.hour
                time.sleep(60)
    else:
        for m in markets:
            mkt_today = _to_us_eastern().strftime("%Y-%m-%d") if m == "美股" else datetime.datetime.now().strftime("%Y-%m-%d")
            for _, lp, logp in get_market_targets(m):
                run_once_for_market(
                    market=m, input_csv=args.input, ledger_path=lp, log_path=logp,
                    capital=args.capital, difficulty=args.difficulty,
                    allow_auto_buy=not args.no_auto_buy, dry_run=args.dry_run,
                    confirm_ticks=args.confirm_ticks, force_log=True,
                    today_str=mkt_today,
                    snapshot_path=snapshot_abs,
                    use_snapshot_difficulty=use_snap_diff,
                )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
