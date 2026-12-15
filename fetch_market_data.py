#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文主任逻辑 · 多市场实盘数据采集与学术级 OLS 残差动量管线 (纯 Python 标准库版)
================================================================================
功能：
1. 零第三方依赖（仅使用 Python 标准库 urllib / json / csv / concurrent.futures）。
2. 支持从东方财富公开行情与前复权历史K线接口（及 Yahoo Finance 备用接口）抓取
   港股 / A股 / 美股 核心流动性股票池的实时估值与 36 个月历史月线数据。
3. 自动拉取对应市场基准指数（恒生指数 / 沪深300 / 标普500）月线，按 YYYY-MM 严格对齐，
   调用 wen_factor_screener.calc_residual_momentum() 计算学术级 OLS 残差动量。
4. 自动计算基准指数 20 日波动率与 60/200 日均线偏离，生成「市场操作难度」客观参考分，
   输出 live_stock_pool.csv 与 market_snapshot.json，直接对接网页端与 CLI 选股器。
5. 支持 --offline-demo 离线自检模式，可在无外网环境下演练完整管线与数学计算。

用法示例：
  python3 fetch_market_data.py --market 全部 --output live_stock_pool.csv
  python3 fetch_market_data.py --market 港股 --watchlist my_watchlist.csv --output hk_live.csv
  python3 fetch_market_data.py --offline-demo --output demo_live_pool.csv
"""

import argparse
import concurrent.futures
import csv
import datetime
import json
import math
import os
import ssl
import statistics
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from wen_factor_screener import calc_residual_momentum, infer_market, normalize_code


# =========================
# 1. 内置三大市场高流动性默认候选池（共 45 只，覆盖价值/红利/科技/消费/周期）
# =========================
DEFAULT_WATCHLIST: List[Dict[str, str]] = [
    # 港股 (15)
    {"code": "00700.HK", "name": "腾讯控股", "market": "港股", "industry": "互联网", "em_secid": "116.00700"},
    {"code": "09988.HK", "name": "阿里巴巴-W", "market": "港股", "industry": "电商云服务", "em_secid": "116.09988"},
    {"code": "03690.HK", "name": "美团-W", "market": "港股", "industry": "本地生活", "em_secid": "116.03690"},
    {"code": "01810.HK", "name": "小米集团-W", "market": "港股", "industry": "消费电子", "em_secid": "116.01810"},
    {"code": "00941.HK", "name": "中国移动", "market": "港股", "industry": "通信运营", "em_secid": "116.00941"},
    {"code": "00883.HK", "name": "中国海洋石油", "market": "港股", "industry": "石油能源", "em_secid": "116.00883"},
    {"code": "00939.HK", "name": "建设银行", "market": "港股", "industry": "金融银行", "em_secid": "116.00939"},
    {"code": "01398.HK", "name": "工商银行", "market": "港股", "industry": "金融银行", "em_secid": "116.01398"},
    {"code": "01088.HK", "name": "中国神华", "market": "港股", "industry": "能源煤炭", "em_secid": "116.01088"},
    {"code": "02318.HK", "name": "中国平安", "market": "港股", "industry": "非银金融", "em_secid": "116.02318"},
    {"code": "00005.HK", "name": "汇丰控股", "market": "港股", "industry": "金融银行", "em_secid": "116.00005"},
    {"code": "00388.HK", "name": "香港交易所", "market": "港股", "industry": "非银金融", "em_secid": "116.00388"},
    {"code": "01299.HK", "name": "友邦保险", "market": "港股", "industry": "非银金融", "em_secid": "116.01299"},
    {"code": "02020.HK", "name": "安踏体育", "market": "港股", "industry": "纺织服装", "em_secid": "116.02020"},
    {"code": "09999.HK", "name": "网易-S", "market": "港股", "industry": "互联网", "em_secid": "116.09999"},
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
    # A股 (25)
    {"code": "600519.SH", "name": "贵州茅台", "market": "A股", "industry": "食品饮料", "em_secid": "1.600519"},
    {"code": "600900.SH", "name": "长江电力", "market": "A股", "industry": "公用事业", "em_secid": "1.600900"},
    {"code": "601088.SH", "name": "中国神华", "market": "A股", "industry": "煤炭开采", "em_secid": "1.601088"},
    {"code": "600036.SH", "name": "招商银行", "market": "A股", "industry": "银行", "em_secid": "1.600036"},
    {"code": "000333.SZ", "name": "美的集团", "market": "A股", "industry": "家用电器", "em_secid": "0.000333"},
    {"code": "601899.SH", "name": "紫金矿业", "market": "A股", "industry": "有色金属", "em_secid": "1.601899"},
    {"code": "300750.SZ", "name": "宁德时代", "market": "A股", "industry": "电力设备", "em_secid": "0.300750"},
    {"code": "600941.SH", "name": "中国移动", "market": "A股", "industry": "通信运营", "em_secid": "1.600941"},
    {"code": "002594.SZ", "name": "比亚迪", "market": "A股", "industry": "汽车制造", "em_secid": "0.002594"},
    {"code": "601318.SH", "name": "中国平安", "market": "A股", "industry": "保险", "em_secid": "1.601318"},
    {"code": "600887.SH", "name": "伊利股份", "market": "A股", "industry": "食品饮料", "em_secid": "1.600887"},
    {"code": "601857.SH", "name": "中国石油", "market": "A股", "industry": "石油石化", "em_secid": "1.601857"},
    {"code": "000858.SZ", "name": "五粮液", "market": "A股", "industry": "食品饮料", "em_secid": "0.000858"},
    {"code": "300760.SZ", "name": "迈瑞医疗", "market": "A股", "industry": "医疗器械", "em_secid": "0.300760"},
    {"code": "600276.SH", "name": "恒瑞医药", "market": "A股", "industry": "医药生物", "em_secid": "1.600276"},
    {"code": "601398.SH", "name": "工商银行", "market": "A股", "industry": "银行", "em_secid": "1.601398"},
    {"code": "601939.SH", "name": "建设银行", "market": "A股", "industry": "银行", "em_secid": "1.601939"},
    {"code": "600938.SH", "name": "中国海油", "market": "A股", "industry": "石油石化", "em_secid": "1.600938"},
    {"code": "000651.SZ", "name": "格力电器", "market": "A股", "industry": "家用电器", "em_secid": "0.000651"},
    {"code": "600690.SH", "name": "海尔智家", "market": "A股", "industry": "家用电器", "em_secid": "1.600690"},
    {"code": "601288.SH", "name": "农业银行", "market": "A股", "industry": "银行", "em_secid": "1.601288"},
    {"code": "601166.SH", "name": "兴业银行", "market": "A股", "industry": "银行", "em_secid": "1.601166"},
    {"code": "601668.SH", "name": "中国建筑", "market": "A股", "industry": "基础建设", "em_secid": "1.601668"},
    {"code": "600406.SH", "name": "国电南瑞", "market": "A股", "industry": "电网设备", "em_secid": "1.600406"},
    {"code": "002415.SZ", "name": "海康威视", "market": "A股", "industry": "计算机设备", "em_secid": "0.002415"},
    # 美股 (25)
    {"code": "AAPL", "name": "苹果", "market": "美股", "industry": "信息技术", "em_secid": "105.AAPL"},
    {"code": "MSFT", "name": "微软", "market": "美股", "industry": "信息技术", "em_secid": "105.MSFT"},
    {"code": "GOOGL", "name": "谷歌-A", "market": "美股", "industry": "通信服务", "em_secid": "105.GOOGL"},
    {"code": "META", "name": "Meta", "market": "美股", "industry": "通信服务", "em_secid": "105.META"},
    {"code": "NVDA", "name": "英伟达", "market": "美股", "industry": "半导体", "em_secid": "105.NVDA"},
    {"code": "AVGO", "name": "博通", "market": "美股", "industry": "半导体", "em_secid": "105.AVGO"},
    {"code": "AMZN", "name": "亚马逊", "market": "美股", "industry": "可选消费", "em_secid": "105.AMZN"},
    {"code": "BRK.B", "name": "伯克希尔-B", "market": "美股", "industry": "金融投资", "em_secid": "106.BRK_B"},
    {"code": "JPM", "name": "摩根大通", "market": "美股", "industry": "金融银行", "em_secid": "106.JPM"},
    {"code": "XOM", "name": "埃克森美孚", "market": "美股", "industry": "能源", "em_secid": "106.XOM"},
    {"code": "CVX", "name": "雪佛龙", "market": "美股", "industry": "能源", "em_secid": "106.CVX"},
    {"code": "JNJ", "name": "强生", "market": "美股", "industry": "医疗保健", "em_secid": "106.JNJ"},
    {"code": "UNH", "name": "联合健康", "market": "美股", "industry": "医疗保健", "em_secid": "106.UNH"},
    {"code": "PG", "name": "宝洁", "market": "美股", "industry": "必需消费", "em_secid": "106.PG"},
    {"code": "KO", "name": "可口可乐", "market": "美股", "industry": "必需消费", "em_secid": "106.KO"},
    {"code": "LLY", "name": "礼来", "market": "美股", "industry": "医疗保健", "em_secid": "106.LLY"},
    {"code": "WMT", "name": "沃尔玛", "market": "美股", "industry": "日常消费品", "em_secid": "105.WMT"},
    {"code": "COST", "name": "好市多", "market": "美股", "industry": "日常消费品", "em_secid": "105.COST"},
    {"code": "HD", "name": "家得宝", "market": "美股", "industry": "非日常生活消费品", "em_secid": "106.HD"},
    {"code": "V", "name": "威萨", "market": "美股", "industry": "金融", "em_secid": "106.V"},
    {"code": "MA", "name": "万事达", "market": "美股", "industry": "金融", "em_secid": "106.MA"},
    {"code": "ABBV", "name": "艾伯维", "market": "美股", "industry": "医疗保健", "em_secid": "106.ABBV"},
    {"code": "MRK", "name": "默沙东", "market": "美股", "industry": "医疗保健", "em_secid": "106.MRK"},
    {"code": "ORCL", "name": "甲骨文", "market": "美股", "industry": "信息技术", "em_secid": "106.ORCL"},
    {"code": "CSCO", "name": "思科", "market": "美股", "industry": "信息技术", "em_secid": "105.CSCO"},
]

BENCHMARK_CONFIG: Dict[str, Dict[str, str]] = {
    "港股": {"name": "恒生指数", "em_secid": "100.HSI", "yf_symbol": "^HSI"},
    "A股": {"name": "沪深300", "em_secid": "1.000300", "yf_symbol": "000300.SS"},
    "美股": {"name": "标普500", "em_secid": "100.SPX", "yf_symbol": "^GSPC"},
}


# =========================
# 2. 代码转换与 HTTP 请求封装
# =========================
def to_eastmoney_secids(code: str, market: str, explicit_secid: str = "") -> List[str]:
    """将统一代码转为东方财富 secid 候选列表（美股始终附带另一交易所作转板/前缀兜底）"""
    c = normalize_code(code)
    if explicit_secid:
        if market == "美股" and "." in explicit_secid:
            prefix, sym = explicit_secid.split(".", 1)
            alt_prefix = "105" if prefix == "106" else "106"
            return [explicit_secid, f"{alt_prefix}.{sym}"]
        return [explicit_secid]
    if market == "港股" or c.endswith(".HK"):
        num = c.replace(".HK", "").lstrip("HK").zfill(5)
        return [f"116.{num}"]
    if market == "A股" or c.endswith((".SH", ".SZ", ".BJ")):
        pure = c.split(".")[0]
        prefix = "1" if pure.startswith(("5", "6", "9")) else "0"
        return [f"{prefix}.{pure}"]
    # 美股：点号在东财中转为下划线
    us_sym = c.replace(".", "_")
    return [f"105.{us_sym}", f"106.{us_sym}"]


def to_yahoo_symbol(code: str, market: str) -> str:
    c = normalize_code(code)
    if market == "港股" or c.endswith(".HK"):
        num = c.replace(".HK", "").zfill(4)
        if len(num) == 5 and num.startswith("0"):
            num = num[1:]
        return f"{num}.HK"
    if market == "A股" or c.endswith((".SH", ".SZ")):
        if c.endswith(".SH"):
            return c.replace(".SH", ".SS")
        return c
    return c.replace(".", "-")


def http_get_json(url: str, timeout: float = 10.0) -> Optional[Dict[str, Any]]:
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://quote.eastmoney.com/",
    }
    req = urllib.request.Request(url, headers=headers)
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


# =========================
# 3. 东方财富 / Yahoo K线与横截面指标解析
# =========================
def fetch_em_klines(secid: str, klt: int = 103, limit: int = 36, timeout: float = 10.0) -> List[Dict[str, Any]]:
    """拉取东方财富前复权 K 线：klt=103 月线，klt=101 日线"""
    params = urllib.parse.urlencode(
        {
            "secid": secid,
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
            "klt": str(klt),
            "fqt": "1",
            "end": "20500101",
            "lmt": str(limit),
        }
    )
    url = f"https://push2his.eastmoney.com/api/qt/stock/kline/get?{params}"
    data = http_get_json(url, timeout=timeout)
    if not data or not data.get("data") or not data["data"].get("klines"):
        return []

    bars = []
    for line in data["data"]["klines"]:
        parts = str(line).split(",")
        if len(parts) < 7:
            continue
        try:
            bars.append(
                {
                    "date": parts[0],
                    "ym": parts[0][:7],
                    "close": float(parts[2]),
                    "turnover": float(parts[6]),
                }
            )
        except ValueError:
            continue
    return bars


def fetch_yahoo_bars(yf_symbol: str, range_str: str = "3y", interval: str = "1mo", timeout: float = 10.0) -> List[Dict[str, Any]]:
    """备用通道：拉取 Yahoo Finance 历史月线或日线"""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(yf_symbol)}?range={range_str}&interval={interval}"
    data = http_get_json(url, timeout=timeout)
    try:
        res = data["chart"]["result"][0]
        ts_list = res["timestamp"]
        ind = res["indicators"]
        closes = (ind.get("adjclose") or [{}])[0].get("adjclose") or ind["quote"][0]["close"]
    except (TypeError, KeyError, IndexError):
        return []

    bars = []
    for ts, close in zip(ts_list, closes):
        if close is None or close <= 0:
            continue
        dt = datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
        bars.append({"date": dt.strftime("%Y-%m-%d"), "ym": dt.strftime("%Y-%m"), "close": float(close), "turnover": 0.0})
    return bars


def fetch_yahoo_monthly_bars(yf_symbol: str, timeout: float = 10.0) -> List[Dict[str, Any]]:
    return fetch_yahoo_bars(yf_symbol, range_str="3y", interval="1mo", timeout=timeout)


def normalize_debt_ratio(val: Optional[float], market: str) -> float:
    """统一资产负债率为百分数：港/美股接口返回小数比例（如 0.45）时自动乘以 100"""
    if val is None:
        return 50.0
    if market != "A股" and 0.0 < val <= 1.2:
        return round(val * 100.0, 2)
    return round(val, 2)


def fetch_em_batch_quotes(items: List[Dict[str, str]], timeout: float = 12.0) -> Dict[str, Dict[str, Any]]:
    """
    通过东方财富 ulist.np 批量快照接口一次性拉取所有标的横截面财务指标（避免单股高频请求 502）：
    f2=最新价, f6=成交额(元), f12=代码, f14=名称, f20=总市值(元), f23=PB,
    f37=ROE%, f57=资产负债率, f100=行业, f115=PE_TTM, f133=股息率%
    """
    secid_to_item: Dict[str, Dict[str, str]] = {}
    all_secids: List[str] = []
    for it in items:
        sids = to_eastmoney_secids(it["code"], it["market"], it.get("em_secid", ""))
        for sid in sids:
            secid_to_item[sid] = it
            all_secids.append(sid)

    fields = "f2,f3,f6,f9,f12,f14,f18,f20,f23,f37,f57,f100,f115,f133"
    quote_map: Dict[str, Dict[str, Any]] = {}

    def clean(d: Dict[str, Any], k: str) -> Optional[float]:
        v = d.get(k)
        if v is None or v == "-":
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    # 分批每批最多 30 个 secid，稳妥且快速
    batch_size = 30
    for i in range(0, len(all_secids), batch_size):
        chunk = all_secids[i : i + batch_size]
        params = urllib.parse.urlencode({"fltt": "2", "secids": ",".join(chunk), "fields": fields})
        url = f"https://push2.eastmoney.com/api/qt/ulist.np/get?{params}"
        resp = http_get_json(url, timeout=timeout)
        diff_list = (resp or {}).get("data", {}).get("diff") or []
        for d in diff_list:
            raw_code = str(d.get("f12") or "").strip().upper()
            if not raw_code:
                continue
            # 匹配回原始 watchlist 中的 item
            matched_item = None
            for sid in chunk:
                it = secid_to_item[sid]
                sid_code = sid.split(".", 1)[1].upper() if "." in sid else sid.upper()
                pure = it["code"].split(".")[0].upper()
                if raw_code in {sid_code, pure, it["code"].upper(), it["code"].replace(".", "_").upper()}:
                    matched_item = it
                    break
            if not matched_item:
                continue
            mkt = matched_item["market"]
            mkt_cap_raw = clean(d, "f20")
            turnover_raw = clean(d, "f6")
            price = clean(d, "f2")
            if (price is None or price <= 0) and (mkt_cap_raw is None or mkt_cap_raw <= 0):
                continue

            pe_ttm = clean(d, "f115")
            if pe_ttm is None or abs(pe_ttm) < 1e-9:
                pe_ttm = clean(d, "f9")
            if pe_ttm is not None and abs(pe_ttm) < 1e-9:
                pe_ttm = None

            pb_val = clean(d, "f23")
            if pb_val is not None and abs(pb_val) < 1e-9:
                pb_val = None

            prev_close = clean(d, "f18")
            chg_pct = clean(d, "f3")
            roe_val = clean(d, "f37")
            div_val = clean(d, "f133")
            debt_raw = clean(d, "f57")

            candidate_q = {
                "name": str(d.get("f14") or "").strip(),
                "industry": str(d.get("f100") or "").strip(),
                "price": round(price, 3) if price is not None and price > 0 else None,
                "prev_close": round(prev_close, 3) if prev_close is not None and prev_close > 0 else None,
                "chg_pct": round(chg_pct, 2) if chg_pct is not None else None,
                "mkt_cap_yi": round(mkt_cap_raw / 1e8, 2) if mkt_cap_raw is not None and mkt_cap_raw > 0 else 0.0,
                "turnover_wan": round(turnover_raw / 1e4, 2) if turnover_raw is not None and turnover_raw > 0 else 0.0,
                "pe": round(pe_ttm, 2) if pe_ttm is not None else None,
                "pb": round(pb_val, 2) if pb_val is not None else None,
                "div_yield": round(max(0.0, div_val), 2) if div_val is not None else None,
                "roe": round(roe_val, 2) if roe_val is not None else None,
                "debt": normalize_debt_ratio(debt_raw, mkt) if debt_raw is not None else None,
            }
            existing = quote_map.get(matched_item["code"])
            if existing and existing.get("price") and (not candidate_q.get("price") or (existing.get("pe") is not None and candidate_q.get("pe") is None)):
                continue
            quote_map[matched_item["code"]] = candidate_q
    return quote_map


def fetch_em_quote(secid: str, market: str = "A股", timeout: float = 10.0) -> Optional[Dict[str, Any]]:
    """单股快照备用函数"""
    params = urllib.parse.urlencode(
        {
            "secid": secid,
            "fields": "f43,f48,f57,f58,f59,f116,f127,f162,f164,f167,f173,f188",
        }
    )
    url = f"https://push2.eastmoney.com/api/qt/stock/get?{params}"
    resp = http_get_json(url, timeout=timeout)
    if not resp or not resp.get("data"):
        return None
    d = resp["data"]

    def clean(k: str) -> Optional[float]:
        v = d.get(k)
        if v is None or v == "-":
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    decimals = int(clean("f59") or 2)
    scale = 10 ** decimals
    price_raw = clean("f43")
    pe_raw = clean("f164")
    if pe_raw is None or abs(pe_raw) < 1e-9:
        pe_raw = clean("f162")
    if pe_raw is not None and abs(pe_raw) < 1e-9:
        pe_raw = None
    pb_raw = clean("f167")
    if pb_raw is not None and abs(pb_raw) < 1e-9:
        pb_raw = None
    mkt_cap_raw = clean("f116")
    turnover_raw = clean("f48")
    roe_raw = clean("f173")
    debt_raw = clean("f188")

    return {
        "name": str(d.get("f58") or "").strip(),
        "industry": str(d.get("f127") or "").strip(),
        "price": round(price_raw / scale, 3) if price_raw is not None and price_raw > 0 else None,
        "mkt_cap_yi": round(mkt_cap_raw / 1e8, 2) if mkt_cap_raw is not None and mkt_cap_raw > 0 else 0.0,
        "turnover_wan": round(turnover_raw / 1e4, 2) if turnover_raw is not None and turnover_raw > 0 else 0.0,
        "pe": round(pe_raw / 100.0, 2) if pe_raw is not None else None,
        "pb": round(pb_raw / 100.0, 2) if pb_raw is not None else None,
        "div_yield": None,
        "roe": round(roe_raw, 2) if roe_raw is not None else None,
        "debt": normalize_debt_ratio(debt_raw, market) if debt_raw is not None else None,
    }


# =========================
# 4. 收益率对齐、OLS 残差动量与难度参考分计算
# =========================
def bars_to_monthly_returns(bars: List[Dict[str, Any]]) -> Dict[str, float]:
    """将按时间升序排列的月线转为 {YYYY-MM: 月收益率} 字典"""
    ordered = sorted(bars, key=lambda b: b["ym"])
    out: Dict[str, float] = {}
    for i in range(1, len(ordered)):
        prev_c = ordered[i - 1]["close"]
        curr_c = ordered[i]["close"]
        if prev_c > 0 and curr_c > 0:
            out[ordered[i]["ym"]] = (curr_c / prev_c) - 1.0
    return out


def compute_price_factors(
    stock_bars: List[Dict[str, Any]],
    bench_monthly_returns: Dict[str, float],
) -> Dict[str, Optional[float]]:
    """从月K线和基准收益率计算：OLS残差动量、6月涨幅%、1月涨幅%、年化波动率%、日均成交额估算"""
    if len(stock_bars) < 3:
        return {"res_mom": None, "ret_6m": 0.0, "ret_1m": 0.0, "vol": 25.0, "avg_daily_turnover_wan": None}

    ordered = sorted(stock_bars, key=lambda b: b["ym"])
    closes = [b["close"] for b in ordered]
    ret_1m = ((closes[-1] / closes[-2]) - 1.0) * 100.0 if closes[-2] > 0 else 0.0
    idx_6m = max(0, len(closes) - 7)
    ret_6m = ((closes[-1] / closes[idx_6m]) - 1.0) * 100.0 if closes[idx_6m] > 0 else 0.0

    stock_rets = bars_to_monthly_returns(ordered)
    recent_rets = list(stock_rets.values())[-24:]
    if len(recent_rets) >= 4:
        vol = statistics.stdev(recent_rets) * math.sqrt(12.0) * 100.0
    else:
        vol = 25.0

    # 与对应市场基准按 YYYY-MM 严格对齐后计算学术版 OLS 残差动量
    common_yms = sorted(set(stock_rets.keys()) & set(bench_monthly_returns.keys()))
    res_mom = None
    if len(common_yms) >= 12:
        s_seq = [stock_rets[ym] for ym in common_yms]
        m_seq = [bench_monthly_returns[ym] for ym in common_yms]
        res_mom = calc_residual_momentum(s_seq, m_seq, skip_recent_months=1)

    # 最近 3 个月月成交额估算日均成交额（万）
    recent_turnovers = [b.get("turnover", 0.0) for b in ordered[-3:] if b.get("turnover", 0.0) > 0]
    avg_daily_wan = None
    if recent_turnovers:
        avg_daily_wan = (sum(recent_turnovers) / len(recent_turnovers)) / 21.0 / 1e4

    return {
        "res_mom": round(res_mom, 4) if res_mom is not None else None,
        "ret_6m": round(ret_6m, 2),
        "ret_1m": round(ret_1m, 2),
        "vol": round(max(vol, 5.0), 2),
        "avg_daily_turnover_wan": round(avg_daily_wan, 2) if avg_daily_wan is not None else None,
    }


def evaluate_market_objective_difficulty(daily_bars: List[Dict[str, Any]]) -> Dict[str, Any]:
    """根据指数近 200 日收盘价计算滑块1（波动率）、滑块2（趋势均线）与客观基础操作难度 (30~88)"""
    if len(daily_bars) < 30:
        return {
            "vol_20d_pct": None,
            "slider1_vol_score": 10,
            "slider2_trend_score": 10,
            "objective_difficulty": 60.0,
            "above_ma60": None,
            "above_ma200": None,
        }

    closes = [b["close"] for b in sorted(daily_bars, key=lambda x: x["date"])]
    rets_20 = [(closes[i] / closes[i - 1]) - 1.0 for i in range(max(1, len(closes) - 20), len(closes)) if closes[i - 1] > 0]
    vol_20d = statistics.stdev(rets_20) * math.sqrt(252.0) * 100.0 if len(rets_20) >= 5 else 18.0

    # 年化20日波动率 10% -> 2分，20% -> 10分，35%+ -> 20分
    s1 = int(round(max(0.0, min(20.0, (vol_20d - 8.0) / 27.0 * 20.0))))

    last_c = closes[-1]
    ma60 = sum(closes[-60:]) / min(len(closes), 60)
    ma200 = sum(closes[-200:]) / min(len(closes), 200)
    above_ma60 = last_c >= ma60
    above_ma200 = last_c >= ma200

    if above_ma60 and above_ma200:
        s2 = 4 if last_c > ma60 * 1.03 else 6
    elif above_ma200 and not above_ma60:
        s2 = 12
    elif not above_ma200 and above_ma60:
        s2 = 14
    else:
        s2 = 18

    # 综合波动与双均线趋势映射客观基础操作难度（范围 30~88：顺风低波~40、震荡~58、破位高波>=76触发避险）
    obj_diff = round(max(30.0, min(88.0, 30.0 + (s1 + s2) * 1.45)), 1)

    return {
        "last_close": round(last_c, 2),
        "ma60": round(ma60, 2),
        "ma200": round(ma200, 2),
        "vol_20d_pct": round(vol_20d, 2),
        "above_ma60": above_ma60,
        "above_ma200": above_ma200,
        "slider1_vol_score": s1,
        "slider2_trend_score": s2,
        "objective_difficulty": obj_diff,
    }


# =========================
# 5. 股票列表加载与并发采集管线
# =========================
def load_watchlist(path: str, market_filter: str) -> List[Dict[str, str]]:
    if not path:
        items = list(DEFAULT_WATCHLIST)
    else:
        items = []
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            sample = f.read(1024)
            f.seek(0)
            if "," in sample:
                for r in csv.DictReader(f):
                    code = normalize_code(r.get("股票代码") or r.get("code") or "")
                    if not code:
                        continue
                    mkt = infer_market(code, r.get("市场") or r.get("market") or "")
                    items.append(
                        {
                            "code": code,
                            "name": (r.get("股票名称") or r.get("name") or code).strip(),
                            "market": mkt,
                            "industry": (r.get("行业") or r.get("industry") or "-").strip(),
                            "em_secid": (r.get("em_secid") or "").strip(),
                        }
                    )
            else:
                for line in f:
                    code = normalize_code(line.strip())
                    if code and not code.startswith("#"):
                        items.append({"code": code, "name": code, "market": infer_market(code), "industry": "-", "em_secid": ""})

    if market_filter != "全部":
        items = [x for x in items if x["market"] == market_filter]
    return items


def fetch_one_stock(
    item: Dict[str, str],
    bench_map: Dict[str, Dict[str, float]],
    batch_quotes: Optional[Dict[str, Dict[str, Any]]] = None,
    timeout: float = 10.0,
) -> Optional[Dict[str, Any]]:
    code = item["code"]
    market = item["market"]
    secids = to_eastmoney_secids(code, market, item.get("em_secid", ""))

    quote = dict((batch_quotes or {}).get(code) or {})
    used_secid = secids[0]
    # 若批量快照缺失，或缺失关键估值/市值字段，自动通过单股快照逐交易所补抓（严禁编造假默认值）
    if (not quote) or (not quote.get("price")) or (quote.get("pe") is None) or (quote.get("mkt_cap_yi", 0.0) <= 0):
        for sid in secids:
            q = fetch_em_quote(sid, market=market, timeout=timeout)
            if q and (q.get("price") or q.get("mkt_cap_yi")):
                used_secid = sid
                for k, v in q.items():
                    if v is not None and (quote.get(k) is None or quote.get(k) == "" or (k == "mkt_cap_yi" and quote.get(k, 0.0) <= 0)):
                        quote[k] = v
                if quote.get("price") and quote.get("pe") is not None and quote.get("mkt_cap_yi", 0.0) > 0:
                    break

    bars: List[Dict[str, Any]] = []
    for sid in [used_secid] + [s for s in secids if s != used_secid]:
        b = fetch_em_klines(sid, klt=103, limit=36, timeout=timeout)
        if len(b) > len(bars):
            bars = b
        if len(bars) >= 12:
            break
    if len(bars) < 12:
        yf_bars = fetch_yahoo_monthly_bars(to_yahoo_symbol(code, market), timeout=timeout)
        if len(yf_bars) > len(bars):
            bars = yf_bars

    if not quote and not bars:
        return None

    pf = compute_price_factors(bars, bench_map.get(market, {}))
    turnover_wan = pf["avg_daily_turnover_wan"] or quote.get("turnover_wan") or 0.0

    pe_val = quote.get("pe")
    pb_val = quote.get("pb")
    roe_val = quote.get("roe")
    # 东财美股个别标的（如 XOM）f115/f9 返回 0 缺失但 PB 与 ROE 有效：用财务恒等式 PE = PB / (ROE/100) 客观推算
    if pe_val is None and pb_val is not None and pb_val > 0 and roe_val is not None and roe_val > 1.0:
        pe_val = round(pb_val / (roe_val / 100.0), 2)

    return {
        "股票代码": code,
        "股票名称": quote.get("name") or item["name"],
        "市场": market,
        "行业": quote.get("industry") or item["industry"] or "-",
        "最新价": quote.get("price") or (round(bars[-1]["close"], 3) if bars else ""),
        "总市值_亿": quote.get("mkt_cap_yi") if quote.get("mkt_cap_yi") else "",
        "日均成交额_万": round(turnover_wan, 2) if turnover_wan > 0 else "",
        "PE_TTM": pe_val if pe_val is not None else "",
        "PB": pb_val if pb_val is not None else "",
        "股息回购率_%": quote.get("div_yield") if quote.get("div_yield") is not None else 0.0,
        "ROE_%": roe_val if roe_val is not None else "",
        "资产负债率_%": quote.get("debt") if quote.get("debt") is not None else "",
        "残差动量得分": pf["res_mom"] if pf["res_mom"] is not None else "",
        "近6月涨幅_%": pf["ret_6m"],
        "近1月涨幅_%": pf["ret_1m"],
        "年化波动率_%": pf["vol"],
    }


def generate_offline_demo_pool(watchlist: List[Dict[str, str]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    离线自检模式：构造确定性的 24 个月基准与个股历史收盘价序列，
    真实跑通 bars_to_monthly_returns + calc_residual_momentum 全管线。
    """
    months = [f"2024-{m:02d}" for m in range(1, 13)] + [f"2025-{m:02d}" for m in range(1, 13)]
    bench_bars_map: Dict[str, List[Dict[str, Any]]] = {}
    bench_rets_map: Dict[str, Dict[str, float]] = {}

    for mkt_idx, mkt in enumerate(["港股", "A股", "美股"]):
        bars = []
        price = 100.0
        for t, ym in enumerate(months):
            ret = 0.008 + 0.03 * math.sin((t + 1) * 0.7 + mkt_idx)
            price *= (1.0 + ret)
            bars.append({"date": f"{ym}-28", "ym": ym, "close": round(price, 4), "turnover": 1e10})
        bench_bars_map[mkt] = bars
        bench_rets_map[mkt] = bars_to_monthly_returns(bars)

    rows = []
    for idx, item in enumerate(watchlist):
        mkt = item["market"]
        b_rets = bench_rets_map[mkt]
        alpha_m = ((idx % 7) - 2.5) * 0.006
        beta = 0.75 + (idx % 5) * 0.15
        bars = []
        price = 50.0 + (idx % 9) * 15.0
        for t, ym in enumerate(months):
            if t == 0:
                bars.append({"date": f"{ym}-28", "ym": ym, "close": round(price, 4), "turnover": 5e9})
                continue
            m_ret = b_rets.get(ym, 0.0)
            eps = alpha_m + 0.015 * math.cos((t + idx) * 1.1)
            price *= max(0.7, 1.0 + beta * m_ret + eps)
            bars.append({"date": f"{ym}-28", "ym": ym, "close": round(price, 4), "turnover": 4e9 + idx * 3e8})

        pf = compute_price_factors(bars, b_rets)
        rows.append(
            {
                "股票代码": item["code"],
                "股票名称": item["name"],
                "市场": mkt,
                "行业": item["industry"],
                "最新价": round(bars[-1]["close"], 2),
                "总市值_亿": round(300.0 + (idx * 217) % 15000, 1),
                "日均成交额_万": round(pf["avg_daily_turnover_wan"] or 50000.0, 1),
                "PE_TTM": round(6.5 + (idx * 3.7) % 28.0, 1),
                "PB": round(0.7 + (idx * 0.65) % 6.5, 2),
                "股息回购率_%": round(1.0 + (idx * 1.3) % 6.8, 2),
                "ROE_%": round(10.0 + (idx * 2.9) % 24.0, 1),
                "资产负债率_%": round(22.0 + (idx * 7.0) % 65.0, 1),
                "残差动量得分": pf["res_mom"],
                "近6月涨幅_%": pf["ret_6m"],
                "近1月涨幅_%": pf["ret_1m"],
                "年化波动率_%": pf["vol"],
            }
        )

    snapshot = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "mode": "offline_demo",
        "benchmarks": {
            mkt: {
                "name": BENCHMARK_CONFIG[mkt]["name"],
                "slider1_vol_score": 10,
                "slider2_trend_score": 8,
                "objective_difficulty": 56.1,
            }
            for mkt in ["港股", "A股", "美股"]
        },
    }
    return rows, snapshot


def save_pool_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "股票代码", "股票名称", "市场", "行业", "最新价", "总市值_亿", "日均成交额_万",
        "PE_TTM", "PB", "股息回购率_%", "ROE_%", "资产负债率_%", "残差动量得分",
        "近6月涨幅_%", "近1月涨幅_%", "年化波动率_%",
    ]
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fields})
    os.replace(tmp_path, path)


def main() -> int:
    parser = argparse.ArgumentParser(description="文主任多市场实盘行情与 OLS 残差动量采集器")
    parser.add_argument("--market", default="全部", choices=["全部", "港股", "A股", "美股"], help="抓取目标市场")
    parser.add_argument("--watchlist", default="", help="可选：自定义股票列表 CSV/TXT 路径")
    parser.add_argument("--output", default="live_stock_pool.csv", help="输出标准股票池 CSV 路径")
    parser.add_argument("--snapshot", default="market_snapshot.json", help="输出市场宏观难度参考快照 JSON")
    parser.add_argument("--workers", type=int, default=6, help="并发抓取线程数")
    parser.add_argument("--timeout", type=float, default=10.0, help="单次网络请求超时秒数")
    parser.add_argument("--offline-demo", action="store_true", help="离线演示/自检模式（不访问外网）")
    args = parser.parse_args()

    watchlist = load_watchlist(args.watchlist, args.market)
    if not watchlist:
        print("[错误] 股票列表为空，请检查 --watchlist 或 --market 参数。", file=sys.stderr)
        return 1

    if args.offline_demo:
        rows, snapshot = generate_offline_demo_pool(watchlist)
        save_pool_csv(args.output, rows)
        with open(args.snapshot, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, ensure_ascii=False, indent=2)
        print(f"[离线自检完成] 已生成 {len(rows)} 只标的（含真实 OLS 残差动量）-> {os.path.abspath(args.output)}")
        return 0

    print(f"正在拉取三大市场基准指数月线与日线（用于 OLS 残差动量与难度参考分）...")
    bench_monthly_map: Dict[str, Dict[str, float]] = {}
    bench_snapshot: Dict[str, Any] = {}

    for mkt, cfg in BENCHMARK_CONFIG.items():
        if args.market != "全部" and args.market != mkt:
            continue
        m_bars = fetch_em_klines(cfg["em_secid"], klt=103, limit=36, timeout=args.timeout)
        if len(m_bars) < 12:
            m_bars = fetch_yahoo_monthly_bars(cfg["yf_symbol"], timeout=args.timeout)
        bench_monthly_map[mkt] = bars_to_monthly_returns(m_bars)

        d_bars = fetch_em_klines(cfg["em_secid"], klt=101, limit=220, timeout=args.timeout)
        if len(d_bars) < 30:
            d_bars = fetch_yahoo_bars(cfg["yf_symbol"], range_str="1y", interval="1d", timeout=args.timeout)
        diff_info = evaluate_market_objective_difficulty(d_bars)
        bench_snapshot[mkt] = {"name": cfg["name"], "monthly_points": len(m_bars), **diff_info}
        print(
            f"  [基准] {mkt}({cfg['name']}): 月线 {len(m_bars)} 条, 日线 {len(d_bars)} 条 | "
            f"建议滑块1(波动)={diff_info['slider1_vol_score']}/20, 滑块2(均线)={diff_info['slider2_trend_score']}/20"
        )

    print(f"正在批量拉取 {len(watchlist)} 只标的实时估值与财务指标...")
    batch_quotes = fetch_em_batch_quotes(watchlist, timeout=max(args.timeout, 12.0))
    print(f"  批量快照成功匹配: {len(batch_quotes)}/{len(watchlist)} 只")

    print(f"正在并发拉取历史 36 个月K线并计算学术级 OLS 残差动量...")
    results: List[Dict[str, Any]] = []
    failed: List[str] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(args.workers, 4))) as pool:
        future_map = {
            pool.submit(fetch_one_stock, item, bench_monthly_map, batch_quotes, args.timeout): item for item in watchlist
        }
        for fut in concurrent.futures.as_completed(future_map):
            item = future_map[fut]
            try:
                res = fut.result()
                if res:
                    results.append(res)
                else:
                    failed.append(item["code"])
            except Exception:
                failed.append(item["code"])

    if not results:
        print(
            "[失败] 未能从外网获取到有效行情数据（请检查网络连接或防火墙，或使用 --offline-demo 离线自检）。",
            file=sys.stderr,
        )
        return 2

    # 完整性保护：避免外网临时限流时用空估值半成品覆盖完好的旧股票池
    valid_pe_cnt = sum(1 for r in results if r.get("PE_TTM") not in ("", None))
    if len(results) < max(1, int(len(watchlist) * 0.7)) or valid_pe_cnt < max(1, int(len(results) * 0.5)):
        print(
            f"[拒绝覆盖] 数据完整性不足（成功 {len(results)}/{len(watchlist)} 只，有效PE {valid_pe_cnt}/{len(results)} 只），保留原有股票池文件。",
            file=sys.stderr,
        )
        return 3

    # 按市场和代码稳定排序
    results.sort(key=lambda r: (r["市场"], r["股票代码"]))
    save_pool_csv(args.output, results)

    snapshot_obj = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "mode": "live",
        "count": len(results),
        "failed_count": len(failed),
        "failed_codes": failed,
        "benchmarks": bench_snapshot,
    }
    tmp_snap = f"{args.snapshot}.tmp.{os.getpid()}"
    with open(tmp_snap, "w", encoding="utf-8") as f:
        json.dump(snapshot_obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp_snap, args.snapshot)

    print(f"\n[抓取完成] 成功 {len(results)} 只，失败 {len(failed)} 只。")
    print(f"  股票池 CSV: {os.path.abspath(args.output)}")
    print(f"  宏观快照 JSON: {os.path.abspath(args.snapshot)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
