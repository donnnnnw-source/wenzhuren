#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文主任逻辑 · 多因子动态风控选股与调仓引擎 (纯 Python 标准库版，零第三方依赖)
================================================================================
核心方法论（源自财经博主“文主任”公开专栏与实证研究框架）：
1. 市场操作难度动态风控：难度大时降低总仓位、加重价值/质量防御权重并激活期权保护建议；
   难度小时提高总仓位、释放残差动量进攻权重。
2. Value and Momentum Everywhere：价值腿（EP + BP + 股息回购率）与残差动量腿双腿分散化，
   叠加质量因子防价值陷阱，高难度下辅以低波防御加分。
3. 市场有效性分层与实盘改造：硬性剔除小微盘、低流动性与亏损标的，限制单票仓位上限与
   单一行业集中度，避免扎堆单一赛道。
4. 月度调仓与现金流暴露：支持导入当前持仓生成精确买卖差额与参考股数，将新增现金流
   按目标仓位持续暴露于市场，拒绝主观 Buy the Dip 踏空。

用法示例：
  python3 wen_factor_screener.py
  python3 wen_factor_screener.py --input sample_stock_pool.csv --market 港股 --difficulty 62 --capital 200000 --cashflow 10000 --top 6
  python3 wen_factor_screener.py --input sample_stock_pool.csv --holdings sample_holdings.csv --market 港股 --difficulty 62
"""

import argparse
import csv
import json
import math
import os
import re
import statistics
from typing import Any, Dict, List, Optional, Tuple


# =========================
# 0. 分市场风控默认预设与券商列名映射
# =========================
MARKET_PRESETS: Dict[str, Dict[str, Any]] = {
    "全部": {
        "min_cap": 50.0,
        "min_turnover": 3000.0,
        "max_single_weight": 0.20,
        "max_industry_count": 2,
        "tip": "跨市场多因子视角：美股偏核心 Beta，港股/A股利用价值与残差动量挖掘统计超额 Alpha。",
    },
    "港股": {
        "min_cap": 50.0,
        "min_turnover": 2000.0,
        "max_single_weight": 0.20,
        "max_industry_count": 2,
        "tip": "港股处于弱式无效到弱式有效之间，将美股经典因子（残差动量 + 价值腿）平移并剔除小微盘效果突出。",
    },
    "A股": {
        "min_cap": 80.0,
        "min_turnover": 5000.0,
        "max_single_weight": 0.20,
        "max_industry_count": 2,
        "tip": "A股题材波动大，务必严格剔除小微盘与亏损股，用高股息价值腿 + 残差动量腿分散配置。",
    },
    "美股": {
        "min_cap": 100.0,
        "min_turnover": 10000.0,
        "max_single_weight": 0.20,
        "max_industry_count": 2,
        "tip": "美股高度有效且大盘 Beta 极强，建议宽基 ETF 打底，以高现金流回购价值股 + 强残差动量龙头做卫星增强。",
    },
}

# 支持东方财富、同花顺、富途牛牛、moomoo、雪球及英文标准表头
COLUMN_ALIASES: Dict[str, List[str]] = {
    "code": ["股票代码", "代码", "证券代码", "标的", "code", "Code", "ticker", "Ticker", "symbol", "Symbol"],
    "name": ["股票名称", "名称", "证券简称", "简称", "name", "Name"],
    "market": ["市场", "交易市场", "所属市场", "market", "Market"],
    "industry": ["行业", "所属行业", "申万行业", "板块", "industry", "Industry", "sector", "Sector"],
    "price": ["最新价", "现价", "收盘价", "当前价", "price", "Price", "close", "Close"],
    "mkt_cap": ["总市值_亿", "总市值(亿)", "总市值（亿）", "总市值", "市值", "market_cap", "MarketCap"],
    "turnover": ["日均成交额_万", "日均成交额(万)", "成交额_万", "成交额(万)", "日均成交额", "成交额", "turnover", "Turnover"],
    "pe": ["PE_TTM", "市盈率(TTM)", "市盈率（TTM）", "市盈率-动态", "市盈率(动)", "市盈率", "PE", "pe", "pe_ttm"],
    "pb": ["PB", "市净率", "市净率MRQ", "pb", "pb_mrq"],
    "sh_yield": [
        "股息回购率_%", "股息回购率(%)", "股东回报率_%", "股息率_%", "股息率(%)", "股息率（TTM）",
        "股息率", "股息率TTM", "dividend_yield", "sh_yield",
    ],
    "roe": ["ROE_%", "ROE(%)", "ROE", "净资产收益率", "净资产收益率(%)", "净资产收益率(加权)", "roe"],
    "debt": ["资产负债率_%", "资产负债率(%)", "资产负债率", "debt_ratio", "debt"],
    "res_mom": ["残差动量得分", "残差动量", "residual_momentum", "res_mom"],
    "ret_6m": ["近6月涨幅_%", "近6月涨跌幅", "6个月涨跌幅", "120日涨跌幅", "ret_6m"],
    "ret_1m": ["近1月涨幅_%", "近1月涨跌幅", "1个月涨跌幅", "20日涨跌幅", "ret_1m"],
    "vol": ["年化波动率_%", "年化波动率(%)", "波动率_%", "波动率", "volatility", "vol"],
}


# =========================
# 1. 学术级残差动量计算函数
# =========================
def calc_residual_momentum(
    stock_monthly_returns: List[float],
    market_monthly_returns: List[float],
    skip_recent_months: int = 1,
) -> Optional[float]:
    """
    计算 Blitz, Huij & Martens (2011) 经典残差动量 (Residual Momentum)：
    - 使用过去 12~36 个月个股月收益率对基准指数月收益率做 OLS 回归：
        r_i,t = alpha + beta * r_m,t + eps_i,t
    - 剔除最近 skip_recent_months 个月（避免短期反转噪声），取之前最多 11 个月残差：
        ResMom = mean(eps) / std(eps)
    """
    n = min(len(stock_monthly_returns), len(market_monthly_returns))
    if n < 12:
        return None

    x = market_monthly_returns[-n:]
    y = stock_monthly_returns[-n:]
    mean_x = sum(x) / n
    mean_y = sum(y) / n

    var_x = sum((xi - mean_x) ** 2 for xi in x)
    if var_x <= 1e-12:
        return None

    cov_xy = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
    beta = cov_xy / var_x
    alpha = mean_y - beta * mean_x

    residuals = [yi - (alpha + beta * xi) for xi, yi in zip(x, y)]
    end_idx = len(residuals) - max(0, skip_recent_months)
    start_idx = max(0, end_idx - 11)
    window = residuals[start_idx:end_idx]
    if len(window) < 6:
        return None

    std_res = statistics.stdev(window)
    if std_res <= 1e-12:
        return None
    return statistics.mean(window) / std_res


# =========================
# 2. 市场操作难度 → 仓位、因子权重与期权风控映射
# =========================
def get_regime_config(difficulty_score: float) -> Dict[str, Any]:
    """
    根据市场操作难度评分 (0~100) 返回建议总仓位、因子权重及期权风控参谋：
    - 0~30: 低难度（顺风进攻）
    - 31~55: 中低难度（均衡复利）
    - 56~75: 中高难度（震荡防御，加重价值与低波）
    - 76~100: 高难度（强风控避险 + 期权保护建议）
    """
    score = max(0.0, min(100.0, float(difficulty_score)))
    if score <= 30:
        return {
            "regime": "低难度 · 顺风进攻期",
            "level": "low",
            "target_position": 0.95,
            "weights": {"value": 0.25, "momentum": 0.60, "quality": 0.15},
            "low_vol_tilt": 0.0,
            "note": "趋势清晰、波动温和，保持高仓位暴露，动量腿主导进攻，价值腿打底。",
            "options_advice": {
                "active": False,
                "strategy": "无需额外买保护（可仅保留基础现金缓冲）",
                "hedge_budget_pct": 0.0,
                "detail": "隐含波动率与泡沫压力低，优先维持多头复利暴露，避免频繁支付期权时间价值损耗。",
            },
        }
    elif score <= 55:
        return {
            "regime": "中低难度 · 均衡复利期",
            "level": "medium_low",
            "target_position": 0.80,
            "weights": {"value": 0.35, "momentum": 0.45, "quality": 0.20},
            "low_vol_tilt": 0.05,
            "note": "正常震荡上行环境，Value + Momentum 双腿均衡配置，按月度纪律调仓。",
            "options_advice": {
                "active": False,
                "strategy": "以多因子自然分散为主，仅在重大财报/议息前关注备兑增厚",
                "hedge_budget_pct": 0.0,
                "detail": "价值腿与动量腿负相关性已能提供良好平滑效果，常规阶段保持简洁执行。",
            },
        }
    elif score <= 75:
        return {
            "regime": "中高难度 · 震荡防御期",
            "level": "medium_high",
            "target_position": 0.58,
            "weights": {"value": 0.50, "momentum": 0.25, "quality": 0.25},
            "low_vol_tilt": 0.12,
            "note": "波动放大或主线分歧，主动降低总仓位，大幅提高价值腿与质量腿压低回撤。",
            "options_advice": {
                "active": True,
                "strategy": "轻度对冲：领口策略 (Collar) 或 0.5%~1.0% 虚值指数 Put 保护",
                "hedge_budget_pct": 0.75,
                "detail": "对高弹性仓位可卖出 1~2 个月虚值 Call 贴补买入虚值 Put 成本，或用总资金约 0.75% 购买指数保护性看跌期权。",
            },
        }
    else:
        return {
            "regime": "高难度 · 强风控避险期",
            "level": "high",
            "target_position": 0.38,
            "weights": {"value": 0.55, "momentum": 0.15, "quality": 0.30},
            "low_vol_tilt": 0.20,
            "note": "宏观/泡沫/波动率发出强风控信号，严控仓位，仅保留高股息高现金流低波标的，配合期权风控。",
            "options_advice": {
                "active": True,
                "strategy": "强风控保护：1.0%~2.0% 指数保护 Put / 高事件波动窗口适度跨式 (Straddle)",
                "hedge_budget_pct": 1.5,
                "detail": "当泡沫与宏观指标达极值时，建议把股票仓位压降至 38% 左右，并预留约 1.5% 资金用于指数 Put 对冲尾部风险，或在大事件窗口用小仓位买方波动率策略对冲方向不确定性。",
            },
        }


# =========================
# 3. 通用数据清洗、单位标准化与多券商 CSV 解析
# =========================
def normalize_code(code: str) -> str:
    """统一标准化股票代码（保留原始大小写规范，去除多余空格）"""
    return str(code or "").strip().upper()


def normalize_industry_group(industry: str) -> str:
    """
    将不同数据源/市场的细分行业名称归并为统一风控大类，防止“银行/银行Ⅱ/保险/其他金融”
    因命名分裂穿透 max_industry_count=2 行业集中度限制。
    """
    raw = str(industry or "").strip()
    if not raw or raw == "-":
        return "-"
    if any(k in raw for k in ["银行", "保险", "金融", "证券", "非银", "信托"]):
        return "大金融"
    if any(k in raw for k in ["石油", "油气", "炼化", "天然气"]) or raw == "能源":
        return "油气能源"
    if "煤炭" in raw:
        return "煤炭能源"
    if any(k in raw for k in ["白酒", "食品", "食物", "饮料", "乳品", "日常消费", "必需消费"]):
        return "必需消费"
    if "家电" in raw:
        return "家用电器"
    if any(k in raw for k in ["通信", "通讯", "电讯"]):
        return "通信服务"
    if "半导体" in raw:
        return "半导体"
    if any(k in raw for k in ["互联网", "软件", "信息技术", "计算机", "资讯科技", "媒体"]):
        return "科技互联网"
    if any(k in raw for k in ["医药", "医疗", "制药", "生物"]):
        return "医药医疗"
    if any(k in raw for k in ["电商", "零售", "本地生活"]):
        return "电商零售"
    if any(k in raw for k in ["汽车", "乘用车"]):
        return "汽车制造"
    if any(k in raw for k in ["公用事业", "电力", "燃气", "水务"]):
        return "公用事业"
    return raw


def infer_market(code: str, raw_market: str = "") -> str:
    """优先使用显式市场字段，缺失时依据代码格式自动推断港股/A股/美股"""
    m = str(raw_market or "").strip()
    if m in {"港股", "HK", "hk", "港"}:
        return "港股"
    if m in {"A股", "CN", "cn", "沪深", "沪A", "深A", "A"}:
        return "A股"
    if m in {"美股", "US", "us", "美"}:
        return "美股"

    c = normalize_code(code)
    if c.endswith(".HK") or c.startswith("HK"):
        return "港股"
    if c.endswith((".SH", ".SZ", ".BJ", ".SS")) or re.fullmatch(r"(00|30|60|68|83|87|43)\d{4}", c):
        return "A股"
    if re.fullmatch(r"\d{4,5}", c):
        return "港股"
    if re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,6}", c):
        return "美股"
    return m or "A股"


def parse_number_with_unit(
    val: Any,
    target_unit: Optional[str] = None,
    default: Optional[float] = None,
) -> Optional[float]:
    """
    安全解析数值，兼容券商导出的千分位逗号、百分号、货币符号与中文单位（万/亿/万亿）。
    target_unit:
      - None: 普通数值（如 PE/PB/ROE%/股息率%）
      - 'yi': 统一换算为“亿”（用于总市值）
      - 'wan': 统一换算为“万”（用于日均成交额）
    """
    if val is None:
        return default
    if isinstance(val, (int, float)):
        if math.isnan(val) or math.isinf(val):
            return default
        return float(val)

    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "null", "-", "--", "—", "n/a", "亏损"}:
        return default

    # 清除常见货币符号、引号、空格和千分位逗号
    s = re.sub(r"^(HK\$|US\$|RMB|CNY|USD|HKD|[¥$€£])", "", s, flags=re.IGNORECASE)
    s = s.replace(",", "").replace('"', "").replace("'", "").replace("%", "").strip()
    if not s:
        return default

    multiplier = 1.0
    has_explicit_unit = False

    if s.endswith("万亿"):
        has_explicit_unit = True
        s = s[:-2]
        if target_unit == "yi":
            multiplier = 10000.0
        elif target_unit == "wan":
            multiplier = 1e8
        else:
            multiplier = 1e12
    elif s.endswith("亿"):
        has_explicit_unit = True
        s = s[:-1]
        if target_unit == "yi":
            multiplier = 1.0
        elif target_unit == "wan":
            multiplier = 10000.0
        else:
            multiplier = 1e8
    elif s.endswith("万"):
        has_explicit_unit = True
        s = s[:-1]
        if target_unit == "yi":
            multiplier = 1e-4
        elif target_unit == "wan":
            multiplier = 1.0
        else:
            multiplier = 1e4
    elif s.endswith(("B", "b")):
        has_explicit_unit = True
        s = s[:-1]
        # 1B = 10亿 = 100,000万
        if target_unit == "yi":
            multiplier = 10.0
        elif target_unit == "wan":
            multiplier = 100000.0
        else:
            multiplier = 1e9
    elif s.endswith(("M", "m")):
        has_explicit_unit = True
        s = s[:-1]
        # 1M = 0.01亿 = 100万
        if target_unit == "yi":
            multiplier = 0.01
        elif target_unit == "wan":
            multiplier = 100.0
        else:
            multiplier = 1e6
    elif s.endswith(("K", "k")):
        has_explicit_unit = True
        s = s[:-1]
        if target_unit == "yi":
            multiplier = 1e-5
        elif target_unit == "wan":
            multiplier = 0.1
        else:
            multiplier = 1e3

    try:
        num = float(s)
    except ValueError:
        return default

    # 若原始值不带单位但数值明显是“元/股元”量级（如总市值 > 1e8 视为元，自动换算为亿；成交额 > 1e7 视为元，换算为万）
    if not has_explicit_unit:
        if target_unit == "yi" and abs(num) >= 1e8:
            return num / 1e8
        if target_unit == "wan" and abs(num) >= 1e8:
            return num / 1e4

    return num * multiplier


def safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    return parse_number_with_unit(val, target_unit=None, default=default)


def get_field(row: Dict[str, Any], canonical_key: str) -> Any:
    """按别名表提取字段，避免漏匹配各种券商列名"""
    for alias in COLUMN_ALIASES.get(canonical_key, [canonical_key]):
        if alias in row and row[alias] is not None and str(row[alias]).strip() != "":
            return row[alias]
    return None


def winsorized_zscore(values: List[float], clip: float = 3.0) -> List[float]:
    """横截面 Z-Score 标准化 + ±3σ 去极值"""
    if not values:
        return []
    mean_v = statistics.mean(values)
    std_v = statistics.stdev(values) if len(values) > 1 else 0.0
    if std_v <= 1e-12:
        return [0.0 for _ in values]
    return [max(-clip, min(clip, (v - mean_v) / std_v)) for v in values]


def load_csv_rows(csv_path: str) -> List[Dict[str, str]]:
    """支持 UTF-8-SIG / UTF-8 / GB18030 / GBK 读取券商或自建 CSV，兼容带引号逗号"""
    encodings = ["utf-8-sig", "utf-8", "gb18030", "gbk"]
    last_err: Optional[Exception] = None
    for enc in encodings:
        try:
            with open(csv_path, "r", encoding=enc, newline="") as f:
                reader = csv.DictReader(f)
                rows = []
                for raw in reader:
                    cleaned = {}
                    for k, v in raw.items():
                        if k is None:
                            continue
                        cleaned[k.strip().lstrip("\ufeff")] = v.strip() if isinstance(v, str) else v
                    if any(val for val in cleaned.values()):
                        rows.append(cleaned)
                if rows:
                    return rows
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"无法读取 CSV 文件 {csv_path}: {last_err}")


# 兼容旧函数名
load_stocks = load_csv_rows


def allocate_capped_inv_vol_weights(
    vols: List[float],
    max_single_weight: float = 0.20,
    target_position: float = 1.0,
) -> List[float]:
    """
    按年化波动率倒数加权，并执行迭代式单票上限截断 + 剩余权重重归一化。
    注意：max_single_weight 为占「总资金」的上限（默认 20%）。
    在股票仓位内部等价于 cap_in_equity = min(1.0, max_single_weight / target_position)。
    若标的数过少导致 n * cap_in_equity < 1.0（例如只选 3 只、每只上限 20% 最多装 60%），
    则返回按 cap_in_equity 封顶的权重（实际未满部分保留现金），绝不悄悄突破单票上限；
    若未启用上限（max_single_weight <= 0 或 >= 1）则纯按反波动率归一化。
    """
    n = len(vols)
    if n == 0:
        return []

    raw_inv = [1.0 / max(v if v > 0 else 25.0, 10.0) for v in vols]
    if max_single_weight <= 0 or max_single_weight >= 1.0 or target_position <= 0:
        total_inv = sum(raw_inv) or 1.0
        return [x / total_inv for x in raw_inv]

    cap_in_equity = min(1.0, max_single_weight / target_position)
    # 若入选标的数量太少以至于全部顶格仍不足 100% 股票目标仓位，则每只严格封顶在 cap_in_equity
    if n * cap_in_equity <= 1.0 + 1e-12:
        return [cap_in_equity for _ in range(n)]

    weights = [0.0] * n
    free_indices = set(range(n))
    remaining_weight = 1.0

    while free_indices:
        free_inv_sum = sum(raw_inv[i] for i in free_indices)
        if free_inv_sum <= 1e-12:
            eq = remaining_weight / len(free_indices)
            for i in free_indices:
                weights[i] = min(eq, cap_in_equity)
            break

        exceeded = []
        for i in free_indices:
            proposed = remaining_weight * (raw_inv[i] / free_inv_sum)
            if proposed > cap_in_equity + 1e-12:
                exceeded.append(i)

        if not exceeded:
            for i in free_indices:
                weights[i] = remaining_weight * (raw_inv[i] / free_inv_sum)
            break

        for i in exceeded:
            weights[i] = cap_in_equity
            remaining_weight -= cap_in_equity
            free_indices.remove(i)

    return weights


# =========================
# 4. 核心多因子筛选、行业风控与仓位分配
# =========================
# v2 三市场差异化先验权重（经第1/1.5轮 Walk-Forward 与零偏差实验验证）
V2_MARKET_WEIGHTS: Dict[str, Dict[str, float]] = {
    "A股": {"value": 0.35, "momentum": 0.25, "quality": 0.20, "low_vol_tilt": 0.20},
    "港股": {"value": 0.40, "momentum": 0.20, "quality": 0.20, "low_vol_tilt": 0.20},
    "美股": {"value": 0.20, "momentum": 0.40, "quality": 0.28, "low_vol_tilt": 0.12},
}


def screen_stocks(
    rows: List[Dict[str, Any]],
    market_filter: str = "全部",
    min_mkt_cap: float = 50.0,
    min_turnover_wan: float = 3000.0,
    exclude_loss: bool = True,
    difficulty: float = 50.0,
    top_n: int = 8,
    total_capital: float = 200000.0,
    monthly_cashflow: float = 10000.0,
    max_single_weight: float = 0.20,
    max_industry_count: int = 2,
    custom_weights: Optional[Dict[str, float]] = None,
    residual_map: Optional[Dict[str, float]] = None,
    strategy_version: str = "v1",
    existing_holdings: Optional[List[str]] = None,
    buffer_rank: int = 0,
    target_position_override: Optional[float] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    regime = dict(get_regime_config(difficulty))
    is_v2 = str(strategy_version).lower() == "v2"

    if custom_weights:
        wv = max(0.0, float(custom_weights.get("value", 0.35)))
        wm = max(0.0, float(custom_weights.get("momentum", 0.45)))
        wq = max(0.0, float(custom_weights.get("quality", 0.20)))
        ws = (wv + wm + wq) or 1.0
        weights = {"value": wv / ws, "momentum": wm / ws, "quality": wq / ws}
        low_vol_tilt = float(regime.get("low_vol_tilt", 0.0))
    elif is_v2 and market_filter in V2_MARKET_WEIGHTS:
        vm = V2_MARKET_WEIGHTS[market_filter]
        ws = (vm["value"] + vm["momentum"] + vm["quality"]) or 1.0
        weights = {"value": vm["value"] / ws, "momentum": vm["momentum"] / ws, "quality": vm["quality"] / ws}
        low_vol_tilt = vm["low_vol_tilt"] + (0.10 if difficulty >= 75 else 0.0)
        # v2 美股顺风/常态采用双体制高仓位（消除牛市 Cash Drag），破位高难度仍迅速防守
        if market_filter == "美股":
            if difficulty <= 65:
                regime["target_position"] = 0.90
                regime["regime"] = "v2双体制顺风(高仓吃Beta)"
            elif difficulty <= 75:
                regime["target_position"] = 0.72
            else:
                regime["target_position"] = 0.40
    else:
        weights = dict(regime["weights"])
        low_vol_tilt = float(regime.get("low_vol_tilt", 0.0))

    if target_position_override is not None:
        regime["target_position"] = max(0.10, min(0.98, float(target_position_override)))

    candidates: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for r in rows:
        code = normalize_code(get_field(r, "code") or "")
        if not code:
            continue
        name = str(get_field(r, "name") or code).strip()
        market = infer_market(code, str(get_field(r, "market") or ""))
        industry = str(get_field(r, "industry") or "-").strip()

        if market_filter != "全部" and market != market_filter:
            continue

        # 缺失市值或成交额按 0 处理，严格防止缺数据小微盘绕过过滤
        mkt_cap = parse_number_with_unit(get_field(r, "mkt_cap"), target_unit="yi", default=0.0)
        mkt_cap = 0.0 if mkt_cap is None else mkt_cap

        turnover = parse_number_with_unit(get_field(r, "turnover"), target_unit="wan", default=0.0)
        turnover = 0.0 if turnover is None else turnover

        price = safe_float(get_field(r, "price"), default=None)
        pe = safe_float(get_field(r, "pe"), default=None)
        pb = safe_float(get_field(r, "pb"), default=None)

        sh_yield_raw = safe_float(get_field(r, "sh_yield"), default=0.0)
        sh_yield = 0.0 if sh_yield_raw is None else sh_yield_raw

        roe_raw = safe_float(get_field(r, "roe"), default=0.0)
        roe = 0.0 if roe_raw is None else roe_raw

        # 精确保留 0.0 负债率与波动率（修复 `or 50.0` 吞掉 0 的 bug）
        debt_raw = safe_float(get_field(r, "debt"), default=None)
        debt = 50.0 if debt_raw is None else debt_raw

        res_mom = safe_float(get_field(r, "res_mom"), default=None)
        if res_mom is None and residual_map and code in residual_map:
            res_mom = residual_map[code]

        ret_6m_raw = safe_float(get_field(r, "ret_6m"), default=0.0)
        ret_6m = 0.0 if ret_6m_raw is None else ret_6m_raw

        ret_1m_raw = safe_float(get_field(r, "ret_1m"), default=0.0)
        ret_1m = 0.0 if ret_1m_raw is None else ret_1m_raw

        vol_raw = safe_float(get_field(r, "vol"), default=None)
        vol = 25.0 if (vol_raw is None or vol_raw <= 0) else vol_raw

        reasons = []
        if mkt_cap < min_mkt_cap:
            reasons.append(f"小微盘剔除(市值{mkt_cap:.1f}亿<{min_mkt_cap:.0f}亿)")
        if turnover < min_turnover_wan:
            reasons.append(f"低流动性(日均{turnover:.0f}万<{min_turnover_wan:.0f}万)")
        if exclude_loss and (pe is None or pe <= 0 or pb is None or pb <= 0):
            reasons.append("亏损或负净资产剔除")

        if reasons:
            rejected.append({"code": code, "name": name, "market": market, "reason": "；".join(reasons)})
            continue

        ep = (100.0 / pe) if (pe is not None and pe > 0) else 0.0
        bp = (1.0 / pb) if (pb is not None and pb > 0) else 0.0

        if res_mom is None:
            mom_proxy = (ret_6m - 0.5 * ret_1m) / max(vol, 8.0)
        else:
            mom_proxy = res_mom

        # 金融行业高杠杆属于商业模式固有属性，做横截面中性化处理（v2 按非金融样本动态中位数校准）
        ind_group = normalize_industry_group(industry)
        is_financial = ind_group == "大金融"
        debt_penalty = 50.0 if is_financial else debt

        candidates.append(
            {
                "code": code,
                "name": name,
                "market": market,
                "industry": industry,
                "industry_group": ind_group,
                "price": price,
                "mkt_cap": mkt_cap,
                "turnover": turnover,
                "pe": pe,
                "pb": pb,
                "sh_yield": sh_yield,
                "roe": roe,
                "debt": debt,
                "vol": vol,
                "ep": ep,
                "bp": bp,
                "mom_raw": mom_proxy,
                "debt_adj": debt_penalty,
                "_is_fin": is_financial,
            }
        )

    if not candidates:
        return regime, [], rejected

    if is_v2:
        non_fin_debts = [c["debt"] for c in candidates if not c["_is_fin"]]
        if non_fin_debts:
            med_debt = statistics.median(non_fin_debts)
            for c in candidates:
                if c["_is_fin"]:
                    c["debt_adj"] = med_debt

    z_ep = winsorized_zscore([c["ep"] for c in candidates])
    z_bp = winsorized_zscore([c["bp"] for c in candidates])
    z_sy = winsorized_zscore([c["sh_yield"] for c in candidates])
    z_mom = winsorized_zscore([c["mom_raw"] for c in candidates])
    z_roe = winsorized_zscore([c["roe"] for c in candidates])
    z_debt = winsorized_zscore([-c["debt_adj"] for c in candidates])
    z_low_vol = winsorized_zscore([-c["vol"] for c in candidates])

    for i, c in enumerate(candidates):
        val_score = 0.40 * z_ep[i] + 0.25 * z_bp[i] + 0.35 * z_sy[i]
        mom_score = z_mom[i]
        qual_score = 0.65 * z_roe[i] + 0.35 * z_debt[i]
        base_composite = (
            weights["value"] * val_score
            + weights["momentum"] * mom_score
            + weights["quality"] * qual_score
        )
        # 高难度防御期引入温和的低波防御倾斜，压低组合波动
        composite = (1.0 - low_vol_tilt) * base_composite + low_vol_tilt * z_low_vol[i]
        c["value_z"] = round(val_score, 3)
        c["momentum_z"] = round(mom_score, 3)
        c["quality_z"] = round(qual_score, 3)
        c["low_vol_z"] = round(z_low_vol[i], 3)
        c["composite_score"] = round(composite, 3)

    candidates.sort(key=lambda x: (-x["composite_score"], x["code"]))

    # 行业集中度风控筛选 + 可选换手率缓冲带（v2: 持仓未跌出 buffer_rank 继续持有以压低换手磨损）
    selected_indices: List[int] = []
    industry_counter: Dict[str, int] = {}
    industry_capped_indices = set()
    eff_buf = buffer_rank if buffer_rank > 0 else (10 if (is_v2 and existing_holdings) else 0)
    hold_set = {normalize_code(x) for x in (existing_holdings or [])}

    if eff_buf > top_n and hold_set:
        for idx, c in enumerate(candidates[:eff_buf]):
            if len(selected_indices) >= top_n:
                break
            if c["code"] not in hold_set:
                continue
            ind = c.get("industry_group") or normalize_industry_group(c["industry"])
            if max_industry_count > 0 and ind != "-" and industry_counter.get(ind, 0) >= max_industry_count:
                continue
            selected_indices.append(idx)
            industry_counter[ind] = industry_counter.get(ind, 0) + 1

    selected_set = set(selected_indices)
    for idx, c in enumerate(candidates):
        if len(selected_indices) >= top_n:
            break
        if idx in selected_set:
            continue
        ind = c.get("industry_group") or normalize_industry_group(c["industry"])
        if max_industry_count > 0 and ind != "-" and industry_counter.get(ind, 0) >= max_industry_count:
            industry_capped_indices.add(idx)
            continue
        selected_indices.append(idx)
        selected_set.add(idx)
        industry_counter[ind] = industry_counter.get(ind, 0) + 1

    # 按波动率倒数加权并严格执行单票仓位上限（默认总资金 20%）
    total_funds = max(0.0, float(total_capital) + float(monthly_cashflow))
    target_pos = float(regime["target_position"])
    deployable_total = total_funds * target_pos

    selected_vols = [candidates[i]["vol"] for i in selected_indices]
    eq_weights = allocate_capped_inv_vol_weights(
        vols=selected_vols,
        max_single_weight=max_single_weight,
        target_position=target_pos,
    )
    weight_map = {idx: eq_weights[pos] for pos, idx in enumerate(selected_indices)}

    for idx, c in enumerate(candidates):
        c["rank"] = idx + 1
        if idx in weight_map:
            w_eq = weight_map[idx]
            w_total = w_eq * target_pos
            c["action"] = "入选组合"
            c["weight_in_equity_%"] = round(w_eq * 100.0, 2)
            c["weight_in_total_%"] = round(w_total * 100.0, 2)
            c["target_amount"] = round(total_funds * w_total, 2)
        elif idx in industry_capped_indices:
            c["action"] = "行业限额跳过"
            c["weight_in_equity_%"] = 0.0
            c["weight_in_total_%"] = 0.0
            c["target_amount"] = 0.0
        else:
            c["action"] = "备选观察"
            c["weight_in_equity_%"] = 0.0
            c["weight_in_total_%"] = 0.0
            c["target_amount"] = 0.0

    # 记录实际已分配仓位（当入选只数过少触发单票上限时可能低于目标仓位）
    actual_allocated_pct = round(sum(c["weight_in_total_%"] for c in candidates), 2)
    regime["actual_position"] = round(actual_allocated_pct / 100.0, 4)
    regime["industry_distribution"] = industry_counter
    regime["effective_weights"] = weights

    return regime, candidates, rejected


# =========================
# 5. 月度持仓对比与调仓差额引擎
# =========================
def load_holdings(csv_path: str) -> List[Dict[str, Any]]:
    """
    读取当前持仓 CSV，支持字段：
    股票代码/code, 股票名称/name, 市场/market, 持仓股数/shares, 现价/price, 持仓市值/current_value
    """
    raw_rows = load_csv_rows(csv_path)
    holdings: List[Dict[str, Any]] = []
    for r in raw_rows:
        code = normalize_code(get_field(r, "code") or "")
        if not code:
            continue
        name = str(get_field(r, "name") or code).strip()
        market = infer_market(code, str(get_field(r, "market") or ""))
        shares = safe_float(r.get("持仓股数") or r.get("股数") or r.get("shares") or r.get("quantity"), default=0.0) or 0.0
        price = safe_float(r.get("现价") or r.get("最新价") or r.get("price"), default=None)
        val = safe_float(r.get("持仓市值") or r.get("当前市值") or r.get("current_value") or r.get("market_value"), default=None)
        if val is None and price is not None:
            val = shares * price
        holdings.append(
            {
                "code": code,
                "name": name,
                "market": market,
                "shares": shares,
                "price": price,
                "current_value": round(val or 0.0, 2),
            }
        )
    return holdings


def build_rebalance_plan(
    ranked: List[Dict[str, Any]],
    holdings: List[Dict[str, Any]],
    min_trade_threshold: float = 500.0,
) -> List[Dict[str, Any]]:
    """
    对比本月目标组合与当前持仓，生成精确调仓指令：
    - 新建仓买入 / 增持 / 减持 / 清仓卖出 / 维持不动
    - 附带参考买卖股数（A股按 100 股向下取整，美股/港股给出参考股数）
    """
    target_map = {c["code"]: c for c in ranked if c["action"] == "入选组合"}
    ranked_all_map = {c["code"]: c for c in ranked}
    holding_map = {h["code"]: h for h in holdings}

    all_codes = list(dict.fromkeys(list(target_map.keys()) + list(holding_map.keys())))
    orders: List[Dict[str, Any]] = []

    for code in all_codes:
        tgt = target_map.get(code)
        hld = holding_map.get(code)
        info = ranked_all_map.get(code) or {}

        name = (tgt or info or hld or {}).get("name", code)
        market = (tgt or info or hld or {}).get("market", infer_market(code))
        current_val = float(hld["current_value"]) if hld else 0.0
        current_shares = float(hld["shares"]) if hld else 0.0
        target_val = float(tgt["target_amount"]) if tgt else 0.0
        delta = round(target_val - current_val, 2)

        price = None
        if tgt and tgt.get("price"):
            price = float(tgt["price"])
        elif hld and hld.get("price"):
            price = float(hld["price"])
        elif current_shares > 0 and current_val > 0:
            price = current_val / current_shares

        if current_val <= 1e-6 and target_val > 0:
            op = "新建买入"
        elif target_val <= 1e-6 and current_val > 0:
            op = "清仓卖出"
        elif abs(delta) < min_trade_threshold:
            op = "维持不动"
        elif delta > 0:
            op = "加仓增持"
        else:
            op = "减仓调降"

        est_shares: Optional[int] = None
        lot_note = ""
        if op == "清仓卖出" and current_shares > 0:
            est_shares = -int(round(current_shares))
            lot_note = "全部清仓"
        elif op == "维持不动":
            est_shares = 0
            lot_note = f"差额<{min_trade_threshold:.0f}忽略"
        elif price and price > 0:
            raw_shares = delta / price
            if market == "A股":
                # A股买入按 100 股一手，卖出可处理零股
                lots = int(abs(raw_shares) // 100) * 100
                est_shares = lots if delta > 0 else -lots
                lot_note = "按A股100股一手"
            else:
                est_shares = int(round(raw_shares))
                lot_note = "港股请按实际每手股数微调" if market == "港股" else "美股按股成交"

        orders.append(
            {
                "code": code,
                "name": name,
                "market": market,
                "operation": op,
                "current_value": round(current_val, 2),
                "target_value": round(target_val, 2),
                "delta_amount": delta,
                "price": round(price, 3) if price else "",
                "est_shares": est_shares if est_shares is not None else "",
                "note": lot_note,
            }
        )

    # 排序：先卖出腾出资金，再新建/加仓，最后维持不动
    order_priority = {"清仓卖出": 1, "减仓调降": 2, "新建买入": 3, "加仓增持": 4, "维持不动": 5}
    orders.sort(key=lambda x: (order_priority.get(x["operation"], 9), -abs(x["delta_amount"])))
    return orders


# =========================
# 6. CSV 导出与命令行入口
# =========================
def save_output_csv(output_path: str, ranked: List[Dict[str, Any]]) -> None:
    fields = [
        "rank",
        "action",
        "code",
        "name",
        "market",
        "industry",
        "composite_score",
        "value_z",
        "momentum_z",
        "quality_z",
        "low_vol_z",
        "pe",
        "pb",
        "sh_yield",
        "roe",
        "vol",
        "weight_in_total_%",
        "target_amount",
    ]
    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in ranked:
            writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def save_rebalance_csv(output_path: str, orders: List[Dict[str, Any]]) -> None:
    fields = [
        "operation",
        "code",
        "name",
        "market",
        "current_value",
        "target_value",
        "delta_amount",
        "price",
        "est_shares",
        "note",
    ]
    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for o in orders:
            writer.writerow({k: o.get(k, "") for k in fields})


def main() -> None:
    parser = argparse.ArgumentParser(description="文主任逻辑 · 多因子动态风控选股与调仓引擎")
    parser.add_argument("--input", default="sample_stock_pool.csv", help="输入股票池 CSV 路径")
    parser.add_argument("--output", default="selected_portfolio.csv", help="输出调仓清单 CSV 路径")
    parser.add_argument("--holdings", default="", help="可选：当前持仓 CSV 路径（用于生成月度买卖差额单）")
    parser.add_argument("--rebalance-output", default="rebalance_orders.csv", help="调仓买卖指令输出路径")
    parser.add_argument("--market", default="全部", choices=["全部", "A股", "港股", "美股"], help="筛选市场")
    parser.add_argument("--difficulty", type=float, default=55.0, help="当前市场操作难度评分 (0~100)")
    parser.add_argument("--min-cap", type=float, default=None, help="最小总市值阈值（亿，默认按市场预设）")
    parser.add_argument("--min-turnover", type=float, default=None, help="最小日均成交额（万，默认按市场预设）")
    parser.add_argument("--max-single-weight", type=float, default=0.20, help="单票占总资金上限（默认 0.20 即 20%）")
    parser.add_argument("--max-industry-count", type=int, default=2, help="单一行业最多入选只数（0表示不限制）")
    parser.add_argument("--top", type=int, default=8, help="组合入选标的数")
    parser.add_argument("--capital", type=float, default=200000.0, help="当前账户总资金")
    parser.add_argument("--cashflow", type=float, default=10000.0, help="本月新增可投入现金流")
    parser.add_argument("--residual-json", default="", help="可选：外部 OLS 残差动量 JSON 映射文件")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"未找到输入文件：{args.input}")

    preset = MARKET_PRESETS.get(args.market, MARKET_PRESETS["全部"])
    min_cap = preset["min_cap"] if args.min_cap is None else args.min_cap
    min_turnover = preset["min_turnover"] if args.min_turnover is None else args.min_turnover

    residual_map: Optional[Dict[str, float]] = None
    if args.residual_json and os.path.exists(args.residual_json):
        with open(args.residual_json, "r", encoding="utf-8") as f:
            residual_map = json.load(f)

    rows = load_csv_rows(args.input)
    regime, ranked, rejected = screen_stocks(
        rows=rows,
        market_filter=args.market,
        min_mkt_cap=min_cap,
        min_turnover_wan=min_turnover,
        difficulty=args.difficulty,
        top_n=args.top,
        total_capital=args.capital,
        monthly_cashflow=args.cashflow,
        max_single_weight=args.max_single_weight,
        max_industry_count=args.max_industry_count,
        residual_map=residual_map,
    )

    save_output_csv(args.output, ranked)

    w = regime["effective_weights"]
    total_funds = args.capital + args.cashflow
    equity_funds = total_funds * regime["actual_position"]
    cash_reserve = total_funds - equity_funds
    opt = regime["options_advice"]

    print("=" * 96)
    print(f"文主任多因子动态风控选股报告 | 市场范围: {args.market}")
    print(f"市场操作难度: {args.difficulty:.0f}/100  →  状态: {regime['regime']}")
    print(
        f"目标仓位: {regime['target_position']*100:.0f}% | 实际分配: {regime['actual_position']*100:.1f}% "
        f"(配置股票: {equity_funds:,.0f} | 现金/防御缓冲: {cash_reserve:,.0f})"
    )
    print(
        f"动态因子权重: 价值腿 {w['value']*100:.0f}% | 残差动量腿 {w['momentum']*100:.0f}% | "
        f"质量腿 {w['quality']*100:.0f}% | 低波防御倾斜 {regime['low_vol_tilt']*100:.0f}%"
    )
    print(
        f"实盘风控约束: 市值≥{min_cap:.0f}亿 | 日均成交≥{min_turnover:.0f}万 | "
        f"单票上限≤{args.max_single_weight*100:.0f}% | 单行业≤{args.max_industry_count}只"
    )
    print(f"期权风控参谋: {opt['strategy']}")
    print(f"策略提示: {regime['note']}")
    print("-" * 96)
    print(
        f"{'排名':<4} {'状态':<8} {'代码':<10} {'名称':<14} {'综合分':>7} "
        f"{'价值Z':>6} {'动量Z':>6} {'质量Z':>6} {'总仓占比':>8} {'建议金额':>10}"
    )
    print("-" * 96)
    for r in ranked:
        print(
            f"{r['rank']:<4} {r['action']:<8} {r['code']:<10} {r['name']:<14} "
            f"{r['composite_score']:>7.3f} {r['value_z']:>6.2f} {r['momentum_z']:>6.2f} "
            f"{r['quality_z']:>6.2f} {r['weight_in_total_%']:>7.2f}% {r['target_amount']:>10,.0f}"
        )
    print("-" * 96)
    print(f"通过过滤: {len(ranked)} 只 | 剔除: {len(rejected)} 只 | 行业分布: {regime['industry_distribution']}")
    for rej in rejected:
        print(f"  [剔除] {rej['code']} {rej['name']} ({rej['market']}) -> {rej['reason']}")
    print(f"\n已导出选股与目标组合清单: {os.path.abspath(args.output)}")

    if args.holdings:
        holdings = load_holdings(args.holdings)
        orders = build_rebalance_plan(ranked, holdings)
        save_rebalance_csv(args.rebalance_output, orders)
        print("\n" + "-" * 96)
        print(f"月度调仓差额执行单（对比 {args.holdings}）：")
        print(f"{'操作':<8} {'代码':<10} {'名称':<14} {'当前市值':>10} {'目标市值':>10} {'调仓差额':>10} {'参考股数':>8}")
        for o in orders:
            print(
                f"{o['operation']:<8} {o['code']:<10} {o['name']:<14} "
                f"{o['current_value']:>10,.0f} {o['target_value']:>10,.0f} "
                f"{o['delta_amount']:>+10,.0f} {str(o['est_shares']):>8}"
            )
        print(f"已导出调仓执行单: {os.path.abspath(args.rebalance_output)}")
    print("=" * 96)


if __name__ == "__main__":
    main()
