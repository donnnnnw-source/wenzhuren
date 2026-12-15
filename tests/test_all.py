#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文主任多因子选股项目 · 全量自动化测试套件 (Python 标准库 unittest)
"""

import csv
import os
import subprocess
import sys
import tempfile
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import auto_monitor_trader as amt
import backtest_engine as bt
import fetch_market_data as fmd
import paper_trader as pt
import wen_factor_screener as wfs


class TestCoreScreener(unittest.TestCase):
    def test_residual_momentum_positive_alpha(self):
        """Blitz et al. (2011) 36个月 OLS 回归窗口下，近 11 个月出现正向特质加速的个股残差动量应显著为正"""
        mkt = [0.02 if i % 3 == 0 else (-0.015 if i % 3 == 1 else 0.01) for i in range(36)]
        # 前 24 个月贴近大盘，第 25~35 个月持续产生显著正向特质超额
        stock = []
        for i, m in enumerate(mkt):
            extra = 0.035 if 24 <= i <= 34 else 0.0
            noise = 0.004 if i % 2 == 0 else -0.004
            stock.append(1.05 * m + extra + noise)
        rm = wfs.calc_residual_momentum(stock, mkt, skip_recent_months=1)
        self.assertIsNotNone(rm)
        self.assertGreater(rm, 1.5)

    def test_zero_debt_preserved(self):
        """资产负债率为 0% 时不得被错误覆盖为默认 50%"""
        rows = [
            {
                "股票代码": "00001.HK", "股票名称": "零负债公司", "市场": "港股", "行业": "科技",
                "总市值_亿": "500", "日均成交额_万": "10000", "PE_TTM": "15", "PB": "2",
                "股息回购率_%": "3", "ROE_%": "20", "资产负债率_%": "0", "残差动量得分": "1.0", "年化波动率_%": "20",
            },
            {
                "股票代码": "00002.HK", "股票名称": "高负债公司", "市场": "港股", "行业": "制造",
                "总市值_亿": "500", "日均成交额_万": "10000", "PE_TTM": "15", "PB": "2",
                "股息回购率_%": "3", "ROE_%": "20", "资产负债率_%": "70", "残差动量得分": "1.0", "年化波动率_%": "20",
            },
        ]
        _, ranked, _ = wfs.screen_stocks(rows, market_filter="港股", top_n=2)
        by_code = {r["code"]: r for r in ranked}
        self.assertEqual(by_code["00001.HK"]["debt"], 0.0)
        self.assertGreater(by_code["00001.HK"]["quality_z"], by_code["00002.HK"]["quality_z"])

    def test_missing_cap_and_turnover_rejected(self):
        """缺失市值或成交额的标的必须按 0 处理并被风控拦截"""
        rows = [
            {"股票代码": "09991.HK", "股票名称": "缺数据壳股", "市场": "港股", "PE_TTM": "10", "PB": "1.0"},
        ]
        _, ranked, rejected = wfs.screen_stocks(rows, min_mkt_cap=50, min_turnover_wan=3000)
        self.assertEqual(len(ranked), 0)
        self.assertEqual(len(rejected), 1)
        self.assertIn("小微盘剔除", rejected[0]["reason"])
        self.assertIn("低流动性", rejected[0]["reason"])

    def test_single_weight_cap_and_renormalization(self):
        """单票权重封顶 20% 且溢出权重正确重分配给未封顶标的"""
        # target_position=0.80, max_single_weight=0.20 -> 股票内单票上限 25%
        # 5 只标的，第 1 只极低波动率 (10%)，其余 4 只高波动 (50%)
        vols = [10.0, 50.0, 50.0, 50.0, 50.0]
        w_eq = wfs.allocate_capped_inv_vol_weights(vols, max_single_weight=0.20, target_position=0.80)
        self.assertAlmostEqual(sum(w_eq), 1.0, places=6)
        for w in w_eq:
            self.assertLessEqual(w * 0.80, 0.20 + 1e-6)
        self.assertAlmostEqual(w_eq[0] * 0.80, 0.20, places=6)

        # 标的数过少（仅 2 只，每只最多占总资金 20%，总仓位不得突破 40%）
        w_few = wfs.allocate_capped_inv_vol_weights([15.0, 20.0], max_single_weight=0.20, target_position=0.80)
        self.assertAlmostEqual(sum(w_few) * 0.80, 0.40, places=6)

    def test_industry_concentration_cap(self):
        """单一行业最多入选 max_industry_count 只，超出部分跳过"""
        rows = []
        for i in range(4):
            rows.append({
                "股票代码": f"0000{i+1}.HK", "股票名称": f"银行{i+1}", "市场": "港股", "行业": "金融银行",
                "总市值_亿": "1000", "日均成交额_万": "50000", "PE_TTM": str(5 + i * 0.2), "PB": "0.6",
                "股息回购率_%": "7.5", "ROE_%": "14", "资产负债率_%": "90", "残差动量得分": "1.5", "年化波动率_%": "16",
            })
        rows.append({
            "股票代码": "00005.HK", "股票名称": "能源1", "市场": "港股", "行业": "石油能源",
            "总市值_亿": "1000", "日均成交额_万": "50000", "PE_TTM": "12", "PB": "1.5",
            "股息回购率_%": "4.0", "ROE_%": "12", "资产负债率_%": "35", "残差动量得分": "0.2", "年化波动率_%": "22",
        })
        regime, ranked, _ = wfs.screen_stocks(rows, market_filter="港股", top_n=3, max_industry_count=2)
        selected = [r for r in ranked if r["action"] == "入选组合"]
        skipped = [r for r in ranked if r["action"] == "行业限额跳过"]
        self.assertEqual(len(selected), 3)
        self.assertEqual(regime["industry_distribution"]["大金融"], 2)
        self.assertEqual(regime["industry_distribution"]["油气能源"], 1)
        self.assertEqual(len(skipped), 2)

    def test_broker_csv_units_and_quotes(self):
        """兼容券商带引号千分位逗号、中文单位亿/万、货币符号与自动市场推断"""
        csv_content = (
            "证券代码,证券简称,所属行业,最新价,总市值,成交额,市盈率(TTM),市净率,股息率(%),净资产收益率,资产负债率,近6月涨跌幅,近1月涨跌幅,波动率\n"
            '00700.HK,"腾讯,控股",互联网,"HK$380.50","3.2万亿","65亿",18.5,3.2,3.8%,19.5%,38%,22%,3.5%,28%\n'
            'AAPL,Apple,信息技术,"$225.00","3400B","58000M",31.0,42.0,3.2%,145%,82%,18%,2.5%,22%\n'
        )
        with tempfile.NamedTemporaryFile("w", suffix=".csv", encoding="utf-8-sig", delete=False) as tf:
            tf.write(csv_content)
            tmp_path = tf.name
        try:
            rows = wfs.load_csv_rows(tmp_path)
            _, ranked, rejected = wfs.screen_stocks(rows, market_filter="全部", top_n=2)
            self.assertEqual(len(rejected), 0)
            self.assertEqual(len(ranked), 2)
            by_code = {r["code"]: r for r in ranked}
            self.assertEqual(by_code["00700.HK"]["market"], "港股")
            self.assertAlmostEqual(by_code["00700.HK"]["mkt_cap"], 32000.0, places=1)
            self.assertAlmostEqual(by_code["00700.HK"]["turnover"], 650000.0, places=1)
            self.assertEqual(by_code["AAPL"]["market"], "美股")
            self.assertAlmostEqual(by_code["AAPL"]["mkt_cap"], 34000.0, places=1)
        finally:
            os.remove(tmp_path)

    def test_rebalance_plan_and_lot_size(self):
        """验证持仓调仓指令排序（先卖后买）与 A股 100 股一手取整"""
        pool_path = os.path.join(BASE_DIR, "sample_stock_pool.csv")
        hld_path = os.path.join(BASE_DIR, "sample_holdings.csv")
        rows = wfs.load_csv_rows(pool_path)
        holdings = wfs.load_holdings(hld_path)
        _, ranked, _ = wfs.screen_stocks(rows, market_filter="港股", difficulty=62, top_n=5, total_capital=200000, monthly_cashflow=10000)
        orders = wfs.build_rebalance_plan(ranked, holdings, min_trade_threshold=500)
        self.assertGreater(len(orders), 0)
        ops = [o["operation"] for o in orders]
        # 清仓卖出必须排在新建买入之前
        if "清仓卖出" in ops and "新建买入" in ops:
            self.assertLess(ops.index("清仓卖出"), ops.index("新建买入"))
        # 03690.HK 不在港股前 5，应当清仓卖出
        by_code = {o["code"]: o for o in orders}
        self.assertEqual(by_code["03690.HK"]["operation"], "清仓卖出")
        self.assertEqual(by_code["03690.HK"]["est_shares"], -200)


class TestDataPipelineAndBacktest(unittest.TestCase):
    def test_offline_fetch_pipeline_produces_residual_momentum(self):
        watchlist = fmd.load_watchlist("", "港股")
        rows, snap = fmd.generate_offline_demo_pool(watchlist)
        self.assertEqual(len(rows), 25)
        self.assertIn("港股", snap["benchmarks"])
        for r in rows:
            self.assertIsNotNone(r["残差动量得分"])
            self.assertGreater(r["年化波动率_%"], 0)

    def test_objective_difficulty_scoring(self):
        # 构造稳定单边上涨低波日线 -> 波动率低、均线多头 -> 得分偏低
        import datetime
        base = datetime.date(2025, 1, 1)
        bars = [
            {"date": (base + datetime.timedelta(days=i)).isoformat(), "close": 100.0 * (1.001 ** i)}
            for i in range(210)
        ]
        info = fmd.evaluate_market_objective_difficulty(bars)
        self.assertLessEqual(info["slider1_vol_score"], 5)
        self.assertLessEqual(info["slider2_trend_score"], 6)

    def test_debt_ratio_normalization(self):
        self.assertEqual(fmd.normalize_debt_ratio(0.45, "港股"), 45.0)
        self.assertEqual(fmd.normalize_debt_ratio(0.72, "美股"), 72.0)
        self.assertEqual(fmd.normalize_debt_ratio(11.9, "A股"), 11.9)
        self.assertEqual(fmd.normalize_debt_ratio(None, "港股"), 50.0)

    def test_backtest_engine_demo_reduces_drawdown(self):
        panel = bt.generate_demo_panel(25)
        report = bt.run_panel_backtest(panel, market_filter="港股", top_n=6)
        m = report["metrics"]
        self.assertEqual(m["months"], 24)
        self.assertEqual(len(m["nav_curve"]), 25)
        # 动态风控 + 价值/动量双腿在四周期压力测试中应显著改善最大回撤
        self.assertGreater(m["drawdown_reduction_pct"], 0)
        self.assertGreater(m["sharpe"], m["bench_sharpe"])

    def test_html_sync_consistency(self):
        res = subprocess.run(
            [sys.executable, os.path.join(BASE_DIR, "sync_html.py"), "--check"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)


class TestPaperTraderAndSignals(unittest.TestCase):
    def test_lot_size_and_buy_quantity(self):
        # 港股中海油 1000 股一手，A股 100 股一手，美股 1 股一手
        q_hk = pt.calc_buy_quantity(25000, 21.34, "00883.HK", "港股")
        self.assertEqual(q_hk["lot_size"], 1000)
        self.assertEqual(q_hk["shares"], 1000)
        q_cn = pt.calc_buy_quantity(25000, 41.99, "600036.SH", "A股")
        self.assertEqual(q_cn["lot_size"], 100)
        self.assertEqual(q_cn["shares"], 500)
        q_us = pt.calc_buy_quantity(10000, 212.45, "CVX", "美股")
        self.assertEqual(q_us["lot_size"], 1)
        self.assertEqual(q_us["shares"], 46)
        self.assertLessEqual(q_us["total_cash_needed"], 10000.0)

    def test_entry_timing_signals(self):
        stock_calm = {"price": 100.0, "ret_1m": 2.0, "vol": 18.0, "value_z": 0.8, "momentum_z": 0.5}
        self.assertEqual(pt.evaluate_entry_signal(stock_calm, difficulty=25)["signal"], "顺风直买")
        self.assertEqual(pt.evaluate_entry_signal(stock_calm, difficulty=62)["signal"], "分批低吸")
        stock_hot = {"price": 100.0, "ret_1m": 15.0, "vol": 25.0, "value_z": 0.0, "momentum_z": 1.0}
        self.assertEqual(pt.evaluate_entry_signal(stock_hot, difficulty=25)["signal"], "分批低吸")
        stock_risk = {"price": 100.0, "ret_1m": -3.0, "vol": 35.0, "value_z": -0.2, "momentum_z": -0.5}
        self.assertEqual(pt.evaluate_entry_signal(stock_risk, difficulty=82)["signal"], "观察等待")

    def test_take_profit_trailing_stop_loss_and_stabilize(self):
        base = {"avg_cost": 100.0, "current_price": 100.0, "peak_price": 100.0, "pe": 9.0, "value_z": 0.6, "ret_1m": 0.5, "ret_6m": -8.0}
        # 硬止损 (-8%)
        self.assertEqual(pt.evaluate_position_signal({**base, "current_price": 91.5})["signal"], "触发止损")
        # 一档分批止盈 (+15%)
        self.assertEqual(pt.evaluate_position_signal({**base, "current_price": 116.0, "peak_price": 116.0})["signal"], "分批止盈(1/2)")
        # 二档强止盈 (+25%)
        self.assertEqual(pt.evaluate_position_signal({**base, "current_price": 126.0, "peak_price": 126.0})["signal"], "强止盈落袋")
        # 移动止盈（最高涨到 120，现价回撤至 109 -> 回撤 9.17% >= 8%）
        self.assertEqual(pt.evaluate_position_signal({**base, "current_price": 109.0, "peak_price": 120.0})["signal"], "移动止盈锁利")
        # 止跌企稳（浮亏 -4.5%，但估值安全垫好且近1月已企稳翻红）
        self.assertEqual(pt.evaluate_position_signal({**base, "current_price": 95.5})["signal"], "止跌企稳信号")

    def test_100k_paper_portfolio_buy_refresh_sell(self):
        pf = pt.create_empty_portfolio(100000.0)
        tr_buy = pt.execute_buy(pf, "00883.HK", "中国海洋石油", "港股", "石油", 20.0, 2000, reason="模拟建仓")
        self.assertIsNotNone(tr_buy)
        self.assertLess(pf["cash"], 60000.0)
        # 价格涨到 24 (+20%)，刷新后应触发分批止盈(1/2)
        summary = pt.refresh_portfolio_prices(pf, [{"股票代码": "00883.HK", "最新价": "24.0"}])
        self.assertEqual(summary["signals_summary"]["take_profit"], 1)
        self.assertGreater(summary["total_pnl"], 7000.0)
        # 卖出一半锁定利润
        tr_sell = pt.execute_sell(pf, "00883.HK", ratio=0.5, reason="分批止盈")
        self.assertEqual(tr_sell["shares"], 1000)
        self.assertGreater(tr_sell["realized_pnl"], 3900.0)
        s2 = pt.compute_portfolio_summary(pf)
        self.assertEqual(s2["win_rate_pct"], 100.0)


class TestAutoMonitorTrader(unittest.TestCase):
    def test_t1_blocks_same_day_sell_and_allows_next_day(self):
        pool = wfs.load_csv_rows(os.path.join(BASE_DIR, "live_stock_pool.csv"))
        pf = pt.create_empty_portfolio(200000.0)
        pt.execute_buy(pf, "600036.SH", "招商银行", "A股", "银行Ⅱ", 40.0, 400, reason="测试建仓")
        pf["positions"]["600036.SH"]["buy_date"] = "2026-12-01"

        # 当日暴跌至 35 (-12.5% 触发止损)，但受 A 股 T+1 限制不得当日卖出
        res_same_day = amt.run_autonomous_cycle(
            portfolio=pf,
            pool_rows=pool,
            live_quotes={"600036.SH": {"price": 35.0}},
            hs300={"last": 4100.0, "chg_pct": -1.0},
            base_difficulty=60.0,
            today_str="2026-12-01",
            allow_auto_buy=False,
        )
        self.assertEqual(len(res_same_day["actions_taken"]), 0)
        self.assertEqual(len(res_same_day["t1_blocked_notes"]), 1)
        self.assertIn("600036.SH", pf["positions"])

        # 次日 (2026-12-02) 连续确认防毛刺：第 1 拍预警不卖，第 2 拍确认自动执行硬止损清仓
        r_warn = amt.run_autonomous_cycle(
            portfolio=pf,
            pool_rows=pool,
            live_quotes={"600036.SH": {"price": 35.0}},
            hs300={"last": 4100.0, "chg_pct": -0.5},
            base_difficulty=60.0,
            today_str="2026-12-02",
            allow_auto_buy=False,
            confirm_ticks=2,
        )
        self.assertEqual(len(r_warn["actions_taken"]), 0)
        self.assertEqual(len(r_warn["pending_warnings"]), 1)
        self.assertIn("600036.SH", pf["positions"])

        res_next_day = amt.run_autonomous_cycle(
            portfolio=pf,
            pool_rows=pool,
            live_quotes={"600036.SH": {"price": 35.0}},
            hs300={"last": 4100.0, "chg_pct": -0.5},
            base_difficulty=60.0,
            today_str="2026-12-02",
            allow_auto_buy=False,
            confirm_ticks=2,
        )
        self.assertEqual(len(res_next_day["actions_taken"]), 1)
        self.assertEqual(res_next_day["actions_taken"][0]["side"], "SELL")
        self.assertNotIn("600036.SH", pf["positions"])

    def test_spike_rebound_clears_pending_confirmation(self):
        """盘中瞬间插针跌破 -8% 后下一拍迅速拉回，防毛刺计数自动清零不误卖"""
        pool = wfs.load_csv_rows(os.path.join(BASE_DIR, "live_stock_pool.csv"))
        pf = pt.create_empty_portfolio(200000.0)
        pt.execute_buy(pf, "600036.SH", "招商银行", "A股", "银行Ⅱ", 40.0, 400, reason="测试建仓")
        pf["positions"]["600036.SH"]["buy_date"] = "2026-11-30"

        r1 = amt.run_autonomous_cycle(
            portfolio=pf, pool_rows=pool, live_quotes={"600036.SH": {"price": 36.0}},
            today_str="2026-12-01", allow_auto_buy=False, confirm_ticks=2,
        )
        self.assertEqual(len(r1["pending_warnings"]), 1)
        # 30 秒后快速拉回至 39.5（未破止损线）-> 清零预警，不卖出
        r2 = amt.run_autonomous_cycle(
            portfolio=pf, pool_rows=pool, live_quotes={"600036.SH": {"price": 39.5}},
            today_str="2026-12-01", allow_auto_buy=False, confirm_ticks=2,
        )
        self.assertEqual(len(r2["actions_taken"]), 0)
        self.assertEqual(len(pf.get("_pending_signals", {})), 0)
        self.assertIn("600036.SH", pf["positions"])

    def test_tp1_half_sell_only_triggers_once(self):
        pool = wfs.load_csv_rows(os.path.join(BASE_DIR, "live_stock_pool.csv"))
        pf = pt.create_empty_portfolio(200000.0)
        pt.execute_buy(pf, "600036.SH", "招商银行", "A股", "银行Ⅱ", 40.0, 400, reason="测试建仓")
        pf["positions"]["600036.SH"]["buy_date"] = "2026-11-30"

        # 涨至 47 (+17.5%) -> 连续 2 拍确认触发一档分批止盈，卖出一半 (200 股) 并标记 tp1_taken
        amt.run_autonomous_cycle(
            portfolio=pf, pool_rows=pool, live_quotes={"600036.SH": {"price": 47.0}},
            today_str="2026-12-01", allow_auto_buy=False, confirm_ticks=2,
        )
        r1 = amt.run_autonomous_cycle(
            portfolio=pf, pool_rows=pool, live_quotes={"600036.SH": {"price": 47.0}},
            today_str="2026-12-01", allow_auto_buy=False, confirm_ticks=2,
        )
        self.assertEqual(len(r1["actions_taken"]), 1)
        self.assertEqual(r1["actions_taken"][0]["shares"], 200)
        self.assertEqual(pf["positions"]["600036.SH"]["shares"], 200)
        self.assertTrue(pf["positions"]["600036.SH"].get("tp1_taken"))

        # 30 秒后再次巡检仍在 47.5 (+18.75%) -> 不得重复减半
        r2 = amt.run_autonomous_cycle(
            portfolio=pf, pool_rows=pool, live_quotes={"600036.SH": {"price": 47.5}},
            today_str="2026-12-01", allow_auto_buy=False, confirm_ticks=2,
        )
        self.assertEqual(len(r2["actions_taken"]), 0)
        self.assertEqual(pf["positions"]["600036.SH"]["shares"], 200)

    def test_eod_backup_window_and_dry_run(self):
        import datetime
        # 周二 15:05 处于收盘备份窗口，周二 14:55 与周六 15:10 不在窗口内
        self.assertTrue(amt.is_eod_backup_window(datetime.datetime(2026, 12, 1, 15, 5)))
        self.assertFalse(amt.is_eod_backup_window(datetime.datetime(2026, 12, 1, 14, 55)))
        self.assertFalse(amt.is_eod_backup_window(datetime.datetime(2026, 12, 5, 15, 10)))
        res = amt.eod_lossless_git_backup(BASE_DIR, ["sim_portfolio.json"], dry_run=True)
        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "dry_run")

    def test_hk_and_us_t0_and_independent_currency(self):
        """港股(20万HKD)与美股(20万USD)独立核算本币且遵守 T+0（当日触发连续2拍确认即可止损/止盈）"""
        pool = wfs.load_csv_rows(os.path.join(BASE_DIR, "live_stock_pool.csv"))

        # 港股 T+0 验证
        pf_hk = pt.create_empty_portfolio(200000.0, market="港股")
        self.assertEqual(pf_hk["currency"], "HKD")
        self.assertEqual(pf_hk["currency_symbol"], "HK$")
        pt.execute_buy(pf_hk, "00883.HK", "中国海洋石油", "港股", "石油及天然气", 20.0, 1000, reason="港股建仓")
        pf_hk["positions"]["00883.HK"]["buy_date"] = "2026-12-01"
        r1 = amt.run_autonomous_cycle(
            portfolio=pf_hk, pool_rows=pool, live_quotes={"00883.HK": {"price": 18.0}},
            today_str="2026-12-01", allow_auto_buy=False, confirm_ticks=2, market="港股",
        )
        self.assertEqual(len(r1["t1_blocked_notes"]), 0)
        self.assertEqual(len(r1["pending_warnings"]), 1)
        r2 = amt.run_autonomous_cycle(
            portfolio=pf_hk, pool_rows=pool, live_quotes={"00883.HK": {"price": 18.0}},
            today_str="2026-12-01", allow_auto_buy=False, confirm_ticks=2, market="港股",
        )
        self.assertEqual(len(r2["actions_taken"]), 1)
        self.assertEqual(r2["summary"]["currency"], "HKD")
        self.assertNotIn("00883.HK", pf_hk["positions"])

        # 美股 T+0 与 1 股起买验证
        pf_us = pt.create_empty_portfolio(200000.0, market="美股")
        self.assertEqual(pf_us["currency"], "USD")
        self.assertEqual(pf_us["currency_symbol"], "$")
        pt.execute_buy(pf_us, "CVX", "雪佛龙", "美股", "能源", 200.0, 50, reason="美股建仓")
        pf_us["positions"]["CVX"]["buy_date"] = "2026-12-01"
        amt.run_autonomous_cycle(
            portfolio=pf_us, pool_rows=pool, live_quotes={"CVX": {"price": 255.0}},
            today_str="2026-12-01", allow_auto_buy=False, confirm_ticks=2, market="美股",
        )
        ru2 = amt.run_autonomous_cycle(
            portfolio=pf_us, pool_rows=pool, live_quotes={"CVX": {"price": 255.0}},
            today_str="2026-12-01", allow_auto_buy=False, confirm_ticks=2, market="美股",
        )
        self.assertEqual(len(ru2["actions_taken"]), 1)
        self.assertEqual(ru2["summary"]["currency"], "USD")
        self.assertGreater(ru2["summary"]["realized_pnl"], 2500.0)

    def test_multi_market_trading_and_eod_windows(self):
        import datetime
        # 港股 11:45 仍开盘（A股已午休），16:05 进入港股收盘备份窗口
        self.assertTrue(amt.is_market_trading_time("港股", datetime.datetime(2026, 12, 1, 11, 45)))
        self.assertFalse(amt.is_market_trading_time("A股", datetime.datetime(2026, 12, 1, 11, 45)))
        in_hk, d_hk = amt.is_market_eod_backup_window("港股", datetime.datetime(2026, 12, 1, 16, 10))
        self.assertTrue(in_hk)
        self.assertEqual(d_hk, "2026-12-01")
        # 美股（冬令时 UTC-5）：北京时间 23:00 = 美东 10:00（开盘中）；北京时间次日 05:10 = 美东 16:10（收盘备份窗口）
        tz_bj = datetime.timezone(datetime.timedelta(hours=8))
        self.assertTrue(amt.is_market_trading_time("美股", datetime.datetime(2026, 12, 1, 23, 0, tzinfo=tz_bj)))
        in_us, d_us = amt.is_market_eod_backup_window("美股", datetime.datetime(2026, 12, 2, 5, 10, tzinfo=tz_bj))
        self.assertTrue(in_us)
        self.assertEqual(d_us, "2026-12-01")

    def test_v2_trailing_only_convex_exit_and_us_regime(self):
        """验证 v2 凸性止盈（+20%/+30% 不触发固定封顶卖飞，仅涨超12%后回撤10%移动锁利）与美股双体制高仓位"""
        pf_v2 = pt.create_empty_portfolio(200000.0, market="美股", strategy_version="v2")
        self.assertEqual(pf_v2["strategy_version"], "v2")
        self.assertEqual(pf_v2["config"]["tp_mode"], "trailing_only")

        # 涨到 +30% 也不得触发固定强止盈卖飞
        sig_up = pt.evaluate_position_signal(
            {"code": "AAPL", "market": "美股", "avg_cost": 100.0, "current_price": 130.0, "peak_price": 130.0},
            config=pf_v2["config"],
        )
        self.assertEqual(sig_up["signal"], "正常持有")

        # 涨到 130 后回撤 10.8% 到 116 -> 触发移动止盈锁利
        sig_trail = pt.evaluate_position_signal(
            {"code": "AAPL", "market": "美股", "avg_cost": 100.0, "current_price": 116.0, "peak_price": 130.0},
            config=pf_v2["config"],
        )
        self.assertEqual(sig_trail["signal"], "移动止盈锁利")

        # 美股 v2 常态(难度60) 目标仓位自动提升至 90% 消除 Cash Drag
        pool = wfs.load_csv_rows(os.path.join(BASE_DIR, "live_stock_pool.csv"))
        reg, _, _ = wfs.screen_stocks(pool, market_filter="美股", difficulty=60.0, top_n=6, strategy_version="v2")
        self.assertGreaterEqual(reg["target_position"], 0.88)

    def test_smooth_target_position_and_auto_buy_guards(self):
        """验证修复 55 分阶梯悬崖、尾盘冷静补位窗口、连续2拍确认与最大 6 只持仓上限"""
        import datetime

        # 1. 连续平滑目标仓位：跨过 55 分边界不再出现 58% -> 72% 悬崖跳变
        p_lo = amt.smooth_target_position_pct(54.9, market="A股", strategy_version="v1")
        p_hi = amt.smooth_target_position_pct(55.1, market="A股", strategy_version="v1")
        self.assertLessEqual(abs(p_lo - p_hi), 0.5)

        pool = wfs.load_csv_rows(os.path.join(BASE_DIR, "live_stock_pool.csv"))
        pf = pt.create_empty_portfolio(200000.0, market="A股")
        # 构造空仓状态：上午 11:00 非尾盘窗口不得冲动追高加仓
        morning = datetime.datetime(2026, 12, 10, 11, 0)
        r_morn = amt.run_autonomous_cycle(
            portfolio=pf, pool_rows=pool, live_quotes={}, hs300={"last": 4050.0, "chg_pct": 1.5},
            base_difficulty=60.0, today_str="2026-12-10", allow_auto_buy=True,
            confirm_ticks=2, market="A股", max_positions=6, require_eod_buy_window=True, now_dt=morning,
        )
        self.assertEqual(len(r_morn["actions_taken"]), 0)

        # 尾盘 14:45 窗口：第 1 拍仅预警不买，第 2 拍确认且单次最多冷静补位 1 只
        eod_t = datetime.datetime(2026, 12, 10, 14, 45)
        r_eod1 = amt.run_autonomous_cycle(
            portfolio=pf, pool_rows=pool, live_quotes={}, hs300={"last": 4050.0, "chg_pct": 1.5},
            base_difficulty=60.0, today_str="2026-12-10", allow_auto_buy=True,
            confirm_ticks=2, market="A股", max_positions=6, require_eod_buy_window=True, now_dt=eod_t,
        )
        self.assertEqual(len(r_eod1["actions_taken"]), 0)
        self.assertEqual(len(r_eod1["pending_warnings"]), 1)

        r_eod2 = amt.run_autonomous_cycle(
            portfolio=pf, pool_rows=pool, live_quotes={}, hs300={"last": 4050.0, "chg_pct": 1.5},
            base_difficulty=60.0, today_str="2026-12-10", allow_auto_buy=True,
            confirm_ticks=2, market="A股", max_positions=6, require_eod_buy_window=True, now_dt=eod_t,
        )
        self.assertEqual(len(r_eod2["actions_taken"]), 1)
        self.assertEqual(r_eod2["actions_taken"][0]["side"], "BUY")

        # 持仓已达 max_positions=1 时即使仍有大量现金也严禁继续开新仓
        r_cap = amt.run_autonomous_cycle(
            portfolio=pf, pool_rows=pool, live_quotes={}, hs300={"last": 4050.0, "chg_pct": 1.5},
            base_difficulty=60.0, today_str="2026-12-10", allow_auto_buy=True,
            confirm_ticks=1, market="A股", max_positions=1, require_eod_buy_window=True, now_dt=eod_t,
        )
        self.assertEqual(len(r_cap["actions_taken"]), 0)

    def test_industry_group_normalization_prevents_financial_breach(self):
        """验证不同金融细分命名（银行/保险/其他金融/非银金融）统一归并大金融，严格限制 <=2 只"""
        for raw in ["银行", "银行Ⅱ", "金融银行", "保险", "保险Ⅱ", "非银金融", "其他金融", "金融投资"]:
            self.assertEqual(wfs.normalize_industry_group(raw), "大金融")
        self.assertEqual(wfs.normalize_industry_group("石油及天然气"), "油气能源")
        self.assertEqual(wfs.normalize_industry_group("日常消费品"), "必需消费")

        rows = [
            {"股票代码": "00939.HK", "股票名称": "建行", "市场": "港股", "行业": "银行", "最新价": 10, "总市值_亿": 20000, "日均成交额_万": 200000, "PE_TTM": 5, "PB": 0.5, "股息回购率_%": 7, "ROE_%": 12, "资产负债率_%": 91, "残差动量得分": 0.4, "年化波动率_%": 18},
            {"股票代码": "01299.HK", "股票名称": "友邦", "市场": "港股", "行业": "保险", "最新价": 70, "总市值_亿": 8000, "日均成交额_万": 200000, "PE_TTM": 7, "PB": 0.8, "股息回购率_%": 6, "ROE_%": 14, "资产负债率_%": 88, "残差动量得分": 0.3, "年化波动率_%": 19},
            {"股票代码": "00388.HK", "股票名称": "港交所", "市场": "港股", "行业": "其他金融", "最新价": 300, "总市值_亿": 4000, "日均成交额_万": 200000, "PE_TTM": 8, "PB": 0.9, "股息回购率_%": 6.5, "ROE_%": 20, "资产负债率_%": 85, "残差动量得分": 0.35, "年化波动率_%": 20},
            {"股票代码": "00005.HK", "股票名称": "汇丰", "市场": "港股", "行业": "金融银行", "最新价": 120, "总市值_亿": 18000, "日均成交额_万": 150000, "PE_TTM": 6, "PB": 0.7, "股息回购率_%": 6.8, "ROE_%": 13, "资产负债率_%": 93, "残差动量得分": 0.32, "年化波动率_%": 19},
            {"股票代码": "00941.HK", "股票名称": "中移动", "市场": "港股", "行业": "电讯", "最新价": 75, "总市值_亿": 16000, "日均成交额_万": 150000, "PE_TTM": 11, "PB": 1.0, "股息回购率_%": 6.5, "ROE_%": 10, "资产负债率_%": 33, "残差动量得分": 0.1, "年化波动率_%": 16},
            {"股票代码": "00883.HK", "股票名称": "中海油", "市场": "港股", "行业": "石油及天然气", "最新价": 20, "总市值_亿": 10000, "日均成交额_万": 150000, "PE_TTM": 7, "PB": 1.1, "股息回购率_%": 6.5, "ROE_%": 15, "资产负债率_%": 30, "残差动量得分": 0.15, "年化波动率_%": 28},
        ]
        _, ranked, _ = wfs.screen_stocks(rows, market_filter="港股", difficulty=60, top_n=4, max_industry_count=2)
        selected = [c for c in ranked if c["action"] == "入选组合"]
        fin_count = sum(1 for c in selected if wfs.normalize_industry_group(c["industry"]) == "大金融")
        self.assertLessEqual(fin_count, 2)

    def test_us_secid_fallback_and_objective_difficulty(self):
        """验证美股显式 secid 附带另一交易所兜底，以及破位高波触发 >=76 客观避险难度"""
        import json
        import tempfile

        sids = fmd.to_eastmoney_secids("WMT", "美股", "106.WMT")
        self.assertEqual(sids, ["106.WMT", "105.WMT"])

        # 构造连续下跌 + 剧烈震荡 220 天日线 -> 跌破 MA60 & MA200 且高波动，客观难度应 >= 76
        bars = []
        price = 5000.0
        for i in range(220):
            if i < 180:
                price *= 1.0005
            else:
                price *= (0.965 if i % 2 == 0 else 1.02)
            bars.append({"date": f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}", "close": round(price, 2)})
        diff_info = fmd.evaluate_market_objective_difficulty(bars)
        self.assertFalse(diff_info["above_ma200"])
        self.assertGreaterEqual(diff_info["objective_difficulty"], 76.0)

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump({"benchmarks": {"美股": {"objective_difficulty": 78.5}}}, tf)
            snap_file = tf.name
        try:
            self.assertAlmostEqual(amt.load_objective_difficulty("美股", snapshot_path=snap_file, fallback=60.0), 78.5)
            self.assertAlmostEqual(amt.load_objective_difficulty("A股", snapshot_path=snap_file, fallback=60.0), 60.0)
        finally:
            os.remove(snap_file)

    def test_ex_dividend_auto_credit_prevents_false_stop_loss(self):
        """验证高息股除权缺口（-9%）自动识别派息入账、下调成本/最高价且绝不误触发 -8% 硬止损（且同日幂等）"""
        pf = pt.create_empty_portfolio(200000.0, market="A股")
        pt.execute_buy(pf, "601939.SH", "建设银行", "A股", "银行Ⅱ", 10.0, 2000, reason="建仓")
        pf["positions"]["601939.SH"]["buy_date"] = "2026-06-01"
        pf["positions"]["601939.SH"]["last_quote_date"] = "2026-06-15"
        cash_before = pf["cash"]

        # 次日除权：昨收 10.00 -> 交易所今日除权参考价 f18 = 9.10（每股派息 0.90 元），现价 9.12（官方涨跌幅 +0.22%）
        pool = wfs.load_csv_rows(os.path.join(BASE_DIR, "live_stock_pool.csv"))
        live_q = {
            "601939.SH": {"price": 9.12, "prev_close": 9.10, "chg_pct": 0.22, "pe": 8.0, "pb": 0.8},
        }
        res1 = amt.run_autonomous_cycle(
            portfolio=pf, pool_rows=pool, live_quotes=live_q,
            hs300={"last": 4000.0, "chg_pct": 0.1}, base_difficulty=60.0,
            today_str="2026-06-16", allow_auto_buy=False, confirm_ticks=1, market="A股",
        )
        # 必须仍持有 2000 股（绝不被冤杀止损），且现金自动增加 0.90 * 2000 = 1800 元
        self.assertIn("601939.SH", pf["positions"])
        self.assertEqual(pf["positions"]["601939.SH"]["shares"], 2000)
        self.assertAlmostEqual(pf["cash"] - cash_before, 1800.0, places=2)
        self.assertAlmostEqual(pf["positions"]["601939.SH"]["avg_cost"], 9.10, places=2)
        self.assertTrue(any(tr["side"] == "DIVIDEND" for tr in res1["actions_taken"]))

        # 同一交易日再次巡检必须幂等（绝不重复派息）
        cash_after_div = pf["cash"]
        res2 = amt.run_autonomous_cycle(
            portfolio=pf, pool_rows=pool, live_quotes=live_q,
            hs300={"last": 4000.0, "chg_pct": 0.1}, base_difficulty=60.0,
            today_str="2026-06-16", allow_auto_buy=False, confirm_ticks=1, market="A股",
        )
        self.assertAlmostEqual(pf["cash"], cash_after_div, places=2)
        self.assertEqual(len(res2["actions_taken"]), 0)

    def test_launchd_plist_generation(self):
        """验证 macOS launchd 常驻配置生成完整且包含六盘与收盘无损备份参数"""
        import install_launchd

        plist_data = install_launchd.build_plist_dict(BASE_DIR)
        self.assertEqual(plist_data["Label"], install_launchd.LABEL)
        self.assertTrue(plist_data["KeepAlive"])
        self.assertTrue(plist_data["RunAtLoad"])
        self.assertIn("--race-v2", plist_data["ProgramArguments"])
        self.assertIn("--eod-backup", plist_data["ProgramArguments"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
