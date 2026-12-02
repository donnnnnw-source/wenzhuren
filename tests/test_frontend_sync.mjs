#!/usr/bin/env node
/**
 * 前后端算法一致性与前端 CSV/XSS/调仓引擎自动化测试 (Node.js)
 * - 直接从 index.html 中提取 WenEngine 核心模块执行
 * - 与 wen_factor_screener.py 逐项比对选股分数、仓位权重与调仓指令
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";
import { execFileSync } from "node:child_process";

const BASE_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const HTML_PATH = path.join(BASE_DIR, "index.html");
const POOL_CSV = path.join(BASE_DIR, "sample_stock_pool.csv");
const HOLDINGS_CSV = path.join(BASE_DIR, "sample_holdings.csv");

// 1. 提取 index.html 中的 WenEngine IIFE
const html = fs.readFileSync(HTML_PATH, "utf-8");
const startMarker = "const WenEngine = (() => {";
const endMarker = "if (typeof window !== \"undefined\") {";
const sIdx = html.indexOf(startMarker);
const eIdx = html.indexOf(endMarker);
assert.ok(sIdx !== -1 && eIdx > sIdx, "无法在 index.html 中定位 WenEngine 代码段");

const engineSource = html.slice(sIdx, eIdx) + "\nmodule.exports = WenEngine;";
const sandbox = { module: { exports: null } };
vm.runInNewContext(engineSource, sandbox);
const WenEngine = sandbox.module.exports;
assert.ok(WenEngine && typeof WenEngine.screenStocks === "function", "WenEngine 加载失败");

// 2. 测试 RFC-4180 带引号逗号、单位换算与 XSS 转义
const trickyCSV = [
  '证券代码,证券简称,所属行业,最新价,总市值,成交额,市盈率(TTM),市净率,股息率(%),ROE,资产负债率,近6月涨跌幅,近1月涨跌幅,波动率',
  '00700.HK,"腾讯,控股<script>",互联网,"HK$380.00","3.2万亿","65亿",18.5,3.2,3.8%,19.5%,0%,22%,3.5%,28%'
].join("\n");
const parsedTricky = WenEngine.parseStockPoolCSV(trickyCSV);
assert.equal(parsedTricky.length, 1);
assert.equal(parsedTricky[0].market, "港股");
assert.equal(parsedTricky[0].mkt_cap, 32000);
assert.equal(parsedTricky[0].turnover, 650000);
assert.equal(parsedTricky[0].debt, 0);
assert.equal(WenEngine.escapeHTML('<img src=x onerror=alert(1)>'), '&lt;img src=x onerror=alert(1)&gt;');

// 3. 前后端全矩阵一致性比对（多市场 × 多难度）
const poolText = fs.readFileSync(POOL_CSV, "utf-8");
const holdingsText = fs.readFileSync(HOLDINGS_CSV, "utf-8");
const jsPool = WenEngine.parseStockPoolCSV(poolText);
const jsHoldings = WenEngine.parseHoldingsCSV(holdingsText);

const cases = [
  { market: "全部", difficulty: 25, topN: 8, minCap: 50, minTurnover: 3000 },
  { market: "港股", difficulty: 62, topN: 5, minCap: 50, minTurnover: 2000 },
  { market: "A股", difficulty: 52, topN: 6, minCap: 80, minTurnover: 5000 },
  { market: "美股", difficulty: 82, topN: 5, minCap: 100, minTurnover: 10000 }
];

for (const tc of cases) {
  const jsRes = WenEngine.screenStocks(jsPool, {
    market: tc.market,
    difficulty: tc.difficulty,
    minCap: tc.minCap,
    minTurnover: tc.minTurnover,
    excludeLoss: true,
    topN: tc.topN,
    totalCapital: 200000,
    monthlyCashflow: 10000,
    maxSingleWeight: 0.20,
    maxIndustryCount: 2
  });

  const pyCode = `
import json, sys
sys.path.insert(0, ${JSON.stringify(BASE_DIR)})
import wen_factor_screener as wfs
rows = wfs.load_csv_rows(${JSON.stringify(POOL_CSV)})
holdings = wfs.load_holdings(${JSON.stringify(HOLDINGS_CSV)})
regime, ranked, rejected = wfs.screen_stocks(
    rows=rows, market_filter=${JSON.stringify(tc.market)},
    min_mkt_cap=${tc.minCap}, min_turnover_wan=${tc.minTurnover},
    difficulty=${tc.difficulty}, top_n=${tc.topN},
    total_capital=200000, monthly_cashflow=10000,
    max_single_weight=0.20, max_industry_count=2
)
orders = wfs.build_rebalance_plan(ranked, holdings, min_trade_threshold=500)
print(json.dumps({"ranked": ranked, "rejected": rejected, "orders": orders}, ensure_ascii=False))
`;
  const pyOut = execFileSync("python3", ["-c", pyCode], { encoding: "utf-8" });
  const pyRes = JSON.parse(pyOut);

  assert.equal(jsRes.ranked.length, pyRes.ranked.length, `候选数不一致: ${JSON.stringify(tc)}`);
  assert.equal(jsRes.rejected.length, pyRes.rejected.length, `剔除数不一致: ${JSON.stringify(tc)}`);

  for (let i = 0; i < pyRes.ranked.length; i++) {
    const p = pyRes.ranked[i];
    const j = jsRes.ranked[i];
    assert.equal(j.code, p.code, `排名第${i+1}代码不一致 (${tc.market}/${tc.difficulty})`);
    assert.equal(j.action, p.action, `操作状态不一致: ${p.code}`);
    assert.ok(Math.abs(j.score - p.composite_score) <= 0.002, `综合分偏差过大: ${p.code} JS=${j.score} PY=${p.composite_score}`);
    assert.ok(Math.abs(j.valZ - p.value_z) <= 0.002, `价值Z偏差: ${p.code}`);
    assert.ok(Math.abs(j.momZ - p.momentum_z) <= 0.002, `动量Z偏差: ${p.code}`);
    assert.ok(Math.abs(j.qualZ - p.quality_z) <= 0.002, `质量Z偏差: ${p.code}`);
    assert.ok(Math.abs(j.totalW - p["weight_in_total_%"]) <= 0.02, `仓位占比偏差: ${p.code} JS=${j.totalW} PY=${p["weight_in_total_%"]}`);
    assert.ok(Math.abs(j.amount - p.target_amount) <= 1.0, `目标金额偏差: ${p.code}`);
    assert.ok(j.totalW <= 20.01, `单票突破20%上限: ${p.code}=${j.totalW}%`);
  }

  // 比对调仓执行单
  const jsOrders = WenEngine.buildRebalancePlan(jsRes.ranked, jsHoldings, 500);
  assert.equal(jsOrders.length, pyRes.orders.length, `调仓单条目数不一致 (${tc.market})`);
  for (let i = 0; i < pyRes.orders.length; i++) {
    assert.equal(jsOrders[i].code, pyRes.orders[i].code);
    assert.equal(jsOrders[i].operation, pyRes.orders[i].operation);
    assert.ok(Math.abs(jsOrders[i].delta_amount - pyRes.orders[i].delta_amount) <= 1.0);
  }
}

// 4. 校验 10 万模拟实盘手数、择时买进与止盈/移动止盈/止损/止跌前后端一致性
const simCases = [
  { avg_cost: 100, current_price: 91, peak_price: 100, pe: 10, value_z: 0.5, ret_1m: -5, ret_6m: -10, expect: "触发止损" },
  { avg_cost: 100, current_price: 116, peak_price: 116, pe: 10, value_z: 0.5, ret_1m: 5, ret_6m: 15, expect: "分批止盈(1/2)" },
  { avg_cost: 100, current_price: 126, peak_price: 126, pe: 10, value_z: 0.5, ret_1m: 8, ret_6m: 25, expect: "强止盈落袋" },
  { avg_cost: 100, current_price: 109, peak_price: 120, pe: 10, value_z: 0.5, ret_1m: -2, ret_6m: 9, expect: "移动止盈锁利" },
  { avg_cost: 100, current_price: 95.5, peak_price: 100, pe: 9, value_z: 0.6, ret_1m: 0.5, ret_6m: -8, expect: "止跌企稳信号" }
];
for (const sc of simCases) {
  const jsSig = WenEngine.evaluatePositionSignal(sc);
  assert.equal(jsSig.signal, sc.expect, `前端持仓信号错误: ${JSON.stringify(sc)} -> ${jsSig.signal}`);
}
const pf = WenEngine.createEmptyPortfolio(100000);
const q = WenEngine.calcBuyQuantity(25000, 21.34, "00883.HK", "港股");
assert.equal(q.shares, 1000);
WenEngine.executeBuy(pf, "00883.HK", "中国海洋石油", "港股", "石油", 20.0, 2000, "建仓");
pf.positions["00883.HK"].current_price = 24.0;
pf.positions["00883.HK"].peak_price = 24.0;
const sum = WenEngine.computePortfolioSummary(pf);
assert.equal(sum.signals_summary.take_profit, 1);
assert.ok(sum.total_pnl > 7000);

// 5. 校验三市场独立账本币种元数据与沙盒演练隔离防污染
const pfHK = WenEngine.createEmptyPortfolio(200000, {}, "港股");
const pfUS = WenEngine.createEmptyPortfolio(200000, {}, "美股");
assert.equal(pfHK.currency, "HKD");
assert.equal(pfHK.currency_symbol, "HK$");
assert.equal(pfUS.currency, "USD");
assert.equal(pfUS.currency_symbol, "$");
const sigUS = WenEngine.evaluatePositionSignal({ code: "CVX", market: "美股", avg_cost: 100, current_price: 109, peak_price: 120 });
assert.equal(sigUS.signal, "移动止盈锁利");
assert.ok(sigUS.action_hint.includes("$120.00"), "美股信号提示应使用美元符号 $");

// 校验 v2 凸性止盈前后端一致（+30% 不卖飞，回撤 10%+ 触发移动锁利）
const v2Cfg = { tp_mode: "trailing_only", tp1_pct: 999, tp2_pct: 999, trailing_start_pct: 12, trailing_drawdown_pct: 10, stop_loss_pct: 8 };
const sigV2Run = WenEngine.evaluatePositionSignal({ code: "AAPL", market: "美股", avg_cost: 100, current_price: 130, peak_price: 130 }, null, v2Cfg);
assert.equal(sigV2Run.signal, "正常持有", "v2 凸性止盈不应在 +30% 固定封顶卖飞");
const sigV2Trail = WenEngine.evaluatePositionSignal({ code: "AAPL", market: "美股", avg_cost: 100, current_price: 116, peak_price: 130 }, null, v2Cfg);
assert.equal(sigV2Trail.signal, "移动止盈锁利", "v2 凸性止盈应在回撤超 10% 时触发移动锁利");

// 校验三市场智能休市待机 & 开盘前 5 分钟自动唤醒窗口（按北京时间/美东时间精确校验）
const sPreOpen = WenEngine.getMarketSessionStatus(new Date("2026-12-02T09:25:00+08:00"));
assert.equal(sPreOpen.anyActive, true, "09:25 开盘前5分钟应自动唤醒");
assert.deepEqual(Array.from(sPreOpen.activeMarkets), ["A股", "港股"]);

const sNoonBreak = WenEngine.getMarketSessionStatus(new Date("2026-12-02T12:30:00+08:00"));
assert.equal(sNoonBreak.anyActive, false, "12:30 午休应进入休市待机");
assert.equal(sNoonBreak.nextResumeText, "12:55恢复");

const sHkOnly = WenEngine.getMarketSessionStatus(new Date("2026-12-02T15:30:00+08:00"));
assert.equal(sHkOnly.anyActive, true, "15:30 A股休市但港股开盘应仅监控港股");
assert.deepEqual(Array.from(sHkOnly.activeMarkets), ["港股"]);

const sAllClosed = WenEngine.getMarketSessionStatus(new Date("2026-12-02T17:00:00+08:00"));
assert.equal(sAllClosed.anyActive, false, "17:00 三市场均休市应暂停刷新");

const sUsPreOpen = WenEngine.getMarketSessionStatus(new Date("2026-12-02T22:25:00+08:00"));
assert.equal(sUsPreOpen.anyActive, true, "冬令时 22:25 = 美东 09:25 应提前5分钟唤醒美股盯盘");
assert.deepEqual(Array.from(sUsPreOpen.activeMarkets), ["美股"]);

const sWeekend = WenEngine.getMarketSessionStatus(new Date("2026-12-05T11:00:00+08:00"));
assert.equal(sWeekend.anyActive, false, "周六应休市待机");

// 静态断言：已彻底移除鸡肋的行情涨跌演练按钮，且手动改价试算必须走沙盒副本绝不写入 saveLocalState
assert.ok(!html.includes("simulateMarketShock"), "应已彻底移除鸡肋的行情涨跌演练函数与按钮");
const manualFn = html.slice(html.indexOf("function simUpdateManualPrice("), html.indexOf("function setSimViewMode("));
assert.ok(manualFn.includes("ensureSandboxPortfolio()"), "手动改价试算必须进入沙盒模式");
assert.ok(!manualFn.includes("saveLocalState("), "手动改价试算严禁覆盖真实缓存");

console.log("[通过] Node.js 前端测试 + 4 组市场/难度矩阵 + 三市场独立模拟盘与沙盒防污染校验全部通过！");
