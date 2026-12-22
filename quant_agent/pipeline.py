"""V3.0 主流程入口：多源净值/估值/分红拆分拉取 -> 8路核验 -> 宏观与基本面多因子 -> 统一微结构回测 -> 防污染前瞻模拟盘 -> 输出看板。"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo

import pandas as pd

from .backtest import run_arena_backtest
from .config import BACKTEST_START_DATE, STRATEGY_VERSION
from .dashboard import render_dashboard_html
from .data_loader import load_market_bundle
from .factors import build_branch_snapshot, build_factor_context
from .paper_broker import update_paper_ledger
from .strategies import STRATEGIES, build_decision_cards, generate_all_strategy_weights

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        f.write(text)
        tmp = f.name
    os.replace(tmp, path)


def run_pipeline(
    project_root: Path,
    asof: str | None = None,
    offline: bool = False,
    force_refresh: bool = False,
    backtest_start: str = BACKTEST_START_DATE,
    reset_incompatible_ledger: bool = False,
    run_sensitivity: bool = True,
    require_asof: bool = False,
) -> dict:
    data_dir = project_root / "data"
    docs_dir = project_root / "docs"
    archive_dir = data_dir / "reports"
    for d in (data_dir, docs_dir, archive_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. 拉取并核验全市场数据（不复权行情 + 天天基金全历史NAV/申赎/分红拆分 + 中证PE + 10年国债收益率 + 8路新浪核验）
    bundle = load_market_bundle(
        cache_dir=data_dir / "cache",
        asof=asof,
        offline=offline,
        force_refresh=force_refresh,
        require_asof=require_asof,
    )

    # 2. 构建宏观大盘温度计（含真实ERP与中证PE）+ 35分支横截面多因子
    ctx = build_factor_context(bundle)
    latest_dt = ctx.dates[-1]
    prev_dt = ctx.dates[-2] if len(ctx.dates) >= 2 else None

    # 3. 生成 V3.0 三强主动策略 + 三大照妖镜基准每日目标权重
    strategy_weights = generate_all_strategy_weights(ctx)

    # 4. 运行与模拟盘100%共用账务核心的实盘微结构同台回测
    arena_bt = run_arena_backtest(
        ctx,
        strategy_weights,
        start_date=backtest_start,
        run_sensitivity=run_sensitivity,
    )

    # 5. 更新 V3.3 防事后污染前瞻模拟盘账本（不在入锁前固化时钟，由账本在持锁提交前用实时钟二次复验 09:25）
    ledger = update_paper_ledger(
        ledger_path=data_dir / "paper_ledger.json",
        ctx=ctx,
        strategy_weights=strategy_weights,
        allow_reset_incompatible=reset_incompatible_ledger,
    )

    # 6. 为 3 个主动策略生成 100% 与代码一致的决策证据卡
    today_decisions = {}
    for spec in STRATEGIES:
        if spec.is_benchmark:
            continue
        tw = strategy_weights[spec.id].loc[latest_dt]
        pw = strategy_weights[spec.id].loc[prev_dt] if prev_dt is not None else None
        today_decisions[spec.id] = build_decision_cards(ctx, spec.id, tw, pw, dt=latest_dt)

    # 7. 宏观与基本面最新快照 + 35大分支全景雷达
    m = ctx.macro.loc[latest_dt]
    reg_map = {"offense": "进攻期（偏强）", "neutral": "震荡期（结构为主）", "defense": "防守期（风控优先）"}
    macro_latest = {
        "asof": str(latest_dt.date()),
        "hs300_close": round(float(m["hs300_close"]), 2),
        "hs300_ret_1d": round(float(m["hs300_ret_1d"]), 5),
        "hs300_ret_20d": round(float(m["hs300_ret_20d"]), 5),
        "hs300_pe": round(float(m["hs300_pe"]), 2) if pd.notna(m["hs300_pe"]) else None,
        "hs300_pe_pct_3y": round(float(m["hs300_pe_pct_3y"]), 1) if pd.notna(m["hs300_pe_pct_3y"]) else None,
        "cn10y_yield": round(float(m["cn10y_yield"]), 4) if pd.notna(m["cn10y_yield"]) else None,
        "hs300_erp": round(float(m["hs300_erp"]), 2) if pd.notna(m["hs300_erp"]) else None,
        "hs300_erp_pct_3y": round(float(m["hs300_erp_pct_3y"]), 1) if pd.notna(m["hs300_erp_pct_3y"]) else None,
        "macro_score": round(float(m["macro_score"]), 1),
        "regime": str(m["regime"]),
        "regime_label": reg_map[str(m["regime"])],
        "offense_cap": round(float(m["offense_cap"]), 2),
        "macro_trend": round(float(m["macro_trend"]), 1),
        "macro_breadth": round(float(m["macro_breadth"]), 1) if pd.notna(m["macro_breadth"]) else None,
        "macro_sentiment": round(float(m["macro_sentiment"]), 1) if pd.notna(m["macro_sentiment"]) else None,
        "macro_pressure": round(float(m["macro_pressure"]), 1) if pd.notna(m["macro_pressure"]) else None,
        "macro_risk_appetite": round(float(m["macro_risk_appetite"]), 1) if pd.notna(m["macro_risk_appetite"]) else None,
        "vix_percentile": round(float(m["vix_percentile"]), 1) if pd.notna(m["vix_percentile"]) else None,
        "vix_us_date": None if pd.isna(m["vix_us_date"]) else str(pd.Timestamp(m["vix_us_date"]).date()),
    }

    branches = build_branch_snapshot(ctx, dt=latest_dt)

    report = {
        "meta": {
            "version": STRATEGY_VERSION,
            "asof": str(latest_dt.date()),
            "generated_at": bundle.quality["generated_at"],
        },
        "data_quality": bundle.quality,
        "macro_latest": macro_latest,
        "today_decisions": today_decisions,
        "backtest": arena_bt,
        "paper_ledger": ledger,
        "branches": branches,
    }

    report_str = json.dumps(report, ensure_ascii=False, indent=2)
    _atomic_write_text(docs_dir / "report.json", report_str)
    _atomic_write_text(archive_dir / f"report_{latest_dt.date()}.json", report_str)
    html_str = render_dashboard_html(report)
    _atomic_write_text(docs_dir / "index.html", html_str)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="A股宏观多因子量化决策与模拟盘系统 V3.0")
    parser.add_argument("--asof", type=str, default=None, help="指定截止已收盘日期 YYYY-MM-DD")
    parser.add_argument("--require-asof", action="store_true", help="严格要求目标收盘日，核心数据缺失即停止发布")
    parser.add_argument("--offline", action="store_true", help="仅使用本地缓存运行")
    parser.add_argument("--force-refresh", action="store_true", help="强制全量重拉行情")
    parser.add_argument("--reset-ledger", action="store_true", help="显式重置旧版不兼容模拟盘账本为V3.0")
    parser.add_argument("--no-sensitivity", action="store_true", help="跳过参数敏感性检验以加快运行")
    parser.add_argument("--root", type=str, default=".", help="项目根目录")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    rep = run_pipeline(
        project_root=root,
        asof=args.asof,
        offline=args.offline,
        force_refresh=args.force_refresh,
        reset_incompatible_ledger=args.reset_ledger,
        run_sensitivity=not args.no_sensitivity,
        require_asof=args.require_asof,
    )
    m = rep["macro_latest"]
    d = rep["today_decisions"]["ai_adaptive"]
    print(f"=== A股全球多因子决策与模拟盘系统 V{rep['meta']['version']} ({m['asof']}) ===")
    print(
        f"大盘温度: {m['macro_score']} ({m['regime_label']}) | 沪深300: {m['hs300_close']} | "
        f"PE: {m['hs300_pe']} (3年分位 {m['hs300_pe_pct_3y']}%) | CN10Y: {m['cn10y_yield']}% | ERP: {m['hs300_erp']}%"
    )
    print(f"AI主理人结论: {d['headline']}")
    if d.get("blocked_high_premium_today"):
        print("高溢价硬闸门已拦截:")
        for b in d["blocked_high_premium_today"]:
            p_txt = f"{b['premium_pct']*100:+.2f}%" if b["premium_pct"] is not None else "缺净值"
            print(f"  - {b['code']} {b['name']}: 溢价 {p_txt} | {b['reason']}")
    print("统一实盘微结构同台赛马 (10万元起步·含分红拆分·真实整手):")
    for row in rep["backtest"]["leaderboard"]:
        print(
            f"  - {row['short_name']:<8} | 终值 ¥{row['final_equity']:>9,.0f} | 年化 {row['cagr']*100:+5.1f}% "
            f"| 最大回撤 {row['max_drawdown']*100:6.1f}% | 换手 {row['ann_turnover']:4.1f}x "
            f"| 均现金 {row['avg_cash_ratio']*100:4.1f}% | 拦截 {row['gate_blocks_count']:3d}次 | {row['verdict']}"
        )
    print(f"看板已输出至: {root / 'docs' / 'index.html'}")


if __name__ == "__main__":
    main()
