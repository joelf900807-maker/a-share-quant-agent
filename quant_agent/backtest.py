"""V3.1 统一实盘微结构回测引擎：成交时点溢价二次复验 + 除权参考价校正 + 延迟分红到账 + 因子消融诊断。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BACKTEST_START_DATE, COMMISSION_RATE, INITIAL_CAPITAL, SLIPPAGE_RATE
from .execution import (
    apply_corporate_actions_for_date,
    create_empty_account,
    execute_orders_at_open,
    mark_to_market,
    plan_next_open_orders,
)
from .factors import FactorContext
from .strategies import STRATEGIES, _build_ai_adaptive


def run_single_backtest(
    ctx: FactorContext,
    strategy_id: str,
    target_weights: pd.DataFrame,
    start_date: str = BACKTEST_START_DATE,
    initial_capital: float = INITIAL_CAPITAL,
    preload_prev_signal: bool = True,
    sub_status_by_date: dict[str, dict[str, dict]] | None = None,
) -> dict:
    """与前瞻模拟盘 100% 共用 execution.py 的历史逐日重放。"""
    dates = ctx.dates[ctx.dates >= pd.Timestamp(start_date)]
    if len(dates) < 2:
        raise ValueError(f"回测有效交易日不足: {len(dates)}")

    acct = create_empty_account(strategy_id, strategy_id, str(dates[0].date()), initial_capital=initial_capital)

    def _sub_map_for_date(dt_ts: pd.Timestamp) -> dict[str, dict] | None:
        if sub_status_by_date is not None:
            return sub_status_by_date.get(str(dt_ts.date()))
        return ctx.subscription_status if dt_ts == ctx.dates[-1] else None

    full_idx0 = ctx.dates.get_loc(dates[0])
    if preload_prev_signal and full_idx0 > 0:
        prev_t = ctx.dates[full_idx0 - 1]
        orders0, blocked0 = plan_next_open_orders(
            acct=acct,
            signal_date=str(prev_t.date()),
            target_w=target_weights.loc[prev_t],
            close_raw_row=ctx.close_raw.loc[prev_t],
            premium_row=ctx.premium.loc[prev_t],
            nav_asof_row=None,
            nav_age_row=ctx.nav_age_days.loc[prev_t],
            sub_status_map=_sub_map_for_date(prev_t),
            global_data_ok=True,
        )
        acct["pending_orders"] = orders0
        for b in blocked0:
            acct["trades"].append(
                {
                    "order_id": None,
                    "date": str(prev_t.date()),
                    "code": b["code"],
                    "name": b["name"],
                    "side": "BUY",
                    "status": "BLOCKED_BY_GATE",
                    "shares": 0,
                    "planned_shares": 0,
                    "price": None,
                    "amount": 0.0,
                    "fee": 0.0,
                    "reason": b["reason"],
                }
            )

    nav = np.zeros(len(dates), dtype=float)
    cash_ratio = np.zeros(len(dates), dtype=float)
    daily_turnover = np.zeros(len(dates), dtype=float)
    div_received_total = 0.0
    split_events_count = 0
    total_fees = 0.0

    for i, t in enumerate(dates):
        t_str = str(t.date())
        full_i = ctx.dates.get_loc(t)
        prev_close_row = ctx.close_raw.iloc[full_i - 1] if full_i > 0 else None
        open_row = ctx.open_raw.loc[t]
        close_row = ctx.close_raw.loc[t]

        # 1) 开盘前结算到期分红现金到账 + 登记当日拆分与除息（并获取当日拆分除权比例与每股分红）
        before_ev = len(acct["corporate_events"])
        split_ratios_today, div_per_share_today = apply_corporate_actions_for_date(acct, t, ctx.corporate_actions, record_log=True)
        for ev in acct["corporate_events"][before_ev:]:
            if ev["kind"] == "DIVIDEND_PAID":
                div_received_total += float(ev["cash_received"])
            elif ev["kind"] == "SPLIT":
                split_events_count += 1

        # 2) 用当日真实不复权开盘价执行前一日锁单（除权除息参考价校正 + 09:25盘前净值溢价二次复验）
        before_tr = len(acct["trades"])
        pre_open_eq, _, _ = mark_to_market(acct, open_row.combine_first(close_row), t_str)
        traded_notional = execute_orders_at_open(
            acct=acct,
            trade_date=t_str,
            open_raw_row=open_row,
            prev_close_raw_row=prev_close_row,
            nav_open_asof_row=ctx.nav_open_asof.loc[t],
            nav_open_age_row=ctx.nav_open_age_days.loc[t],
            split_ratios_today=split_ratios_today,
            div_per_share_today=div_per_share_today,
            global_data_ok=True,
            record_trades=True,
        )
        for tr in acct["trades"][before_tr:]:
            total_fees += float(tr.get("fee", 0.0))

        daily_turnover[i] = traded_notional / pre_open_eq if pre_open_eq > 0 else 0.0

        # 3) 收盘按真实不复权收盘价 + 现金 + 应收分红估值
        eq, _, _ = mark_to_market(acct, close_row, t_str)
        nav[i] = eq / initial_capital
        cash_ratio[i] = acct["cash"] / eq if eq > 0 else 1.0

        # 4) 收盘后为次交易日开盘锁定计划单（与模拟盘同口径复用该日时点申购快照，完整记录 BLOCKED_BY_GATE）
        orders, blocked = plan_next_open_orders(
            acct=acct,
            signal_date=t_str,
            target_w=target_weights.loc[t],
            close_raw_row=close_row,
            premium_row=ctx.premium.loc[t],
            nav_asof_row=None,
            nav_age_row=ctx.nav_age_days.loc[t],
            sub_status_map=_sub_map_for_date(t),
            global_data_ok=True,
        )
        acct["pending_orders"] = orders
        for b in blocked:
            acct["trades"].append(
                {
                    "order_id": None,
                    "date": t_str,
                    "code": b["code"],
                    "name": b["name"],
                    "side": "BUY",
                    "status": "BLOCKED_BY_GATE",
                    "shares": 0,
                    "planned_shares": 0,
                    "price": None,
                    "amount": 0.0,
                    "fee": 0.0,
                    "reason": b["reason"],
                }
            )

    nav_s = pd.Series(nav, index=dates, name="nav")
    ret_s = nav_s.pct_change().fillna(nav_s.iloc[0] - 1.0)
    filled_trades = sum(1 for tr in acct["trades"] if tr["status"] == "FILLED")
    rejected_trades = sum(1 for tr in acct["trades"] if tr["status"] == "REJECTED")

    return {
        "nav": nav_s,
        "daily_ret": ret_s,
        "daily_turnover": pd.Series(daily_turnover, index=dates),
        "cash_ratio": pd.Series(cash_ratio, index=dates),
        "final_equity": round(float(nav[-1] * initial_capital), 2),
        "total_fees": round(total_fees, 2),
        "div_received_total": round(div_received_total, 2),
        "split_events_count": split_events_count,
        "gate_blocks_count": int(acct.get("gate_blocks_count", 0)),
        "filled_trades": filled_trades,
        "rejected_trades": rejected_trades,
        "final_account": acct,
    }


def _slice_stats(nav: pd.Series, bench: pd.Series, start: str, end: str) -> dict | None:
    sub = nav.loc[(nav.index >= pd.Timestamp(start)) & (nav.index <= pd.Timestamp(end))]
    bsub = bench.loc[sub.index]
    if len(sub) < 20:
        return None
    yrs = len(sub) / 242.0
    ret = float(sub.iloc[-1] / sub.iloc[0] - 1.0)
    cagr = float((sub.iloc[-1] / sub.iloc[0]) ** (1.0 / yrs) - 1.0)
    dd = float((sub / sub.cummax() - 1.0).min())
    bcagr = float((bsub.iloc[-1] / bsub.iloc[0]) ** (1.0 / yrs) - 1.0)
    return {
        "return": round(ret, 4),
        "cagr": round(cagr, 4),
        "excess_vs_static": round(cagr - bcagr, 4),
        "max_dd": round(dd, 4),
    }


def _compute_metrics(sim: dict, hs300_nav: pd.Series, static_nav: pd.Series, strategy_id: str) -> dict:
    nav: pd.Series = sim["nav"]
    ret: pd.Series = sim["daily_ret"]
    n_days = len(nav)
    years = max(n_days / 242.0, 1e-6)

    total_return = float(nav.iloc[-1] - 1.0)
    cagr = float((nav.iloc[-1]) ** (1.0 / years) - 1.0) if nav.iloc[-1] > 0 else -1.0

    hs300_cagr = float((hs300_nav.iloc[-1]) ** (1.0 / years) - 1.0)
    static_cagr = float((static_nav.iloc[-1]) ** (1.0 / years) - 1.0)
    static_dd = float((static_nav / static_nav.cummax() - 1.0).min())

    ann_vol = float(ret.std() * np.sqrt(242.0)) if n_days > 2 else 0.0
    sharpe = float((ret.mean() * 242.0) / ann_vol) if ann_vol > 1e-8 else 0.0

    static_ret = static_nav.pct_change().fillna(0.0)
    static_vol = float(static_ret.std() * np.sqrt(242.0))
    static_sharpe = float((static_ret.mean() * 242.0) / static_vol) if static_vol > 1e-8 else 0.0

    active_ret = ret - static_ret
    te = float(active_ret.std() * np.sqrt(242.0))
    info_ratio = float((active_ret.mean() * 242.0) / te) if te > 1e-6 else 0.0

    dd = nav / nav.cummax() - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-6 else 0.0
    static_calmar = float(static_cagr / abs(static_dd)) if abs(static_dd) > 1e-6 else 0.0

    if n_days > 10:
        trimmed = ret.sort_values().iloc[:-5]
        ex_best5_nav = float((1.0 + trimmed).prod())
        ex_best5_cagr = float(ex_best5_nav ** (1.0 / years) - 1.0) if ex_best5_nav > 0 else -1.0
    else:
        ex_best5_cagr = cagr

    ann_turnover = float(sim["daily_turnover"].sum() / 2.0 / years)
    avg_cash_ratio = float(sim["cash_ratio"].mean())

    yearly: dict[str, float] = {}
    for yr, grp in nav.groupby(nav.index.year):
        prev_idx = nav.index.get_loc(grp.index[0]) - 1
        base = 1.0 if prev_idx < 0 else float(nav.iloc[prev_idx])
        yearly[str(yr)] = round(float(grp.iloc[-1] / base - 1.0), 4)

    regimes_history = {
        "2020_2021_growth": _slice_stats(nav, static_nav, "2020-01-02", "2021-12-31"),
        "2022_2023_bear_stress": _slice_stats(nav, static_nav, "2022-01-01", "2023-12-31"),
        "2024_2026_recent": _slice_stats(nav, static_nav, "2024-01-01", "2099-12-31"),
    }

    if strategy_id == "benchmark_cash":
        verdict = "基准（纯现金）"
    elif strategy_id == "benchmark_hs300":
        verdict = "基准（沪深300）"
    elif strategy_id == "benchmark_static_global":
        verdict = "照妖镜（静态均衡）"
    else:
        beats_static_risk_adj = (sharpe >= static_sharpe + 0.05) and (calmar >= static_calmar * 1.05)
        better_dd = abs(max_dd) < abs(static_dd) * 0.90
        if (cagr >= static_cagr) and beats_static_risk_adj and (ex_best5_cagr > 0):
            verdict = "通过 · 优于静态基准"
        elif (better_dd and sharpe >= static_sharpe) or (cagr > static_cagr):
            verdict = "观察 · 局部胜出"
        else:
            verdict = "未跑赢静态基准"

    return {
        "final_equity": sim["final_equity"],
        "total_return": round(total_return, 4),
        "cagr": round(cagr, 4),
        "excess_cagr_vs_hs300": round(cagr - hs300_cagr, 4),
        "excess_cagr_vs_static": round(cagr - static_cagr, 4),
        "ann_vol": round(ann_vol, 4),
        "max_drawdown": round(max_dd, 4),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "info_ratio_vs_static": round(info_ratio, 2),
        "ex_best5_cagr": round(ex_best5_cagr, 4),
        "ann_turnover": round(ann_turnover, 2),
        "avg_cash_ratio": round(avg_cash_ratio, 3),
        "total_fees": sim["total_fees"],
        "div_received_total": sim["div_received_total"],
        "split_events_count": sim["split_events_count"],
        "gate_blocks_count": sim["gate_blocks_count"],
        "filled_trades": sim["filled_trades"],
        "rejected_trades": sim["rejected_trades"],
        "subperiods": regimes_history,
        "yearly_returns": yearly,
        "verdict": verdict,
    }


def _run_sensitivity_and_ablation(ctx: FactorContext, start_date: str) -> list[dict]:
    """参数稳健性 + 严格同比归一化逐因子留一（Leave-One-Out）消融诊断（保持各市场状态权重结构不变，仅将目标因子归零并同比归一化）。"""
    cases: list[tuple[str, int, float, str | None]] = [
        ("参数·周期15日·控波11%", 15, 0.11, None),
        ("默认·全四因子(20日·11%)", 20, 0.11, None),
        ("参数·周期25日·控波11%", 25, 0.11, None),
        ("参数·周期20日·控波9%", 20, 0.09, None),
        ("严格留一·去掉动量", 20, 0.11, "momentum"),
        ("严格留一·去掉平稳度", 20, 0.11, "stability"),
        ("严格留一·去掉低拥挤", 20, 0.11, "anti_crowd"),
        ("严格留一·去掉量价确认", 20, 0.11, "volume"),
    ]
    out = []
    for label, step, tv, drop_f in cases:
        w = _build_ai_adaptive(ctx, rebalance_step=step, target_port_vol=tv, drop_factor=drop_f)
        sim = run_single_backtest(ctx, "ai_diag", w, start_date=start_date)
        nav = sim["nav"]
        yrs = max(len(nav) / 242.0, 1e-6)
        cagr = float(nav.iloc[-1] ** (1.0 / yrs) - 1.0)
        dd = float((nav / nav.cummax() - 1.0).min())
        ann_to = float(sim["daily_turnover"].sum() / 2.0 / yrs)
        out.append(
            {
                "label": label,
                "cagr": round(cagr, 4),
                "max_dd": round(dd, 4),
                "ann_turnover": round(ann_to, 2),
            }
        )
    return out


def run_arena_backtest(
    ctx: FactorContext,
    strategy_weights: dict[str, pd.DataFrame],
    start_date: str = BACKTEST_START_DATE,
    run_sensitivity: bool = True,
) -> dict:
    sims: dict[str, dict] = {}
    for spec in STRATEGIES:
        sims[spec.id] = run_single_backtest(ctx, spec.id, strategy_weights[spec.id], start_date=start_date)

    hs300_nav = sims["benchmark_hs300"]["nav"]
    static_nav = sims["benchmark_static_global"]["nav"]
    dates = hs300_nav.index

    leaderboard = []
    for spec in STRATEGIES:
        metrics = _compute_metrics(sims[spec.id], hs300_nav, static_nav, spec.id)
        leaderboard.append(
            {
                "id": spec.id,
                "name": spec.name,
                "short_name": spec.short_name,
                "style": spec.style,
                "description": spec.description,
                "is_benchmark": spec.is_benchmark,
                **metrics,
            }
        )

    step = max(1, len(dates) // 260)
    idx_pick = list(range(0, len(dates), step))
    if idx_pick[-1] != len(dates) - 1:
        idx_pick.append(len(dates) - 1)
    picked_dates = [str(dates[i].date()) for i in idx_pick]
    curves = {
        spec.id: [round(float(sims[spec.id]["nav"].iloc[i]), 4) for i in idx_pick]
        for spec in STRATEGIES
    }

    sensitivity = _run_sensitivity_and_ablation(ctx, start_date) if run_sensitivity else []

    return {
        "start_date": str(dates[0].date()),
        "end_date": str(dates[-1].date()),
        "sessions": int(len(dates)),
        "initial_capital": INITIAL_CAPITAL,
        "cost_model": f"真实ETF免印花税: 单边佣金{COMMISSION_RATE*10000:.1f}bp(最低¥1) + 单边滑点{SLIPPAGE_RATE*10000:.1f}bp；分红延迟2交易日到账",
        "engine_parity": "历史回测与前瞻模拟盘100%共用 quant_agent/execution.py（含开盘成交时点溢价二次复验与除权参考价校正）",
        "leaderboard": leaderboard,
        "curve_dates": picked_dates,
        "curves": curves,
        "sensitivity": sensitivity,
        "factor_diagnostics": ctx.factor_diagnostics,
    }
