"""V3.2 核心风控、盘前可得性、除权除息、交易所日历唯一会话与全链路双路径对账回归测试套件（16项硬核断言）。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from quant_agent.backtest import run_single_backtest
from quant_agent.config import BROAD_INDICES, CSI_VALUATION_INDICES, LOW_TICKET_BOND_CODE, UNIVERSE
from quant_agent.data_loader import CorporateAction, MarketBundle, _reconstruct_actions_and_adj
from quant_agent.execution import (
    apply_corporate_actions_for_date,
    create_empty_account,
    evaluate_buy_gate,
    execute_orders_at_open,
    mark_to_market,
    plan_next_open_orders,
)
from quant_agent.factors import build_factor_context, rolling_past_percentile
from quant_agent.paper_broker import (
    _is_order_valid_for_session,
    _ledger_file_lock,
    next_exchange_session,
    update_paper_ledger,
)
from quant_agent.strategies import generate_all_strategy_weights

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _make_synthetic_bundle(n_days: int = 340, seed: int = 42, premium_override: dict[str, float] | None = None) -> MarketBundle:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)

    def _gen_ohlcv(drift: float, vol: float, start: float) -> pd.DataFrame:
        rets = rng.normal(drift, vol, size=n_days)
        close = start * np.cumprod(1.0 + rets)
        open_ = close * (1.0 + rng.normal(0.0, vol * 0.2, size=n_days))
        high = np.maximum(open_, close) * 1.01
        low = np.minimum(open_, close) * 0.99
        volume = rng.integers(1_000_000, 9_000_000, size=n_days).astype(float)
        return pd.DataFrame(
            {"open": open_, "close": close, "high": high, "low": low, "volume": volume, "amount": volume * close},
            index=dates,
        )

    indices = {k: _gen_ohlcv(0.0003, 0.011, 3800.0) for k in BROAD_INDICES}
    etf_raw: dict[str, pd.DataFrame] = {}
    etf_adj: dict[str, pd.DataFrame] = {}
    etf_nav: dict[str, pd.DataFrame] = {}
    actions: dict[str, list[CorporateAction]] = {}

    for idx, asset in enumerate(UNIVERSE):
        if asset.code == "511260":
            start_px, drift, vol = 136.0, 0.00015, 0.003
        elif asset.code == "511010":
            start_px, drift, vol = 142.0, 0.00012, 0.0025
        elif asset.code == LOW_TICKET_BOND_CODE:
            start_px, drift, vol = 10.3, 0.00012, 0.002
        elif asset.role == "defense":
            start_px, drift, vol = 7.5, 0.0002, 0.008
        else:
            start_px, drift, vol = 1.4 + (idx % 5) * 0.4, 0.0005, 0.015

        df = _gen_ohlcv(drift, vol, start_px)
        etf_raw[asset.code] = df
        etf_adj[asset.code] = df.copy()
        prem = (premium_override or {}).get(asset.code, 0.0)
        nav_vals = df["close"] / (1.0 + prem)
        etf_nav[asset.code] = pd.DataFrame({"nav": nav_vals, "eq_ret": 0.0, "note": ""}, index=dates)
        actions[asset.code] = []

    csi_pe = {k: pd.Series(12.0 + rng.normal(0, 0.5, size=n_days).cumsum() * 0.02, index=dates).clip(lower=6.0) for k in CSI_VALUATION_INDICES}
    cn10y = pd.Series(1.8 + rng.normal(0, 0.02, size=n_days).cumsum() * 0.01, index=dates).clip(lower=1.0)
    vix = pd.Series(16.0 + rng.normal(0, 2.0, size=n_days).cumsum() * 0.05, index=dates).clip(lower=10.0)

    return MarketBundle(
        asof=dates[-1],
        indices=indices,
        etf_adj=etf_adj,
        etf_raw=etf_raw,
        etf_nav=etf_nav,
        subscription_status={},
        corporate_actions=actions,
        csi_pe=csi_pe,
        cn10y_yield=cn10y,
        vix=vix,
        quality={"asof": str(dates[-1].date()), "crosscheck_passed": True, "trade_gate_ok": True, "data_sha256": "testsha123456789"},
    )


def _slice_bundle(bundle_full: MarketBundle, dt: pd.Timestamp) -> MarketBundle:
    return MarketBundle(
        asof=dt,
        indices={k: v.loc[:dt].copy() for k, v in bundle_full.indices.items()},
        etf_adj={k: v.loc[:dt].copy() for k, v in bundle_full.etf_adj.items()},
        etf_raw={k: v.loc[:dt].copy() for k, v in bundle_full.etf_raw.items()},
        etf_nav={k: v.loc[:dt].copy() for k, v in bundle_full.etf_nav.items()},
        subscription_status={},
        corporate_actions=bundle_full.corporate_actions,
        csi_pe={k: v.loc[:dt].copy() for k, v in bundle_full.csi_pe.items()},
        cn10y_yield=bundle_full.cn10y_yield.loc[:dt].copy(),
        vix=bundle_full.vix.loc[:dt].copy(),
        quality={"asof": str(dt.date()), "crosscheck_passed": True, "trade_gate_ok": True, "data_sha256": "abc123"},
    )


def test_rolling_past_percentile_has_no_lookahead():
    s = pd.Series(np.linspace(1.0, 200.0, 200))
    p1 = rolling_past_percentile(s, window=150, min_periods=120)
    s_mut = s.copy()
    s_mut.iloc[160:] = -999.0
    p2 = rolling_past_percentile(s_mut, window=150, min_periods=120)
    assert np.allclose(p1.iloc[:156].dropna(), p2.iloc[:156].dropna())


def test_backtest_no_future_leak_and_cash_identity():
    bundle = _make_synthetic_bundle(n_days=260)
    ctx = build_factor_context(bundle)
    weights = generate_all_strategy_weights(ctx)

    cash_sim = run_single_backtest(ctx, "benchmark_cash", weights["benchmark_cash"], start_date=str(ctx.dates[130].date()))
    assert np.allclose(cash_sim["nav"].to_numpy(), 1.0)

    sim_a = run_single_backtest(ctx, "ai_adaptive", weights["ai_adaptive"], start_date=str(ctx.dates[130].date()))
    bundle_b = _make_synthetic_bundle(n_days=260)
    for code in bundle_b.etf_raw:
        bundle_b.etf_raw[code].iloc[-1, :] *= 1.8
        bundle_b.etf_adj[code].iloc[-1, :] *= 1.8
    ctx_b = build_factor_context(bundle_b)
    w_b = generate_all_strategy_weights(ctx_b)
    sim_b = run_single_backtest(ctx_b, "ai_adaptive", w_b["ai_adaptive"], start_date=str(ctx_b.dates[130].date()))
    assert np.allclose(sim_a["nav"].iloc[:-1].to_numpy(), sim_b["nav"].iloc[:-1].to_numpy(), atol=1e-9)


def test_freshness_gate_7d_pass_8d_reject_and_unknown_age_reject_all_assets():
    """国内与跨境统一执行 7 天新鲜度门禁：7天放行、8天拒单、未知年龄(None)拒单、极端溢价绝不绕过。"""
    assert evaluate_buy_gate("510300", premium=0.002, global_data_ok=True, nav_age_days=7)[0] is True
    assert evaluate_buy_gate("510300", premium=0.002, global_data_ok=True, nav_age_days=8)[0] is False
    assert evaluate_buy_gate("510300", premium=0.002, global_data_ok=True, nav_age_days=None)[0] is False

    assert evaluate_buy_gate("513030", premium=0.005, global_data_ok=True, nav_age_days=7)[0] is True
    assert evaluate_buy_gate("513030", premium=0.005, global_data_ok=True, nav_age_days=8)[0] is False
    assert evaluate_buy_gate("513030", premium=0.005, global_data_ok=True, nav_age_days=None)[0] is False
    assert evaluate_buy_gate("513100", premium=0.75, global_data_ok=True, nav_age_days=2)[0] is False
    assert evaluate_buy_gate("510300", premium=0.0, global_data_ok=False, nav_age_days=1)[0] is False


def test_qdii_open_nav_strictly_pre_open_across_weekday_and_weekend():
    """回归 Codex P0：无条件强制断言（涵盖周三常规日与周一跨周末），T-1/T-2 盘后才披露的 QDII 净值绝不泄露给 T 日 09:25 撮合！"""
    bundle = _make_synthetic_bundle(n_days=220)
    dates = bundle.indices["hs300"].index
    # 明确找到样本内的一个周三与一个周一（均保证前置至少有 4 个交易日）
    wed_idx = [i for i in range(150, len(dates) - 10) if dates[i].weekday() == 2][-1]
    mon_idx = [i for i in range(wed_idx + 5, len(dates) - 2) if dates[i].weekday() == 0][-1]

    for target_i in (wed_idx, mon_idx):
        t = dates[target_i]
        t_m1 = dates[target_i - 1]
        t_m2 = dates[target_i - 2]
        t_m3 = dates[target_i - 3]
        bundle.etf_nav["513500"].loc[t_m3, "nav"] = 2.00
        bundle.etf_nav["513500"].loc[t_m2, "nav"] = 8.88
        bundle.etf_nav["513500"].loc[t_m1, "nav"] = 9.99

    ctx = build_factor_context(bundle)
    # 无论周三还是跨周末的周一，09:25 盘前保守净值 nav_open_asof 均必须取 <= T-3交易日(2.00)，绝不偷用 T-1(9.99) 或 T-2(8.88)！
    assert abs(float(ctx.nav_open_asof.loc[dates[wed_idx], "513500"]) - 2.00) < 1e-6
    assert abs(float(ctx.nav_open_asof.loc[dates[mon_idx], "513500"]) - 2.00) < 1e-6

    # 回归 Codex P0 反例：周一收盘锁单也只能取 <= 前2交易日(周四)，开盘撮合(周二)按合规划盘前净值(¥0.96)算+4.17%必须拒买！
    tue_idx = mon_idx + 1
    assert dates[tue_idx].weekday() == 1
    bundle2 = _make_synthetic_bundle(n_days=220)
    d2 = bundle2.indices["hs300"].index
    # 周四净值 0.96（盘前合规可得），周五净值 1.00（周二盘后才披露，不可用！），周二开盘 1.00（相对0.96溢价 +4.17% > 2.5%）
    bundle2.etf_nav["513500"].loc[d2[mon_idx - 2], "nav"] = 0.96  # 周四
    bundle2.etf_nav["513500"].loc[d2[mon_idx - 1], "nav"] = 1.00  # 周五（周二盘后才披露）
    bundle2.etf_nav["513500"].loc[d2[mon_idx], "nav"] = 1.00
    bundle2.etf_raw["513500"].loc[d2[mon_idx], ["open", "close", "high", "low"]] = 0.97  # 周一收盘相对周四0.96溢价+1.04%放行锁单
    bundle2.etf_raw["513500"].loc[d2[tue_idx], ["open", "close", "high", "low"]] = 1.00  # 周二开盘1.00相对周四0.96溢价+4.17%！
    ctx2 = build_factor_context(bundle2)
    cw = pd.DataFrame(0.0, index=ctx2.dates, columns=ctx2.close_adj.columns)
    cw.loc[d2[mon_idx] : d2[tue_idx], "513500"] = 0.20
    sim2 = run_single_backtest(ctx2, "test_t3", cw, start_date=str(d2[mon_idx].date()), preload_prev_signal=False)
    rej = [tr for tr in sim2["final_account"]["trades"] if tr["code"] == "513500" and tr["status"] == "REJECTED"]
    assert len(rej) >= 1 and "溢价率 +4.17%" in rej[0]["reason"]
    assert "513500" not in sim2["final_account"]["positions"]


def test_open_execution_rechecks_live_premium_with_frozen_sub_status():
    """开盘按真实开盘价 + 盘前净值 + 订单冻结的盘前申赎快照二次复验，绝不放行开盘跳高溢价！"""
    acct = create_empty_account("ai_adaptive", "AI", "2026-01-01")
    acct["cash"] = 100000.0
    acct["pending_orders"] = [
        {
            "order_id": "b-qdii",
            "signal_date": "2026-01-02",
            "code": "513500",
            "name": "标普500ETF",
            "side": "BUY",
            "shares": 10000,
            "ref_close": 1.01,
            "max_buy_price": 1.045,
            "sub_status_at_lock": {"sgzt": "开放申购"},
            "target_weight": 0.10,
            "reason": "新进建仓",
        }
    ]
    execute_orders_at_open(
        acct=acct,
        trade_date="2026-01-05",
        open_raw_row=pd.Series({"513500": 1.03}),
        prev_close_raw_row=pd.Series({"513500": 1.01}),
        nav_open_asof_row=pd.Series({"513500": 1.00}),
        nav_open_age_row=pd.Series({"513500": 3.0}),
        record_trades=True,
    )
    assert "513500" not in acct["positions"]
    assert acct["trades"][0]["status"] == "REJECTED"
    assert "溢价率 +3.00%" in acct["trades"][0]["reason"]


def test_ex_dividend_day_sell_not_misclassified_as_limit_down():
    """回归 Codex P0 反例：昨收¥1.00、每份分红¥0.10、今开¥0.90，除息基准为¥0.90(0%涨跌)，绝不可误判-10%跌停拒卖！"""
    acct = create_empty_account("ai_adaptive", "AI", "2026-01-01")
    acct["cash"] = 50000.0
    acct["positions"]["510300"] = {"shares": 10000, "avg_cost": 1.00, "name": "沪深300ETF", "last_valid_price": 1.00, "last_price_date": "2026-01-18", "bought_today": 0}
    acct["pending_orders"] = [
        {"order_id": "s-div", "signal_date": "2026-01-18", "code": "510300", "name": "沪深300ETF", "side": "SELL", "shares": 10000, "ref_close": 1.00, "max_buy_price": None, "target_weight": 0.0, "reason": "清仓"}
    ]
    dt = pd.Timestamp("2026-01-19")
    actions = {"510300": [CorporateAction(date=dt, code="510300", kind="DIVIDEND", value=0.10, note="大额分红")]}
    splits_today, divs_today = apply_corporate_actions_for_date(acct, dt, actions, record_log=True)

    execute_orders_at_open(
        acct=acct,
        trade_date="2026-01-19",
        open_raw_row=pd.Series({"510300": 0.90}),
        prev_close_raw_row=pd.Series({"510300": 1.00}),
        split_ratios_today=splits_today,
        div_per_share_today=divs_today,
        record_trades=True,
    )
    assert "510300" not in acct["positions"]
    assert acct["trades"][0]["status"] == "FILLED" and acct["trades"][0]["price"] == 0.90


def test_split_day_sell_not_misclassified_as_limit_down():
    acct = create_empty_account("ai_adaptive", "AI", "2026-01-01")
    acct["cash"] = 50000.0
    acct["positions"]["513500"] = {"shares": 2000, "avg_cost": 2.70, "name": "标普500ETF", "last_valid_price": 2.80, "last_price_date": "2026-03-29", "bought_today": 0}
    acct["pending_orders"] = [
        {"order_id": "s-split", "signal_date": "2026-03-29", "code": "513500", "name": "标普500ETF", "side": "SELL", "shares": 2000, "ref_close": 2.80, "max_buy_price": None, "target_weight": 0.0, "reason": "清仓"}
    ]
    dt = pd.Timestamp("2026-03-30")
    actions = {"513500": [CorporateAction(date=dt, code="513500", kind="SPLIT", value=2.0, note="1拆2")]}
    splits_today, divs_today = apply_corporate_actions_for_date(acct, dt, actions, record_log=True)

    assert acct["positions"]["513500"]["shares"] == 4000
    execute_orders_at_open(
        acct=acct,
        trade_date="2026-03-30",
        open_raw_row=pd.Series({"513500": 1.40}),
        prev_close_raw_row=pd.Series({"513500": 2.80}),
        split_ratios_today=splits_today,
        div_per_share_today=divs_today,
        record_trades=True,
    )
    assert "513500" not in acct["positions"]
    assert acct["trades"][0]["status"] == "FILLED" and acct["trades"][0]["shares"] == 4000


def test_sell_order_not_blocked_by_downward_gap_stop_loss():
    acct = create_empty_account("ai_adaptive", "AI", "2026-01-01")
    acct["cash"] = 50000.0
    acct["positions"]["510300"] = {"shares": 10000, "avg_cost": 4.0, "name": "沪深300ETF", "last_valid_price": 4.0, "last_price_date": "2026-01-02", "bought_today": 0}
    acct["pending_orders"] = [
        {"order_id": "s1", "signal_date": "2026-01-02", "code": "510300", "name": "沪深300ETF", "side": "SELL", "shares": 10000, "ref_close": 4.0, "max_buy_price": None, "target_weight": 0.0, "reason": "风控卖出"},
        {"order_id": "b1", "signal_date": "2026-01-02", "code": "512890", "name": "红利低波ETF", "side": "BUY", "shares": 10000, "ref_close": 1.2, "max_buy_price": 1.242, "target_weight": 0.15, "reason": "新进建仓"},
    ]
    execute_orders_at_open(
        acct,
        "2026-01-05",
        pd.Series({"510300": 3.76, "512890": 1.26}),
        pd.Series({"510300": 4.0, "512890": 1.2}),
        nav_open_asof_row=pd.Series({"510300": 4.0, "512890": 1.2}),
        nav_open_age_row=pd.Series({"510300": 3.0, "512890": 3.0}),
        record_trades=True,
    )
    assert "510300" not in acct["positions"]
    assert [t for t in acct["trades"] if t["code"] == "510300"][0]["status"] == "FILLED"
    assert [t for t in acct["trades"] if t["code"] == "512890"][0]["status"] == "REJECTED"


def test_dividend_delayed_settlement_not_usable_at_ex_date_open():
    acct = create_empty_account("value_dca", "定投", "2026-01-01")
    acct["cash"] = 10000.0
    acct["positions"]["510300"] = {"shares": 10000, "avg_cost": 4.0, "name": "沪深300ETF", "last_valid_price": 4.0, "last_price_date": "2026-01-18", "bought_today": 0}
    d0 = pd.Timestamp("2026-01-19")
    actions = {"510300": [CorporateAction(date=d0, code="510300", kind="DIVIDEND", value=0.10, note="分红")]}

    apply_corporate_actions_for_date(acct, d0, actions, record_log=True)
    assert acct["cash"] == 10000.0
    eq0, _, _ = mark_to_market(acct, pd.Series({"510300": 3.90}), "2026-01-19")
    assert eq0 == 50000.0

    apply_corporate_actions_for_date(acct, pd.Timestamp("2026-01-20"), actions, record_log=True)
    assert acct["cash"] == 10000.0
    apply_corporate_actions_for_date(acct, pd.Timestamp("2026-01-21"), actions, record_log=True)
    assert acct["cash"] == 11000.0


def test_exclusive_file_lock_never_unlinked_by_failed_contender():
    with tempfile.TemporaryDirectory() as tmp:
        lp = Path(tmp) / "paper_ledger.json"
        lock_file = lp.with_suffix(".lock")
        with _ledger_file_lock(lp):
            assert lock_file.exists()
            with pytest.raises(RuntimeError):
                with _ledger_file_lock(lp):
                    pass
            assert lock_file.exists()
        assert not lock_file.exists()


def test_exchange_calendar_holiday_and_strict_unique_session_binding():
    """回归 Codex P0：节假日跳休市日、缺失绑定字段必拒、合法盘前锁单跨会话必作废绝不顺延！"""
    # 2026 五一假期休市 05-01 ~ 05-05，04-30 收盘后唯一目标会话必须是 2026-05-06
    assert next_exchange_session("2026-04-30") == "2026-05-06"
    # 2026 国庆休市 10-01 ~ 10-07，09-30 收盘后唯一目标会话必须是 2026-10-08
    assert next_exchange_session("2026-09-30") == "2026-10-08"
    # 2026-12-31 跨年进入 2027（01-01~01-03 元旦休市），下一交易日必须是 2027-01-04
    assert next_exchange_session("2026-12-31") == "2027-01-04"
    # 2027 春节除夕 02-05 ~ 02-14 休市，02-04 收盘后下一交易日必须是 2027-02-15
    assert next_exchange_session("2027-02-04") == "2027-02-15"
    # 超出已维护日历覆盖年份（2027-12-31 之后落入 2028）必须返回 None 强制停发新单
    assert next_exchange_session("2027-12-31") is None

    # 缺失 target_exec_date 或 expires_at 必须拒绝
    ok_missing, _ = _is_order_valid_for_session(
        {"signal_date": "2026-04-30", "locked_at": "2026-04-30T18:30:00+08:00"}, "2026-05-06"
    )
    assert ok_missing is False

    # 合法盘前锁单绑定 2026-05-06，若漏跑落到 2026-05-07 必须作废（严禁顺延！）
    valid_order = {
        "signal_date": "2026-04-30",
        "target_exec_date": "2026-05-06",
        "expires_at": "2026-05-06T09:25:00+08:00",
        "locked_at": "2026-04-30T18:30:00+08:00",
    }
    assert _is_order_valid_for_session(valid_order, "2026-05-06")[0] is True
    assert _is_order_valid_for_session(valid_order, "2026-05-07")[0] is False


def test_late_generation_expires_immediately_and_missed_session_never_carries_over():
    bundle_full = _make_synthetic_bundle(n_days=210)
    dates = bundle_full.indices["hs300"].index
    t0, t1, t2 = dates[-3], dates[-2], dates[-1]

    with tempfile.TemporaryDirectory() as tmp:
        lp = Path(tmp) / "paper_ledger.json"
        ctx0 = build_factor_context(_slice_bundle(bundle_full, t0))
        w0 = generate_all_strategy_weights(ctx0)
        late_noon = datetime.fromisoformat(f"{t1.date()}T13:03:00+08:00")
        l0 = update_paper_ledger(lp, ctx0, w0, now_shanghai=late_noon)
        assert any(ev["event"] == "EXPIRED_AT_GENERATION" for ev in l0["audit_log"])
        assert all(len(a["pending_orders"]) == 0 for a in l0["accounts"].values())

        ctx2 = build_factor_context(_slice_bundle(bundle_full, t2))
        w2 = generate_all_strategy_weights(ctx2)
        l2 = update_paper_ledger(lp, ctx2, w2, now_shanghai=datetime.fromisoformat(f"{t2.date()}T18:30:00+08:00"))
        assert any(ev["event"] == "MISSED_SESSION_GAP" for ev in l2["audit_log"])
        assert all(tr["status"] != "FILLED" for a in l2["accounts"].values() for tr in a["trades"])
        assert all(len(a["positions"]) == 0 for a in l2["accounts"].values())


def test_commit_time_realtime_clock_recheck_blocks_crossing_0925():
    """回归 Codex P0：09:24:59 进锁生成并通过写盘前检查，写完临时文件在 os.replace 前一刻已到 09:25:01 -> 必须销毁临时文件并清空待发挂单！"""
    bundle_full = _make_synthetic_bundle(n_days=210)
    dates = bundle_full.indices["hs300"].index
    t0 = dates[-2]
    next_s = next_exchange_session(str(t0.date()))
    assert next_s is not None

    ticks = iter(
        [
            datetime.fromisoformat(f"{next_s}T09:24:59+08:00"),  # 入锁生成通过
            datetime.fromisoformat(f"{next_s}T09:25:01+08:00"),  # 临时文件落盘后、os.replace 前一刻已越界！
            datetime.fromisoformat(f"{next_s}T09:25:02+08:00"),  # 发布凭据时间戳
        ]
    )

    with tempfile.TemporaryDirectory() as tmp:
        lp = Path(tmp) / "paper_ledger.json"
        ctx0 = build_factor_context(_slice_bundle(bundle_full, t0))
        w0 = generate_all_strategy_weights(ctx0)
        ledger = update_paper_ledger(lp, ctx0, w0, clock=lambda: next(ticks))
        assert any(ev["event"] == "EXPIRED_BEFORE_COMMIT" for ev in ledger["audit_log"])
        assert all(len(a["pending_orders"]) == 0 for a in ledger["accounts"].values())


def test_os_replace_crossing_0925_rejected_by_publish_receipt_on_reload(monkeypatch):
    """回归 Codex P0：在替换 ledger_path 的 os.replace 调用内部把假时钟推进到 09:25:01，锁定读钟确在替换之后，重读撮合必须作废！"""
    import os as _os
    import quant_agent.paper_broker as pb

    bundle_full = _make_synthetic_bundle(n_days=210)
    dates = bundle_full.indices["hs300"].index
    t0, t1 = dates[-2], dates[-1]
    next_s = next_exchange_session(str(t0.date()))
    assert next_s == str(t1.date())

    current_time = [datetime.fromisoformat(f"{next_s}T09:24:59+08:00")]
    real_replace = _os.replace

    with tempfile.TemporaryDirectory() as tmp:
        lp = Path(tmp) / "paper_ledger.json"

        def _advancing_replace(src, dst):
            res = real_replace(src, dst)
            if Path(dst) == lp:
                # 精确模拟 os.replace 本身落地完成时已跨过 09:25 截止点！
                current_time[0] = datetime.fromisoformat(f"{next_s}T09:25:01+08:00")
            return res

        monkeypatch.setattr(pb.os, "replace", _advancing_replace)

        ctx0 = build_factor_context(_slice_bundle(bundle_full, t0))
        w0 = generate_all_strategy_weights(ctx0)
        l0 = update_paper_ledger(lp, ctx0, w0, clock=lambda: current_time[0])
        assert len(l0["accounts"]["benchmark_hs300"]["pending_orders"]) >= 1

        # 恢复真实 os.replace，次日从磁盘重读账本与凭据撮合：必须因 published_at=09:25:01 作废，0 笔成交！
        monkeypatch.setattr(pb.os, "replace", real_replace)
        ctx1 = build_factor_context(_slice_bundle(bundle_full, t1))
        w1 = generate_all_strategy_weights(ctx1)
        l1 = update_paper_ledger(lp, ctx1, w1, now_shanghai=datetime.fromisoformat(f"{t1.date()}T18:30:00+08:00"))
        hs = l1["accounts"]["benchmark_hs300"]
        assert len(hs["positions"]) == 0
        assert all(tr["status"] != "FILLED" for tr in hs["trades"])
        assert any(tr["status"] == "EXPIRED_LATE_LOCK" and "09:25" in tr["reason"] for tr in hs["trades"])


def test_daily_final_weights_strictly_obey_psd_vol_cap_including_negative_cov():
    """回归 Codex P1：含非调仓日及负协方差对冲场景，最终截断后全区间每日输出权重真实60日PSD波动率必须严格 <= target_port_vol！"""
    from quant_agent.strategies import _build_ai_adaptive, _portfolio_ann_vol_60d

    bundle = _make_synthetic_bundle(n_days=220, seed=19)
    # 故意在黄金(518880)与沪深300(510300)之间注入强烈负相关，复现负协方差下截断削弱对冲的边界
    base_rets = bundle.etf_adj["510300"]["close"].pct_change().fillna(0.0)
    neg_close = 7.5 * (1.0 - 0.85 * base_rets).cumprod()
    bundle.etf_adj["518880"]["close"] = neg_close
    bundle.etf_raw["518880"]["close"] = neg_close
    bundle.etf_nav["518880"]["nav"] = neg_close

    ctx = build_factor_context(bundle)
    cap = 0.11
    w = _build_ai_adaptive(ctx, rebalance_step=20, target_port_vol=cap)
    for i in range(70, len(ctx.dates)):
        row = {c: float(v) for c, v in w.iloc[i].items() if float(v) > 0}
        if not row:
            continue
        v = _portfolio_ann_vol_60d(ctx, i, row)
        assert v <= cap + 1e-9, f"日期 {ctx.dates[i].date()} 终态波动 {v:.8f} 超过上限 {cap}"


def test_leave_one_out_ablation_skips_removed_factor_nan():
    """回归 Codex P1：严格对比被移除列置 NaN 前后全矩阵权重 100% 相等，且至少一只具体风险标的权重严格 > 0.04！"""
    from quant_agent.config import RISK_ASSET_CODES
    from quant_agent.strategies import _build_ai_adaptive

    bundle = _make_synthetic_bundle(n_days=200, seed=11)
    bundle.etf_adj["510300"]["close"] = np.linspace(3.0, 5.2, 200)
    bundle.etf_raw["510300"]["close"] = np.linspace(3.0, 5.2, 200)
    bundle.etf_nav["510300"]["nav"] = np.linspace(3.0, 5.2, 200)
    bundle.indices["hs300"]["close"] = np.linspace(3000.0, 4800.0, 200)

    ctx_clean = build_factor_context(bundle)
    w_clean = _build_ai_adaptive(ctx_clean, rebalance_step=20, target_port_vol=0.11, drop_factor="volume")

    ctx_nan = build_factor_context(bundle)
    ctx_nan.f_volume.loc[:, :] = np.nan
    w_nan = _build_ai_adaptive(ctx_nan, rebalance_step=20, target_port_vol=0.11, drop_factor="volume")

    assert np.allclose(w_clean.to_numpy(), w_nan.to_numpy(), atol=1e-12)
    assert any(float(w_nan.iloc[-1][c]) > 0.04 for c in RISK_ASSET_CODES if c in w_nan.columns)


def test_uncovered_calendar_year_halts_new_orders():
    """回归 Codex P0：日历未覆盖年份（如落入 2028）必须写入 CALENDAR_UNCOVERED_HALT 并停止发单！"""
    bundle = _make_synthetic_bundle(n_days=140)
    # 将整个日期轴平移到 2027-12-31 结尾
    new_dates = pd.bdate_range(end="2027-12-31", periods=140)
    for k in bundle.indices:
        bundle.indices[k].index = new_dates
    for c in bundle.etf_raw:
        bundle.etf_raw[c].index = new_dates
        bundle.etf_adj[c].index = new_dates
        bundle.etf_nav[c].index = new_dates
    for k in bundle.csi_pe:
        bundle.csi_pe[k].index = new_dates
    bundle.cn10y_yield.index = new_dates
    bundle.vix.index = new_dates
    bundle.asof = new_dates[-1]

    ctx = build_factor_context(bundle)
    w = generate_all_strategy_weights(ctx)
    with tempfile.TemporaryDirectory() as tmp:
        lp = Path(tmp) / "paper_ledger.json"
        ledger = update_paper_ledger(lp, ctx, w, now_shanghai=datetime.fromisoformat("2027-12-31T18:30:00+08:00"))
        assert any(ev["event"] == "CALENDAR_UNCOVERED_HALT" for ev in ledger["audit_log"])
        assert all(len(a["pending_orders"]) == 0 for a in ledger["accounts"].values())


def test_end_to_end_raw_reconstruct_multi_asset_backtest_paper_exact_parity():
    """
    全链路双路径逐笔对账：从原始 raw + nav（走真实 _reconstruct_actions_and_adj 重建），
    多标的覆盖 1拆2拆分、现金分红除息、延迟2日到账、高溢价拒买，断言逐日现金/持仓/成交/拒单 100% 一致！
    """
    bundle_full = _make_synthetic_bundle(n_days=220, seed=77)
    dates = bundle_full.indices["hs300"].index
    window_dates = dates[-6:]  # d0锁单 -> d1买入 -> d2(510300除息 & 513500拆股) -> d3 -> d4(分红到账) -> d5

    d_event = window_dates[2]
    d_prev = window_dates[1]

    # 1) 在原始 raw + nav 中构造 510300 现金分红（d_event 当日除息 0.10 元）
    bundle_full.etf_nav["510300"].loc[d_prev, "nav"] = 4.00
    bundle_full.etf_nav["510300"].loc[d_event, "nav"] = 3.90
    bundle_full.etf_nav["510300"].loc[d_event, "eq_ret"] = 0.0
    bundle_full.etf_nav["510300"].loc[d_event, "note"] = "分红：每10份派现金元"
    bundle_full.etf_raw["510300"].loc[d_prev, "close"] = 4.00
    bundle_full.etf_raw["510300"].loc[d_event:, ["open", "close", "high", "low"]] *= 0.975

    # 2) 在原始 raw + nav 中构造 159920 1拆2（先让 d0/d1 溢价≈0% 保证正常建仓，d_prev 为净值折算基准日 -> d_event 场内开盘除权生效）
    bundle_full.etf_raw["159920"].loc[dates[-10] : d_prev, ["open", "close", "high", "low"]] = 2.00
    bundle_full.etf_nav["159920"].loc[dates[-10] : window_dates[0], "nav"] = 2.00
    bundle_full.etf_nav["159920"].loc[d_prev, "nav"] = 1.00
    bundle_full.etf_nav["159920"].loc[d_prev, "eq_ret"] = 0.0
    bundle_full.etf_nav["159920"].loc[d_prev, "note"] = "拆分：每份基金份额分拆份"
    bundle_full.etf_raw["159920"].loc[d_event:, ["open", "close", "high", "low"]] = 1.00
    bundle_full.etf_nav["159920"].loc[d_event:, "nav"] = 1.00

    # 3) 构造 513100 极端高溢价 (+15%) 触发双边锁单拦截 (BLOCKED_BY_GATE)
    bundle_full.etf_nav["513100"].loc[dates[-10] :, "nav"] = bundle_full.etf_raw["513100"].loc[dates[-10] :, "close"] / 1.15
    # 4) 构造国内 ETF 512890 的 Codex 反例：d0 锁单时盘后净值 1.00(溢价0%放行)，次日盘前最新净值跌至 0.97、d1 开盘 1.00(+3.09% > +1.5%)
    #    双路径必须 100% 一致按次日盘前最新净值 0.97 算出 +3.09% 并一致 REJECTED！
    bundle_full.etf_raw["512890"].loc[dates[-10] : window_dates[0], ["open", "close", "high", "low"]] = 1.00
    bundle_full.etf_nav["512890"].loc[dates[-10] : dates[-7], "nav"] = 1.00
    bundle_full.etf_nav["512890"].loc[window_dates[0], "nav"] = 0.97  # d0 晚间公布的新净值，在 d1 09:25 开盘前可得！
    bundle_full.etf_raw["512890"].loc[d_prev, ["open", "close", "high", "low"]] = 1.00  # 相对 d0 盘前0.97溢价+3.09%！
    bundle_full.etf_nav["512890"].loc[d_prev:, "nav"] = 0.97

    # 5) 构造同一份时点申购快照：513500 处于“暂停申购”且溢价 +1.2% (>+1.0%上限)，验证双路径用同一时点快照一致拒单！
    bundle_full.etf_raw["513500"].loc[dates[-10] :, ["open", "close", "high", "low"]] = 2.024
    bundle_full.etf_nav["513500"].loc[dates[-10] :, "nav"] = 2.000
    sub_snap = {"513500": {"ok": True, "sgzt": "暂停申购", "shzt": "场内卖出"}}
    sub_by_date = {str(dt.date()): sub_snap for dt in window_dates}

    # 走真实 _reconstruct_actions_and_adj 重建全部公司行动与纯净前复权
    for code in ("510300", "159920", "513100", "512890", "513500"):
        adj, acts = _reconstruct_actions_and_adj(code, bundle_full.etf_raw[code], bundle_full.etf_nav[code])
        bundle_full.etf_adj[code] = adj
        bundle_full.corporate_actions[code] = acts

    # 确认从原始数据真实重建出了 510300 分红与 159920 拆分
    assert any(a.kind == "DIVIDEND" and a.date == d_event for a in bundle_full.corporate_actions["510300"])
    assert any(a.kind == "SPLIT" and a.date == d_event and a.value == 2.0 for a in bundle_full.corporate_actions["159920"])

    ctx_full = build_factor_context(bundle_full)
    prem_split_day = float(ctx_full.premium.loc[d_event, "159920"])
    assert abs(prem_split_day) < 0.02, f"拆分日净值被重复除权导致假溢价: {prem_split_day}"

    # 构造固定多标的权重（覆盖分红 + 拆分 + 高溢价拦截 + 暂停申购+1.2%拦截 + 盘前新净值开盘+3.09%拒单 + 债券）
    custom_w = pd.DataFrame(0.0, index=ctx_full.dates, columns=ctx_full.close_adj.columns)
    custom_w.loc[window_dates, "510300"] = 0.28
    custom_w.loc[window_dates, "159920"] = 0.22
    custom_w.loc[window_dates, "513100"] = 0.12  # 高溢价 +15% -> BLOCKED_BY_GATE
    custom_w.loc[window_dates, "513500"] = 0.10  # 暂停申购且 +1.2% -> BLOCKED_BY_GATE
    custom_w.loc[window_dates[0], "512890"] = 0.12  # d1 开盘按盘前新净值0.97算+3.09% -> REJECTED
    custom_w.loc[window_dates, LOW_TICKET_BOND_CODE] = 0.14
    w_map = generate_all_strategy_weights(ctx_full)
    w_map["ai_adaptive"] = custom_w

    # 路径 A：回测引擎（传入同一份点时申购快照 sub_by_date）
    bt_sim = run_single_backtest(
        ctx_full,
        "ai_adaptive",
        custom_w,
        start_date=str(window_dates[0].date()),
        preload_prev_signal=False,
        sub_status_by_date=sub_by_date,
    )
    bt_acct = bt_sim["final_account"]

    # 路径 B：前瞻模拟盘每天 18:30 逐日推进（注入同一份点时申购快照 sub_snap）
    with tempfile.TemporaryDirectory() as tmp:
        lp = Path(tmp) / "paper_ledger.json"
        for dt in window_dates:
            b_sub = _slice_bundle(bundle_full, dt)
            b_sub.subscription_status = sub_snap
            ctx_sub = build_factor_context(b_sub)
            w_sub = {k: v.loc[:dt] for k, v in w_map.items()}
            ledger = update_paper_ledger(lp, ctx_sub, w_sub, now_shanghai=datetime.fromisoformat(f"{dt.date()}T18:30:00+08:00"))

        pp_acct = ledger["accounts"]["ai_adaptive"]
        for i, dt in enumerate(window_dates):
            bt_eq = round(float(bt_sim["nav"].iloc[i] * 100_000.0), 2)
            pp_eq = pp_acct["nav_history"][i]["equity"]
            assert abs(bt_eq - pp_eq) < 1e-6

        assert abs(bt_acct["cash"] - pp_acct["cash"]) < 1e-6
        assert {c: p["shares"] for c, p in bt_acct["positions"].items()} == {c: p["shares"] for c, p in pp_acct["positions"].items()}
        assert "513100" not in pp_acct["positions"] and "513500" not in pp_acct["positions"] and "159920" in pp_acct["positions"]
        assert any(ev["kind"] == "DIVIDEND_PAID" for ev in pp_acct["corporate_events"])
        assert any(ev["kind"] == "SPLIT" and ev["code"] == "159920" for ev in pp_acct["corporate_events"])

        # 按顺序逐字比较完整交易字典（含 order_id / planned_shares / amount / fee / reason 全部字段一字不差！）
        assert bt_acct["trades"] == pp_acct["trades"]
        assert sum(1 for t in pp_acct["trades"] if t["status"] == "FILLED") >= 3
        assert any(t["code"] == "513100" and t["status"] == "BLOCKED_BY_GATE" for t in pp_acct["trades"])
        assert any(t["code"] == "513500" and t["status"] == "BLOCKED_BY_GATE" and "暂停申购" in t["reason"] for t in pp_acct["trades"])
        rej_512890 = [t for t in pp_acct["trades"] if t["code"] == "512890" and t["status"] == "REJECTED"]
        assert len(rej_512890) >= 1 and "+3.09%" in rej_512890[0]["reason"]


def test_stale_price_valuation_not_cost_basis():
    acct = create_empty_account("ai_adaptive", "AI", "2026-01-01")
    acct["cash"] = 50000.0
    acct["positions"]["510300"] = {"shares": 10000, "avg_cost": 4.0, "name": "沪深300ETF", "last_valid_price": 4.5, "last_price_date": "2026-01-05", "bought_today": 0}
    eq, status, stale = mark_to_market(acct, pd.Series({"510300": np.nan}), "2026-01-06")
    assert status == "STALE_LAST_CLOSE" and stale == ["510300"] and eq == 95000.0


def test_100k_low_ticket_bond_reduces_idle_cash():
    bundle = _make_synthetic_bundle(n_days=240)
    ctx = build_factor_context(bundle)
    w = generate_all_strategy_weights(ctx)
    sim = run_single_backtest(ctx, "low_vol_all_weather", w["low_vol_all_weather"], start_date=str(ctx.dates[140].date()))
    assert float(sim["cash_ratio"].mean()) < 0.06


def test_dashboard_plain_summary_accuracy_and_edge_cases():
    from quant_agent.dashboard import _render_plain_summary

    # 1. 中间地带 + 防守仓位 + 高溢价拦截
    rep_normal = {
        "macro_latest": {
            "hs300_pe": 13.19,
            "hs300_pe_pct_3y": 61.8,
            "hs300_erp": 6.07,
            "hs300_erp_pct_3y": 59.9,
            "cn10y_yield": 1.5077,
            "macro_score": 37.3,
            "regime_label": "防守期（风控优先）",
        },
        "data_quality": {"crosscheck_passed": True, "trade_gate_ok": True},
        "today_decisions": {
            "ai_adaptive": {
                "allocation_summary": {"offense": 0.14, "global": 0.0, "defense": 0.84, "cash": 0.02},
                "blocked_high_premium_today": [
                    {"code": "513100", "name": "纳指ETF", "premium_pct": 0.2056},
                ],
            }
        },
    }
    html_normal = _render_plain_summary(rep_normal)
    assert "13.19" in html_normal and "62%" in html_normal and "+6.07%" in html_normal
    assert "防御为主" in html_normal and "84%" in html_normal and "14%" in html_normal
    assert "纳指ETF" in html_normal and "+20.56%" in html_normal

    # 2. 低估打折区 + 积极进攻 + 无高溢价
    rep_cheap = {
        "macro_latest": {
            "hs300_pe": 10.2,
            "hs300_pe_pct_3y": 15.0,
            "hs300_erp": 8.1,
            "hs300_erp_pct_3y": 88.0,
            "cn10y_yield": 1.7,
            "macro_score": 72.0,
            "regime_label": "进攻期",
        },
        "data_quality": {"crosscheck_passed": True, "trade_gate_ok": True},
        "today_decisions": {
            "ai_adaptive": {
                "allocation_summary": {"offense": 0.50, "global": 0.20, "defense": 0.25, "cash": 0.05},
                "blocked_high_premium_today": [],
            }
        },
    }
    html_cheap = _render_plain_summary(rep_cheap)
    assert "低估打折区" in html_cheap and "积极进攻" in html_cheap and "70%" in html_cheap and "均未触发高溢价硬拦截" in html_cheap

    # 3. 缺省值与数据核验异常不崩溃
    rep_missing = {
        "macro_latest": {"macro_score": None, "regime_label": "防守期"},
        "data_quality": {"crosscheck_passed": False, "trade_gate_ok": False},
        "today_decisions": {"ai_adaptive": {"allocation_summary": {"cash": 1.0}}},
    }
    html_missing = _render_plain_summary(rep_missing)
    assert "暂不完整" in html_missing and "空仓避险" in html_missing and "自动关闸暂停新买" in html_missing


def test_dashboard_paper_positions_and_trades_details():
    from quant_agent.dashboard import _render_paper_ledger_block

    ledger = {
        "version": "3.5",
        "inception_locked_at": "2026-12-16T19:07:00+08:00",
        "last_processed_date": "2026-12-23",
        "accounts": {
            "ai_adaptive": {
                "strategy_name": "AI 全球控波低频轮动主理人",
                "initial_capital": 100000.0,
                "cash": 3845.14,
                "positions": {
                    "159928": {
                        "shares": 19100,
                        "avg_cost": 0.72847,
                        "name": "主要消费ETF",
                        "last_valid_price": 0.731,
                        "last_price_date": "2026-12-23",
                    },
                    "511260": {
                        "shares": 200,
                        "avg_cost": 137.11205,
                        "name": "10年国债ETF",
                        "last_valid_price": 134.764,
                        "last_price_date": "2026-12-21",
                    },
                },
                "trades": [
                    {"date": "2026-12-17", "side": "BUY", "code": "159928", "name": "主要消费ETF", "shares": 19100, "price": 0.728, "status": "FILLED", "reason": "新进建仓"},
                    {"date": "2026-12-17", "side": "BUY", "code": "511260", "name": "10年国债ETF", "shares": 200, "price": 137.023, "status": "FILLED", "reason": "新进建仓"},
                    {"date": "2026-12-23", "side": "BUY", "code": "513500", "name": "标普500ETF", "shares": 0, "price": None, "status": "BLOCKED_BY_GATE", "reason": "溢价率 +11.06% 超过上限 +2.5%"},
                ],
                "pending_orders": [],
                "nav_history": [
                    {"date": "2026-12-23", "equity": 99000.0, "cash": 3845.14, "receivable_dividends": 50.0, "return_pct": -0.01}
                ],
            },
            "benchmark_cash": {
                "strategy_name": "对照组 · 纯现金空仓",
                "initial_capital": 100000.0,
                "cash": 100000.0,
                "positions": {},
                "trades": [],
                "pending_orders": [],
                "nav_history": [
                    {"date": "2026-12-23", "equity": 100000.0, "cash": 100000.0, "return_pct": 0.0}
                ],
            },
        },
    }
    rows_html, details_html = _render_paper_ledger_block(ledger)
    # 主表统计准确
    assert "2笔 / 1拦" in rows_html
    assert "2026-12-17 买2笔" in rows_html
    assert "0笔 / 0拦" in rows_html
    assert "暂无成交" in rows_html
    # 持仓明细含份额、成本、旧价标记、浮盈与应收分红
    assert "19,100 份" in details_html
    assert "¥0.7285" in details_html
    assert "旧价 2026-12-21" in details_html
    assert "应收分红 ¥50.00" in details_html
    assert "+48.32" in details_html  # (0.731 - 0.72847) * 19100 = 48.323
    assert "标普500ETF" in details_html and "拦截" in details_html
    assert "当前空仓，全部资产为可用现金 ¥100,000.00" in details_html
