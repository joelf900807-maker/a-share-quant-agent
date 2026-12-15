"""V3.1 统一不复权整手撮合、公司行动与成交时点硬风控闸门引擎（回测与前瞻模拟盘 100% 共用，逐笔完全一致）。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import (
    ASSET_BY_CODE,
    BUY_UPWARD_CHASE_TOLERANCE,
    COMMISSION_RATE,
    DIVIDEND_SETTLE_DELAY_SESSIONS,
    DOMESTIC_BUY_MAX_PREMIUM,
    HOLDING_FORCE_TRIM_PREMIUM,
    INITIAL_CAPITAL,
    LOT_SIZE,
    MIN_COMMISSION,
    NAV_MAX_STALE_CALENDAR_DAYS,
    ONE_WAY_EST_COST_RATE,
    QDII_BUY_MAX_PREMIUM,
    SLIPPAGE_RATE,
    STRATEGY_VERSION,
    SUSPEND_SUB_BUY_MAX_PREMIUM,
)
from .data_loader import CorporateAction


def calc_trade_fee(gross_amount: float) -> float:
    """真实 ETF 场内交易摩擦（免印花税）：佣金万1.5(最低¥1) + 单边滑点5bp。"""
    if gross_amount <= 0:
        return 0.0
    commission = max(MIN_COMMISSION, gross_amount * COMMISSION_RATE)
    slippage = gross_amount * SLIPPAGE_RATE
    return round(commission + slippage, 2)


def evaluate_buy_gate(
    code: str,
    premium: float | None,
    sub_status: dict | None = None,
    global_data_ok: bool = True,
    nav_age_days: float | None = None,
) -> tuple[bool, str]:
    """
    统一盘前/成交时点买入硬闸门（国内与跨境全标的统一执行）：
    1) 全局双源核验未通过 -> 硬阻断；
    2) 官方净值缺失、净值年龄未知(None)或超过 7 个自然日 -> 硬阻断（绝不放行陈旧或未知新鲜度标的）；
    3) 溢价率超上限（跨境 > +2.5%，国内 > +1.5%，极端正溢价绝不置空）-> 硬阻断；
    4) 盘前可得申购状态显示暂停/封闭申购且溢价 > +1.0% -> 硬阻断。
    """
    if not global_data_ok:
        return False, "全局8路双源核验未通过（或离线模式），硬阻断所有新开买单"

    asset = ASSET_BY_CODE[code]
    max_prem = QDII_BUY_MAX_PREMIUM if asset.role == "global" else DOMESTIC_BUY_MAX_PREMIUM

    if premium is None or not np.isfinite(premium):
        return False, "缺少有效盘前官方净值，无法核验溢价率，硬阻断"

    if nav_age_days is None or not np.isfinite(nav_age_days):
        return False, "官方净值滞后天数未知，拒绝盲买"

    if float(nav_age_days) > NAV_MAX_STALE_CALENDAR_DAYS:
        return False, f"官方净值已滞后 {int(nav_age_days)} 个自然日(>{NAV_MAX_STALE_CALENDAR_DAYS}日)，硬阻断"

    sgzt = str((sub_status or {}).get("sgzt") or "")
    is_sub_paused = ("暂停" in sgzt) or ("封闭" in sgzt)

    if premium > max_prem:
        return False, f"溢价率 {premium*100:+.2f}% 超过上限 +{max_prem*100:.1f}%，硬阻断禁止追高"
    if is_sub_paused and premium > SUSPEND_SUB_BUY_MAX_PREMIUM:
        return False, f"基金处于【{sgzt}】且溢价 {premium*100:+.2f}% > +{SUSPEND_SUB_BUY_MAX_PREMIUM*100:.1f}%，硬阻断"

    return True, "硬闸门放行"


def should_force_trim_premium(code: str, premium: float | None) -> tuple[bool, str]:
    """已持仓高溢价兑现风控：溢价飙升超过 +8.0% 强制触发高溢价兑现卖出。"""
    if premium is not None and np.isfinite(premium) and premium > HOLDING_FORCE_TRIM_PREMIUM:
        return True, f"持仓溢价飙升至 {premium*100:+.2f}% (>+{HOLDING_FORCE_TRIM_PREMIUM*100:.0f}%)，触发高溢价兑现"
    return False, ""


def create_empty_account(
    strategy_id: str,
    strategy_name: str,
    inception_date: str,
    initial_capital: float = INITIAL_CAPITAL,
) -> dict[str, Any]:
    return {
        "strategy_id": strategy_id,
        "strategy_name": strategy_name,
        "strategy_version": STRATEGY_VERSION,
        "inception_date": inception_date,
        "initial_capital": float(initial_capital),
        "cash": float(initial_capital),
        "receivable_dividends": [],  # [{"ex_date": str, "code": str, "amount": float, "sessions_left": int}]
        "positions": {},
        "pending_orders": [],
        "trades": [],
        "corporate_events": [],
        "nav_history": [],
        "gate_blocks_count": 0,
    }


def apply_corporate_actions_for_date(
    acct: dict[str, Any],
    trade_date: pd.Timestamp,
    actions_by_code: dict[str, list[CorporateAction]],
    record_log: bool = True,
) -> tuple[dict[str, float], dict[str, float]]:
    """
    开盘前结算：
    1) 推进应收分红队列（延迟 DIVIDEND_SETTLE_DELAY_SESSIONS 个交易日真正到账为可用现金）；
    2) 登记当日生效的份额拆分/合并与现金分红，返回 (split_ratios_today, div_per_share_today)
       供开盘撮合按交易所精确除权除息参考价 (prev_close - div) / split_k 校正，彻底消除除息/拆股误判跌停！
    """
    t_str = str(trade_date.date())

    # 1) 结算已到期的应收分红 -> 正式入可用现金
    still_pending = []
    for item in acct.setdefault("receivable_dividends", []):
        item["sessions_left"] = int(item["sessions_left"]) - 1
        if item["sessions_left"] <= 0:
            acct["cash"] = round(acct["cash"] + float(item["amount"]), 2)
            if record_log:
                acct["corporate_events"].append(
                    {
                        "date": t_str,
                        "code": item["code"],
                        "name": ASSET_BY_CODE[item["code"]].name,
                        "kind": "DIVIDEND_PAID",
                        "ex_date": item["ex_date"],
                        "cash_received": float(item["amount"]),
                    }
                )
        else:
            still_pending.append(item)
    acct["receivable_dividends"] = still_pending

    # 2) 处理当日生效的拆分与除息登记
    split_ratios_today: dict[str, float] = {}
    div_per_share_today: dict[str, float] = {}
    for code, pos in list(acct["positions"].items()):
        if pos["shares"] <= 0:
            continue
        for act in actions_by_code.get(code, []):
            if act.date != trade_date:
                continue
            if act.kind == "SPLIT":
                old_shares = int(pos["shares"])
                new_shares = max(1, int(round(old_shares * act.value)))
                pos["shares"] = new_shares
                pos["avg_cost"] = round(pos["avg_cost"] / act.value, 5)
                if pos.get("last_valid_price"):
                    pos["last_valid_price"] = round(pos["last_valid_price"] / act.value, 5)
                split_ratios_today[code] = act.value
                if record_log:
                    acct["corporate_events"].append(
                        {
                            "date": t_str,
                            "code": code,
                            "name": ASSET_BY_CODE[code].name,
                            "kind": "SPLIT",
                            "ratio": act.value,
                            "old_shares": old_shares,
                            "new_shares": new_shares,
                            "note": act.note,
                        }
                    )
            elif act.kind == "DIVIDEND":
                div_per_share_today[code] = div_per_share_today.get(code, 0.0) + float(act.value)
                cash_div = round(pos["shares"] * act.value, 2)
                if cash_div > 0:
                    acct["receivable_dividends"].append(
                        {
                            "ex_date": t_str,
                            "code": code,
                            "amount": cash_div,
                            "sessions_left": DIVIDEND_SETTLE_DELAY_SESSIONS,
                        }
                    )
                    if record_log:
                        acct["corporate_events"].append(
                            {
                                "date": t_str,
                                "code": code,
                                "name": ASSET_BY_CODE[code].name,
                                "kind": "DIVIDEND_EX",
                                "per_share": act.value,
                                "shares": pos["shares"],
                                "cash_receivable": cash_div,
                                "settle_delay_sessions": DIVIDEND_SETTLE_DELAY_SESSIONS,
                                "note": act.note,
                            }
                        )

    # 即使当前未持仓，若某挂单标的今日除权或除息，也收集其拆分倍数与每股分红用于参考价校正
    for od in acct.get("pending_orders", []):
        code = od["code"]
        for act in actions_by_code.get(code, []):
            if act.date != trade_date:
                continue
            if act.kind == "SPLIT" and code not in split_ratios_today:
                split_ratios_today[code] = act.value
            elif act.kind == "DIVIDEND" and code not in div_per_share_today:
                div_per_share_today[code] = float(act.value)

    return split_ratios_today, div_per_share_today


def mark_to_market(
    acct: dict[str, Any],
    close_raw_row: pd.Series,
    trade_date: str,
) -> tuple[float, str, list[str]]:
    """按当日真实不复权收盘价 + 现金 + 应收未到账分红计算总资产；停牌缺价显式标为 STALE_LAST_CLOSE。"""
    mkt_val = 0.0
    stale_codes: list[str] = []
    for code, pos in acct["positions"].items():
        px = close_raw_row.get(code)
        if pd.notna(px) and float(px) > 0:
            px_f = float(px)
            pos["last_valid_price"] = round(px_f, 5)
            pos["last_price_date"] = trade_date
            mkt_val += pos["shares"] * px_f
        else:
            fallback = float(pos.get("last_valid_price") or pos["avg_cost"])
            mkt_val += pos["shares"] * fallback
            stale_codes.append(code)
    receivable = sum(float(x["amount"]) for x in acct.get("receivable_dividends", []))
    status = "STALE_LAST_CLOSE" if stale_codes else "MARK_TO_MARKET"
    return round(float(acct["cash"] + receivable + mkt_val), 2), status, stale_codes


def execute_orders_at_open(
    acct: dict[str, Any],
    trade_date: str,
    open_raw_row: pd.Series,
    prev_close_raw_row: pd.Series | None,
    nav_open_asof_row: pd.Series | None = None,
    nav_open_age_row: pd.Series | None = None,
    split_ratios_today: dict[str, float] | None = None,
    div_per_share_today: dict[str, float] | None = None,
    global_data_ok: bool = True,
    record_trades: bool = True,
) -> float:
    """
    严格使用 09:25 开盘前已公开数据的撮合引擎：
    1) 除权除息基准参考价严格按交易所公式 adj_prev_close = (prev_close - div) / split_k 校正，
       绝不把 1 拆 2 或高额分红除息误判成跌停拒卖；
    2) 开盘成交时点按真实可成交开盘价 op_f + 09:25 盘前已发布官方净值 nav_open_asof + 订单冻结的盘前申赎快照 sub_status_at_lock
       二次复验溢价率与 7 天新鲜度门禁，绝不回用盘后数据！
    3) 买卖解耦：买单防追高上限 +3.5%；卖单不设向下价格带（仅跌停一字板或停牌无法成交）。
    """
    pending = acct.get("pending_orders", [])
    if not pending:
        return 0.0

    for pos in acct["positions"].values():
        pos["bought_today"] = 0

    splits = split_ratios_today or {}
    divs = div_per_share_today or {}
    ordered = sorted(pending, key=lambda o: 0 if o["side"] == "SELL" else 1)
    traded_notional = 0.0

    for order in ordered:
        code = order["code"]
        side = order["side"]
        asset = ASSET_BY_CODE[code]

        split_k = float(splits.get(code, 1.0))
        div_d = float(divs.get(code, 0.0))
        req_shares = int(round(int(order["shares"]) * split_k))
        ref_close_raw = prev_close_raw_row.get(code) if prev_close_raw_row is not None else order.get("ref_close")
        adj_prev_close = None
        if ref_close_raw is not None and pd.notna(ref_close_raw) and float(ref_close_raw) > 0:
            adj_prev_close = max(1e-4, (float(ref_close_raw) - div_d) / split_k)
        max_buy_px = None
        if order.get("max_buy_price") is not None:
            raw_ref = float(order.get("ref_close") or 0.0)
            if raw_ref > 0 and div_d > 0:
                ex_ratio = max(0.05, (raw_ref - div_d) / raw_ref)
                max_buy_px = float(order["max_buy_price"]) * ex_ratio / split_k
            else:
                max_buy_px = float(order["max_buy_price"]) / split_k

        op = open_raw_row.get(code)
        reject_reason = None

        if pd.isna(op) or float(op) <= 0:
            reject_reason = "停牌或无有效开盘价"
        else:
            op_f = float(op)
            if adj_prev_close is not None and adj_prev_close > 0:
                gap = op_f / adj_prev_close - 1.0
                if side == "BUY" and gap >= asset.limit_pct:
                    reject_reason = f"开盘涨幅 +{gap*100:.2f}% 疑似涨停一字板，无法买入"
                elif side == "SELL" and gap <= -asset.limit_pct:
                    reject_reason = f"开盘跌幅 {gap*100:.2f}% 疑似跌停一字板，无法卖出"

            if reject_reason is None and side == "BUY":
                if max_buy_px is not None and op_f > max_buy_px:
                    reject_reason = f"真实开盘价 ¥{op_f:.4f} 高于防追高上限 ¥{max_buy_px:.4f}，放弃追高"
                else:
                    # 成交时点真实开盘价溢价率二次硬闸门复验：
                    # 回测与前瞻模拟盘 100% 统一使用当日 09:25 盘前最新已披露净值 nav_open_asof_row 与 nav_open_age_row 核算，
                    # 确保昨收锁单后若次日盘前净值已更新下跌，双路径一致按最新盘前净值复验拦截（nav_at_lock 仅作锁单审计留痕）！
                    open_prem = None
                    nav_age = None
                    if nav_open_asof_row is not None and code in nav_open_asof_row.index and pd.notna(nav_open_asof_row.get(code)):
                        nv = float(nav_open_asof_row.get(code))
                        if nv > 0:
                            open_prem = op_f / nv - 1.0
                        if nav_open_age_row is not None and code in nav_open_age_row.index and pd.notna(nav_open_age_row.get(code)):
                            nav_age = float(nav_open_age_row.get(code))
                    sub_st = order.get("sub_status_at_lock")
                    ok_open, gate_msg = evaluate_buy_gate(
                        code,
                        open_prem,
                        sub_status=sub_st,
                        global_data_ok=global_data_ok,
                        nav_age_days=nav_age,
                    )
                    if not ok_open:
                        acct["gate_blocks_count"] = int(acct.get("gate_blocks_count", 0)) + 1
                        reject_reason = f"开盘成交时点硬闸门拦截: {gate_msg}"

        if reject_reason is not None:
            if record_trades:
                acct["trades"].append(
                    {
                        "order_id": order.get("order_id"),
                        "date": trade_date,
                        "code": code,
                        "name": asset.name,
                        "side": side,
                        "status": "REJECTED",
                        "shares": 0,
                        "planned_shares": req_shares,
                        "price": None if pd.isna(op) else round(float(op), 4),
                        "amount": 0.0,
                        "fee": 0.0,
                        "reason": reject_reason,
                    }
                )
            continue

        op_f = float(op)
        if side == "SELL":
            cur = acct["positions"].get(code)
            if not cur or cur["shares"] <= 0:
                continue
            available = int(cur["shares"]) - (int(cur.get("bought_today", 0)) if asset.settlement == "T+1" else 0)
            if available <= 0:
                continue
            is_full_exit = float(order.get("target_weight", 0.0)) <= 0.005 or req_shares >= available
            sell_shares = available if is_full_exit else min(available, (req_shares // LOT_SIZE) * LOT_SIZE)
            if sell_shares <= 0:
                continue
            gross = sell_shares * op_f
            fee = calc_trade_fee(gross)
            acct["cash"] = round(acct["cash"] + gross - fee, 2)
            remain = int(cur["shares"]) - sell_shares
            if remain <= 0:
                acct["positions"].pop(code, None)
            else:
                cur["shares"] = remain
            traded_notional += gross
            if record_trades:
                acct["trades"].append(
                    {
                        "order_id": order.get("order_id"),
                        "date": trade_date,
                        "code": code,
                        "name": asset.name,
                        "side": "SELL",
                        "status": "FILLED",
                        "shares": sell_shares,
                        "price": round(op_f, 4),
                        "amount": round(gross, 2),
                        "fee": fee,
                        "reason": order.get("reason", "策略调仓/风控卖出"),
                    }
                )
        else:
            req_lots = req_shares // LOT_SIZE
            if req_lots <= 0:
                continue
            est_lot_cost = op_f * LOT_SIZE * (1.0 + COMMISSION_RATE + SLIPPAGE_RATE)
            max_lots = int(max(0.0, acct["cash"] - MIN_COMMISSION) // est_lot_cost) if est_lot_cost > 0 else 0
            buy_lots = min(req_lots, max_lots)
            while buy_lots > 0:
                g = buy_lots * LOT_SIZE * op_f
                f = calc_trade_fee(g)
                if g + f <= acct["cash"] + 1e-6:
                    break
                buy_lots -= 1

            buy_shares = buy_lots * LOT_SIZE
            if buy_shares < LOT_SIZE:
                if record_trades:
                    acct["trades"].append(
                        {
                            "order_id": order.get("order_id"),
                            "date": trade_date,
                            "code": code,
                            "name": asset.name,
                            "side": "BUY",
                            "status": "REJECTED",
                            "shares": 0,
                            "planned_shares": req_shares,
                            "price": round(op_f, 4),
                            "amount": 0.0,
                            "fee": 0.0,
                            "reason": "可用现金不足1手，放弃买入",
                        }
                    )
                continue

            gross = buy_shares * op_f
            fee = calc_trade_fee(gross)
            acct["cash"] = round(acct["cash"] - gross - fee, 2)
            cur = acct["positions"].get(code)
            if cur:
                new_shares = int(cur["shares"]) + buy_shares
                new_cost = (cur["shares"] * cur["avg_cost"] + gross + fee) / new_shares
                cur["shares"] = new_shares
                cur["avg_cost"] = round(new_cost, 5)
                cur["last_valid_price"] = round(op_f, 5)
                cur["bought_today"] = int(cur.get("bought_today", 0)) + buy_shares
            else:
                acct["positions"][code] = {
                    "shares": buy_shares,
                    "avg_cost": round((gross + fee) / buy_shares, 5),
                    "name": asset.name,
                    "last_valid_price": round(op_f, 5),
                    "last_price_date": trade_date,
                    "bought_today": buy_shares,
                }
            traded_notional += gross
            if record_trades:
                acct["trades"].append(
                    {
                        "order_id": order.get("order_id"),
                        "date": trade_date,
                        "code": code,
                        "name": asset.name,
                        "side": "BUY",
                        "status": "FILLED",
                        "shares": buy_shares,
                        "price": round(op_f, 4),
                        "amount": round(gross, 2),
                        "fee": fee,
                        "reason": order.get("reason", "策略建仓/增持"),
                    }
                )

    acct["pending_orders"] = []
    return traded_notional


def plan_next_open_orders(
    acct: dict[str, Any],
    signal_date: str,
    target_w: pd.Series,
    close_raw_row: pd.Series,
    premium_row: pd.Series | None = None,
    nav_asof_row: pd.Series | None = None,
    nav_age_row: pd.Series | None = None,
    sub_status_map: dict[str, dict] | None = None,
    global_data_ok: bool = True,
    locked_at_iso: str | None = None,
    target_exec_date: str | None = None,
    expires_at_iso: str | None = None,
    data_sha256: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """T日收盘后生成次交易日开盘计划单（绑定显式目标交易日与09:25截止时间，并过溢价率与申赎硬闸门）。"""
    equity, _, _ = mark_to_market(acct, close_raw_row, signal_date)
    if equity <= 0:
        return [], []

    orders: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    all_codes = sorted(set(acct["positions"].keys()) | set(target_w[target_w > 0.005].index))

    seq = 0
    for code in all_codes:
        px = close_raw_row.get(code)
        if pd.isna(px) or float(px) <= 0:
            continue
        px_f = float(px)
        asset = ASSET_BY_CODE[code]
        prem = float(premium_row.get(code)) if (premium_row is not None and code in premium_row.index and pd.notna(premium_row.get(code))) else None
        nav_at_lock = float(nav_asof_row.get(code)) if (nav_asof_row is not None and code in nav_asof_row.index and pd.notna(nav_asof_row.get(code))) else None
        nav_age = float(nav_age_row.get(code)) if (nav_age_row is not None and code in nav_age_row.index and pd.notna(nav_age_row.get(code))) else None
        sub_st = (sub_status_map or {}).get(code)

        cur_shares = int(acct["positions"].get(code, {}).get("shares", 0))
        tw = float(target_w.get(code, 0.0))

        force_trim, trim_reason = should_force_trim_premium(code, prem)
        if cur_shares > 0 and force_trim:
            tw = 0.0

        cur_val = cur_shares * px_f
        target_val = equity * tw
        diff_val = target_val - cur_val

        if tw > 0.005 and abs(diff_val) < equity * 0.02:
            continue

        if diff_val < 0:
            if cur_shares <= 0:
                continue
            sell_shares = cur_shares if tw <= 0.005 else min(cur_shares, int(abs(diff_val) // (px_f * LOT_SIZE)) * LOT_SIZE)
            if sell_shares <= 0:
                continue
            seq += 1
            reason = trim_reason if force_trim else ("目标清仓/风控离场" if tw <= 0.005 else "目标权重下调减仓")
            orders.append(
                {
                    "order_id": f"{acct['strategy_id']}-{signal_date}-S{seq:02d}-{code}",
                    "strategy_version": STRATEGY_VERSION,
                    "signal_date": signal_date,
                    "target_exec_date": target_exec_date,
                    "expires_at": expires_at_iso,
                    "locked_at": locked_at_iso,
                    "data_sha256": data_sha256,
                    "code": code,
                    "name": asset.name,
                    "side": "SELL",
                    "shares": int(sell_shares),
                    "ref_close": round(px_f, 4),
                    "max_buy_price": None,
                    "premium_at_signal": None if prem is None else round(prem, 5),
                    "target_weight": round(tw, 4),
                    "reason": reason,
                }
            )
        else:
            allow, gate_msg = evaluate_buy_gate(
                code, prem, sub_st, global_data_ok=global_data_ok, nav_age_days=nav_age
            )
            if not allow:
                acct["gate_blocks_count"] = int(acct.get("gate_blocks_count", 0)) + 1
                blocked.append(
                    {
                        "date": signal_date,
                        "code": code,
                        "name": asset.name,
                        "side": "BUY",
                        "target_weight": round(tw, 4),
                        "premium": None if prem is None else round(prem, 5),
                        "reason": gate_msg,
                    }
                )
                continue

            buy_shares = int(diff_val // (px_f * (1.0 + ONE_WAY_EST_COST_RATE) * LOT_SIZE)) * LOT_SIZE
            if buy_shares < LOT_SIZE:
                continue
            seq += 1
            orders.append(
                {
                    "order_id": f"{acct['strategy_id']}-{signal_date}-B{seq:02d}-{code}",
                    "strategy_version": STRATEGY_VERSION,
                    "signal_date": signal_date,
                    "target_exec_date": target_exec_date,
                    "expires_at": expires_at_iso,
                    "locked_at": locked_at_iso,
                    "data_sha256": data_sha256,
                    "code": code,
                    "name": asset.name,
                    "side": "BUY",
                    "shares": int(buy_shares),
                    "ref_close": round(px_f, 4),
                    "max_buy_price": round(px_f * (1.0 + BUY_UPWARD_CHASE_TOLERANCE), 4),
                    "premium_at_signal": None if prem is None else round(prem, 5),
                    "nav_at_lock": None if nav_at_lock is None else round(nav_at_lock, 5),
                    "nav_age_at_lock": None if nav_age is None else float(nav_age),
                    "sub_status_at_lock": sub_st,
                    "target_weight": round(tw, 4),
                    "reason": "新进建仓" if cur_shares == 0 else "目标权重上调增持",
                }
            )

    return orders, blocked
