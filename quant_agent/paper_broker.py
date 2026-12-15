"""V3.5 全自动前瞻模拟盘账本引擎：持有者安全排他锁、交易所日历覆盖门禁、os.replace发布完成凭据(Receipt)强制核验。"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from datetime import date, datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo

import pandas as pd

from .config import STRATEGY_VERSION
from .execution import (
    apply_corporate_actions_for_date,
    create_empty_account,
    execute_orders_at_open,
    mark_to_market,
    plan_next_open_orders,
)
from .factors import FactorContext
from .strategies import STRATEGIES

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

CALENDAR_SUPPORTED_MIN_DATE = "2024-01-01"
CALENDAR_SUPPORTED_MAX_DATE = "2026-12-31"

CN_EXCHANGE_HOLIDAYS: frozenset[str] = frozenset(
    {
        # 2024
        "2024-01-01", "2024-02-09", "2024-02-12", "2024-02-13", "2024-02-14",
        "2024-02-15", "2024-02-16", "2024-04-04", "2024-04-05", "2024-05-01",
        "2024-05-02", "2024-05-03", "2024-06-10", "2024-09-16", "2024-09-17",
        "2024-10-01", "2024-10-02", "2024-10-03", "2024-10-04", "2024-10-07",
        # 2025
        "2025-01-01", "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31",
        "2025-02-03", "2025-02-04", "2025-04-04", "2025-05-01", "2025-05-02",
        "2025-05-05", "2025-06-02", "2025-10-01", "2025-10-02", "2025-10-03",
        "2025-10-06", "2025-10-07", "2025-10-08",
        # 2026
        "2026-01-01", "2026-01-02", "2026-02-16", "2026-02-17", "2026-02-18",
        "2026-02-19", "2026-02-20", "2026-02-23", "2026-04-06", "2026-05-01",
        "2026-05-04", "2026-05-05", "2026-06-19", "2026-09-25", "2026-10-01",
        "2026-10-02", "2026-10-05", "2026-10-06", "2026-10-07",
    }
)


@contextmanager
def _ledger_file_lock(ledger_path: Path):
    """持有者安全排他锁：仅当本进程真正抢占成功时才释放锁，绝不误删其他持有者的锁文件。"""
    lock_path = ledger_path.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    acquired = False
    fd = None
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        acquired = True
        os.write(fd, f"pid={os.getpid()} time={datetime.now(SHANGHAI_TZ).isoformat()}".encode("utf-8"))
        os.close(fd)
        fd = None
        yield
    except FileExistsError as exc:
        raise RuntimeError(f"模拟盘账本正被另一进程写入（锁文件存在: {lock_path}），拒绝并发覆盖") from exc
    finally:
        if fd is not None:
            os.close(fd)
        if acquired and lock_path.exists():
            try:
                lock_path.unlink()
            except OSError:
                pass


def _write_temp_json(path: Path, data: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
        return f.name


def _receipt_path(ledger_path: Path) -> Path:
    return ledger_path.with_suffix(".receipt.json")


def _compute_pending_batch_hash(ledger: dict) -> str:
    """对账本内全部账户的待执行挂单生成确定性 SHA-256 摘要，与发布完成凭据强绑定。"""
    payload = {
        sid: acct.get("pending_orders") or []
        for sid, acct in sorted((ledger.get("accounts") or {}).items())
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def next_exchange_session(signal_date_str: str, extra_holidays: set[str] | frozenset[str] | None = None) -> str | None:
    holidays = CN_EXCHANGE_HOLIDAYS if not extra_holidays else (CN_EXCHANGE_HOLIDAYS | set(extra_holidays))
    d = date.fromisoformat(signal_date_str) + timedelta(days=1)
    while d.weekday() >= 5 or d.isoformat() in holidays:
        d += timedelta(days=1)
    res = d.isoformat()
    if res < CALENDAR_SUPPORTED_MIN_DATE or res > CALENDAR_SUPPORTED_MAX_DATE:
        return None
    return res


def _normalize_shanghai(dt: datetime) -> datetime:
    return dt.replace(tzinfo=SHANGHAI_TZ) if dt.tzinfo is None else dt.astimezone(SHANGHAI_TZ)


def _is_order_valid_for_session(
    order: dict,
    exec_date_str: str,
    publish_receipt: dict | None = None,
    expected_batch_hash: str | None = None,
) -> tuple[bool, str]:
    """
    严格唯一交易所开盘会话 + 发布完成凭据双重校验：
    1) 订单必填字段齐备且 exec_date_str == target_exec_date；
    2) 锁单时间戳 locked_at 严格早于 09:25；
    3) 若提供了 expected_batch_hash（生产/磁盘加载撮合路径），强制要求发布完成凭据 publish_receipt 存在、
       batch_hash 完全匹配且实际落盘完成时间 published_at 严格早于 09:25:00+08:00！
       即使 os.replace 因线程调度在 09:25 后才完成，撮合端也 100% 判废绝不成交！
    """
    sig_date = str(order.get("signal_date") or "").strip()
    target_dt = str(order.get("target_exec_date") or "").strip()
    exp_str = str(order.get("expires_at") or "").strip()
    locked_at = str(order.get("locked_at") or "").strip()

    if not sig_date or not target_dt or not exp_str or not locked_at:
        return False, "订单缺少必要会话绑定字段(signal_date/target_exec_date/expires_at/locked_at)，强制作废"

    if sig_date >= exec_date_str:
        return False, f"信号日({sig_date})不早于执行日({exec_date_str})"

    if exec_date_str != target_dt:
        return False, f"执行日({exec_date_str})与订单唯一绑定目标会话({target_dt})不一致，禁止跨会话顺延"

    try:
        lock_dt = _normalize_shanghai(datetime.fromisoformat(locked_at))
        exp_dt = _normalize_shanghai(datetime.fromisoformat(exp_str))
        exec_cutoff = datetime.fromisoformat(f"{exec_date_str}T09:25:00+08:00")
        hard_cutoff = min(exp_dt, exec_cutoff)
        if lock_dt >= hard_cutoff:
            return False, f"锁单时间({lock_dt.isoformat(timespec='seconds')})未严格早于目标开盘截止点({hard_cutoff.isoformat(timespec='seconds')})"

        if expected_batch_hash is not None:
            if not publish_receipt:
                return False, "缺少与本批挂单绑定的磁盘发布完成凭据(receipt)，无法确认09:25前完成发布，强制作废"
            if publish_receipt.get("pending_batch_sha256") != expected_batch_hash:
                return False, "发布凭据哈希与当前账本挂单不匹配，强制作废"
            pub_str = str(publish_receipt.get("published_at") or "").strip()
            if not pub_str:
                return False, "发布凭据缺少 published_at 完成时间戳，强制作废"
            pub_dt = _normalize_shanghai(datetime.fromisoformat(pub_str))
            if pub_dt >= hard_cutoff:
                return False, f"磁盘原子发布完成时间({pub_dt.isoformat(timespec='seconds')})已跨过09:25截止点({hard_cutoff.isoformat(timespec='seconds')})，强制作废"

        return True, "唯一开盘会话盘前可信发布"
    except Exception as exc:
        return False, f"订单或凭据时间戳解析失败: {exc}"


def update_paper_ledger(
    ledger_path: Path,
    ctx: FactorContext,
    strategy_weights: dict[str, pd.DataFrame],
    now_shanghai: datetime | None = None,
    clock: Callable[[], datetime] | None = None,
    allow_reset_incompatible: bool = False,
) -> dict:
    """
    推进 V3.5 不可篡改前瞻模拟盘账本：
    - os.replace 前读钟复验 09:25 + os.replace 完成后立即读钟签发独立发布凭据 `.receipt.json`；
    - 次日开盘撮合强制校验凭据哈希与 `published_at < 09:25`，彻底闭合 os.replace 本身跨线窗口！
    """
    def _read_now() -> datetime:
        if clock is not None:
            return _normalize_shanghai(clock())
        if now_shanghai is not None:
            return _normalize_shanghai(now_shanghai)
        return datetime.now(SHANGHAI_TZ)

    asof_ts = ctx.dates[-1]
    asof_str = str(asof_ts.date())
    data_sha = ctx.quality.get("data_sha256")
    global_data_ok = bool(ctx.quality.get("trade_gate_ok", False))

    next_session_str = next_exchange_session(asof_str)
    calendar_uncovered = next_session_str is None
    next_expires_dt = None if calendar_uncovered else datetime.fromisoformat(f"{next_session_str}T09:25:00+08:00")
    next_expires_iso = None if next_expires_dt is None else next_expires_dt.isoformat(timespec="seconds")
    rec_path = _receipt_path(ledger_path)

    with _ledger_file_lock(ledger_path):
        now_start = _read_now()
        locked_at_iso = now_start.isoformat(timespec="seconds")
        is_past_next_open = (next_expires_dt is not None) and (now_start >= next_expires_dt)

        existing_receipt: dict | None = None
        existing_batch_hash: str | None = None

        if ledger_path.exists():
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            if ledger.get("version") != "3.5":
                if not allow_reset_incompatible:
                    raise RuntimeError(
                        f"检测到旧版账本 version={ledger.get('version')}，拒绝静默覆盖！请先备份或显式启用重置。"
                    )
                ledger = None
            else:
                existing_batch_hash = _compute_pending_batch_hash(ledger)
                if rec_path.exists():
                    try:
                        existing_receipt = json.loads(rec_path.read_text(encoding="utf-8"))
                    except Exception:
                        existing_receipt = None
        else:
            ledger = None

        if ledger is None:
            ledger = {
                "version": "3.5",
                "strategy_version": STRATEGY_VERSION,
                "inception_date": asof_str,
                "inception_locked_at": locked_at_iso,
                "last_processed_date": None,
                "audit_log": [],
                "accounts": {
                    spec.id: create_empty_account(spec.id, spec.name, asof_str) for spec in STRATEGIES
                },
            }

        last_done = ledger.get("last_processed_date")
        if last_done is not None and last_done >= asof_str:
            return ledger

        if last_done is None:
            todo_dates = [asof_ts]
        else:
            todo_dates = list(ctx.dates[ctx.dates > pd.Timestamp(last_done)])

        if len(todo_dates) > 1:
            ledger["audit_log"].append(
                {
                    "event": "MISSED_SESSION_GAP",
                    "detected_at": locked_at_iso,
                    "last_processed_date": last_done,
                    "skipped_dates": [str(d.date()) for d in todo_dates[:-1]],
                    "note": "检测到跨日漏跑：漏跑中间日仅结算分红拆分与估值，严禁事后补记前瞻新单。",
                }
            )

        if calendar_uncovered:
            ledger["audit_log"].append(
                {
                    "event": "CALENDAR_UNCOVERED_HALT",
                    "detected_at": locked_at_iso,
                    "signal_date": asof_str,
                    "supported_max_date": CALENDAR_SUPPORTED_MAX_DATE,
                    "note": f"目标会话超出已维护交易所日历覆盖范围({CALENDAR_SUPPORTED_MAX_DATE})，强制停发新单。",
                }
            )
        elif is_past_next_open:
            ledger["audit_log"].append(
                {
                    "event": "EXPIRED_AT_GENERATION",
                    "detected_at": locked_at_iso,
                    "signal_date": asof_str,
                    "target_exec_date": next_session_str,
                    "expires_at": next_expires_iso,
                    "note": f"持锁生成前校验：当前时间({locked_at_iso})已晚于目标会话({next_session_str})09:25截止点，本轮不发布过期挂单。",
                }
            )

        for idx_in_todo, t in enumerate(todo_dates):
            t_str = str(t.date())
            is_latest_day = idx_in_todo == len(todo_dates) - 1
            pos_idx = ctx.dates.get_loc(t)
            prev_close_row = ctx.close_raw.iloc[pos_idx - 1] if pos_idx > 0 else None
            open_row = ctx.open_raw.loc[t]
            close_row = ctx.close_raw.loc[t]

            for spec in STRATEGIES:
                acct = ledger["accounts"].setdefault(spec.id, create_empty_account(spec.id, spec.name, t_str))

                split_ratios_today, div_per_share_today = apply_corporate_actions_for_date(
                    acct, t, ctx.corporate_actions, record_log=True
                )

                if acct.get("pending_orders"):
                    valid_orders = []
                    for od in acct["pending_orders"]:
                        ok_lock, lock_msg = _is_order_valid_for_session(
                            od,
                            t_str,
                            publish_receipt=existing_receipt,
                            expected_batch_hash=existing_batch_hash,
                        )
                        if ok_lock:
                            valid_orders.append(od)
                        else:
                            acct["trades"].append(
                                {
                                    "order_id": od.get("order_id"),
                                    "date": t_str,
                                    "code": od["code"],
                                    "name": od["name"],
                                    "side": od["side"],
                                    "status": "EXPIRED_LATE_LOCK",
                                    "shares": 0,
                                    "planned_shares": int(od["shares"]),
                                    "price": None,
                                    "amount": 0.0,
                                    "fee": 0.0,
                                    "reason": lock_msg,
                                }
                            )
                    acct["pending_orders"] = valid_orders
                    execute_orders_at_open(
                        acct=acct,
                        trade_date=t_str,
                        open_raw_row=open_row,
                        prev_close_raw_row=prev_close_row,
                        nav_open_asof_row=ctx.nav_open_asof.loc[t],
                        nav_open_age_row=ctx.nav_open_age_days.loc[t],
                        split_ratios_today=split_ratios_today,
                        div_per_share_today=div_per_share_today,
                        global_data_ok=global_data_ok,
                        record_trades=True,
                    )

                equity, val_status, stale_codes = mark_to_market(acct, close_row, t_str)
                prev_peaks = [h["equity"] for h in acct["nav_history"]] + [acct["initial_capital"], equity]
                peak = max(prev_peaks)
                ret_pct = round(equity / acct["initial_capital"] - 1.0, 5)
                dd_pct = round(equity / peak - 1.0, 5) if peak > 0 else 0.0

                acct["nav_history"].append(
                    {
                        "date": t_str,
                        "equity": equity,
                        "cash": round(acct["cash"], 2),
                        "receivable_dividends": round(sum(float(x["amount"]) for x in acct.get("receivable_dividends", [])), 2),
                        "return_pct": ret_pct,
                        "drawdown_pct": dd_pct,
                        "positions_count": len(acct["positions"]),
                        "valuation_status": val_status,
                        "stale_codes": stale_codes,
                    }
                )

                if is_latest_day and (not calendar_uncovered) and (not is_past_next_open):
                    tw = strategy_weights[spec.id].loc[t]
                    orders, blocked = plan_next_open_orders(
                        acct=acct,
                        signal_date=t_str,
                        target_w=tw,
                        close_raw_row=close_row,
                        premium_row=ctx.premium.loc[t],
                        nav_asof_row=ctx.nav_asof.loc[t],
                        nav_age_row=ctx.nav_age_days.loc[t],
                        sub_status_map=ctx.subscription_status,
                        global_data_ok=global_data_ok,
                        locked_at_iso=locked_at_iso,
                        target_exec_date=next_session_str,
                        expires_at_iso=next_expires_iso,
                        data_sha256=data_sha,
                    )
                    acct["pending_orders"] = orders
                    if blocked:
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
                else:
                    acct["pending_orders"] = []

            ledger["last_processed_date"] = t_str

        # 先写临时文件，在 os.replace 原子发布前一微秒复验；完成后立刻读钟签发独立发布完成凭据 `.receipt.json`
        has_pending = any(len(a.get("pending_orders") or []) > 0 for a in ledger["accounts"].values())
        tmp_path = _write_temp_json(ledger_path, ledger)
        if has_pending and (not calendar_uncovered) and (not is_past_next_open) and next_expires_dt is not None:
            now_before_replace = _read_now()
            if now_before_replace >= next_expires_dt:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                for acct in ledger["accounts"].values():
                    acct["pending_orders"] = []
                ledger["audit_log"].append(
                    {
                        "event": "EXPIRED_BEFORE_COMMIT",
                        "detected_at": now_before_replace.isoformat(timespec="seconds"),
                        "signal_date": asof_str,
                        "target_exec_date": next_session_str,
                        "expires_at": next_expires_iso,
                        "note": f"os.replace 原子发布前实时钟({now_before_replace.isoformat(timespec='seconds')})已跨过09:25截止点，已清空全部待发挂单。",
                    }
                )
                tmp_path = _write_temp_json(ledger_path, ledger)

        os.replace(tmp_path, ledger_path)
        published_at = _read_now()

        # 独立写出与当前账本挂单哈希绑定的发布完成凭据（若 os.replace 本身跨过 09:25，次日撮合端核验 published_at 立即作废！）
        receipt = {
            "version": "3.5",
            "signal_date": asof_str,
            "target_exec_date": next_session_str,
            "expires_at": next_expires_iso,
            "published_at": published_at.isoformat(timespec="seconds"),
            "pending_batch_sha256": _compute_pending_batch_hash(ledger),
        }
        rec_tmp = _write_temp_json(rec_path, receipt)
        os.replace(rec_tmp, rec_path)
        return ledger
