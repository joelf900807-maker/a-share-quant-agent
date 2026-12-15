"""V3.1 收敛三强稳健策略 + 三大公平对照基准（全组合协方差控波 + 正交低相关因子 + 100%精确文案对齐）。"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd

from .config import (
    ASSET_BY_CODE,
    BENCHMARK_CODE,
    BUY_UPWARD_CHASE_TOLERANCE,
    GLOBAL_CODES,
    INITIAL_CAPITAL,
    LOT_SIZE,
    LOW_TICKET_BOND_CODE,
    MAX_SECTOR_WEIGHT,
    MAX_SINGLE_DEFENSE_WEIGHT,
    MAX_SINGLE_OFFENSE_WEIGHT,
    MIN_LISTED_DAYS,
    OFFENSE_CODES,
    RISK_ASSET_CODES,
)
from .execution import evaluate_buy_gate
from .factors import FactorContext


@dataclass(frozen=True)
class StrategySpec:
    id: str
    name: str
    short_name: str
    style: str
    description: str
    is_benchmark: bool = False


STRATEGIES: tuple[StrategySpec, ...] = (
    StrategySpec(
        id="ai_adaptive",
        name="AI 全球控波低频轮动主理人",
        short_name="AI全球轮动",
        style="主动择时 · 协方差控波",
        description="A股25分支+6跨境+债金：融入ERP股债性价比与大盘温度控仓，采用低相关四因子(动量/平稳度/低拥挤/量价)与60日全组合协方差控波，每20日刷新目标(偏离>=2%触发调仓)；严守盘前官方溢价率与7日新鲜度硬闸门。",
    ),
    StrategySpec(
        id="low_vol_all_weather",
        name="低波全天候 · 独立风险平价",
        short_name="低波全天候",
        style="独立全天候 · 控回撤",
        description="独立全天候配置模型（不跟随大盘择时开关）：A股低波红利 + 全球低溢价宽基 + 黄金 + 债券按60日波动率倒数配权，月度再平衡，跌破60日线减仓切债券。",
    ),
    StrategySpec(
        id="value_dca",
        name="核心资产基本面估值定投",
        short_name="估值基本面定投",
        style="基本面PE+ERP",
        description="基于中证官网真实PE历史分位(扩张至3年窗口,满1年出值)与沪深300股债性价比(ERP)月度定投沪深300/红利/红利低波，搭配低溢价标普/恒生与债券底座；高溢价自动停买转债券。",
    ),
    StrategySpec(
        id="benchmark_static_global",
        name="照妖镜基准 · 同资产池静态均衡",
        short_name="静态全球均衡",
        style="同池公平基准",
        description="零择时、零因子：固定25%沪深300 + 15%海外(标普7.5%+恒生7.5%) + 15%黄金 + 44%债券(10年国债20%+城投债24%) + 1%交易缓冲，每20日刷新目标并在单标的偏离总资产>=2%时机械再平衡。",
        is_benchmark=True,
    ),
    StrategySpec(
        id="benchmark_hs300",
        name="对照组 · 被动持有沪深300",
        short_name="被动510300",
        style="纯A股基准",
        description="99%持有510300（沪深300ETF，留1%交易与整手缓冲），含真实整手与现金分红延后到账。",
        is_benchmark=True,
    ),
    StrategySpec(
        id="benchmark_cash",
        name="对照组 · 纯现金空仓",
        short_name="纯现金空仓",
        style="零风险基准",
        description="始终100%现金空仓（收益0%，回撤0%）。",
        is_benchmark=True,
    ),
)

STRATEGY_BY_ID: dict[str, StrategySpec] = {s.id: s for s in STRATEGIES}


def _vol_cap_for_asset(vol_ann: float) -> float:
    if not np.isfinite(vol_ann) or vol_ann <= 0:
        return 0.15
    if vol_ann >= 0.40:
        return 0.12
    if vol_ann >= 0.28:
        return 0.18
    return MAX_SINGLE_OFFENSE_WEIGHT


def _is_buy_allowed_at_t(ctx: FactorContext, t: pd.Timestamp, code: str) -> bool:
    prem = float(ctx.premium.loc[t, code]) if (code in ctx.premium.columns and pd.notna(ctx.premium.loc[t, code])) else None
    nav_age = float(ctx.nav_age_days.loc[t, code]) if (code in ctx.nav_age_days.columns and pd.notna(ctx.nav_age_days.loc[t, code])) else None
    sub_st = ctx.subscription_status.get(code) if t == ctx.dates[-1] else None
    ok, _ = evaluate_buy_gate(code, prem, sub_st, global_data_ok=True, nav_age_days=nav_age)
    return ok


def _portfolio_ann_vol_60d(ctx: FactorContext, t_idx: int, weights_dict: dict[str, float]) -> float:
    """严格按最近 60 个交易日成对完整观测估计样本协方差，并经特征值截断 PSD 半正定投影，杜绝非半正定误差。"""
    active = [(c, w) for c, w in weights_dict.items() if w > 0 and c in ctx.ret_1d.columns]
    if not active or t_idx < 30:
        return 0.0
    cols = [c for c, _ in active]
    w_vec = np.array([w for _, w in active], dtype=float)
    win = ctx.ret_1d.iloc[max(0, t_idx - 59) : t_idx + 1][cols]
    if len(win) < 30:
        return 0.0
    cov = win.cov(min_periods=20).fillna(0.0).to_numpy(dtype=float) * 252.0
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    cov_psd = (eigvecs * eigvals) @ eigvecs.T
    var = float(w_vec @ cov_psd @ w_vec)
    return float(np.sqrt(max(0.0, var)))


def _allocate_defense(ctx: FactorContext, t: pd.Timestamp, remaining: float) -> dict[str, float]:
    if remaining <= 0.02:
        return {}
    alloc: dict[str, float] = {}
    left = remaining

    if "518880" in ctx.close_adj.columns and ctx.listed_age.loc[t, "518880"] >= MIN_LISTED_DAYS:
        c = ctx.close_adj.loc[t, "518880"]
        ma20 = ctx.ma20.loc[t, "518880"]
        r20 = ctx.ret_20d.loc[t, "518880"]
        if pd.notna(c) and pd.notna(ma20) and pd.notna(r20) and (c > ma20) and (r20 > 0.005):
            if _is_buy_allowed_at_t(ctx, t, "518880"):
                w_au = min(left, 0.18)
                if w_au >= 0.04:
                    alloc["518880"] = round(w_au, 4)
                    left -= w_au

    if left <= 0.02:
        return alloc

    has_10y = (
        "511260" in ctx.close_adj.columns
        and pd.notna(ctx.close_adj.loc[t, "511260"])
        and ctx.listed_age.loc[t, "511260"] >= MIN_LISTED_DAYS
        and _is_buy_allowed_at_t(ctx, t, "511260")
    )
    has_low_bond = (
        LOW_TICKET_BOND_CODE in ctx.close_adj.columns
        and pd.notna(ctx.close_adj.loc[t, LOW_TICKET_BOND_CODE])
        and ctx.listed_age.loc[t, LOW_TICKET_BOND_CODE] >= MIN_LISTED_DAYS
        and _is_buy_allowed_at_t(ctx, t, LOW_TICKET_BOND_CODE)
    )

    if has_10y and has_low_bond:
        px_10y = float(ctx.close_raw.loc[t, "511260"])
        lot_weight_10y = (px_10y * LOT_SIZE) / INITIAL_CAPITAL if px_10y > 0 else 0.14
        desired_10y = min(left * 0.45, 0.42)
        lots_10y = int(desired_10y // lot_weight_10y) if lot_weight_10y > 0 else 0
        w_10y = round(lots_10y * lot_weight_10y, 4)
        if w_10y >= lot_weight_10y * 0.99:
            alloc["511260"] = round(min(left, w_10y + 0.005), 4)
            left = max(0.0, left - alloc["511260"])
        if left >= 0.02:
            alloc[LOW_TICKET_BOND_CODE] = round(min(left, MAX_SINGLE_DEFENSE_WEIGHT), 4)
    elif has_low_bond:
        alloc[LOW_TICKET_BOND_CODE] = round(min(left, MAX_SINGLE_DEFENSE_WEIGHT), 4)
    elif has_10y:
        alloc["511260"] = round(min(left, MAX_SINGLE_DEFENSE_WEIGHT), 4)

    return alloc


def _vol_weighted_picks(
    ctx: FactorContext,
    t: pd.Timestamp,
    scores: pd.Series,
    eligible_codes: list[str],
    prev_held: set[str],
    max_picks: int,
    budget: float,
    buffer_rank: int = 8,
) -> dict[str, float]:
    if budget < 0.06 or not eligible_codes:
        return {}

    s = scores.loc[eligible_codes].dropna().sort_values(ascending=False)
    if s.empty:
        return {}

    ranked = list(s.index)
    chosen: list[str] = []

    for code in ranked[:buffer_rank]:
        if code in prev_held and len(chosen) < max_picks:
            sec = ASSET_BY_CODE[code].sector
            if sum(1 for x in chosen if ASSET_BY_CODE[x].sector == sec) < 2:
                chosen.append(code)

    for code in ranked:
        if len(chosen) >= max_picks:
            break
        if code in chosen:
            continue
        sec = ASSET_BY_CODE[code].sector
        if sum(1 for x in chosen if ASSET_BY_CODE[x].sector == sec) >= 2:
            continue
        chosen.append(code)

    if not chosen:
        return {}

    inv_vols = {
        code: 1.0 / max(float(ctx.vol_60d.loc[t, code]) if pd.notna(ctx.vol_60d.loc[t, code]) else 0.25, 0.09)
        for code in chosen
    }
    total_iv = sum(inv_vols.values())
    alloc: dict[str, float] = {}
    sec_sum: dict[str, float] = {}
    for code in chosen:
        v = float(ctx.vol_60d.loc[t, code]) if pd.notna(ctx.vol_60d.loc[t, code]) else 0.25
        raw_w = budget * (inv_vols[code] / total_iv)
        cap_single = _vol_cap_for_asset(v)
        sec = ASSET_BY_CODE[code].sector
        cap_sec = MAX_SECTOR_WEIGHT - sec_sum.get(sec, 0.0)
        w = min(raw_w, cap_single, cap_sec)
        if w >= 0.04:
            alloc[code] = round(w, 4)
            sec_sum[sec] = sec_sum.get(sec, 0.0) + w
    return alloc


def _build_ai_adaptive(
    ctx: FactorContext,
    rebalance_step: int = 20,
    target_port_vol: float = 0.11,
    drop_factor: str | None = None,
) -> pd.DataFrame:
    """
    选手1：AI 全球控波低频轮动主理人（V3.3 低相关四因子 + PSD投影60日终态协方差控波 + 严格同比归一化留一消融）。
    drop_factor: None | "momentum" | "stability" | "anti_crowd" | "volume"
    """
    codes = list(ctx.close_adj.columns)
    off_cols = [c for c in OFFENSE_CODES if c in codes]
    glb_cols = [c for c in GLOBAL_CODES if c in codes]
    risk_cols = off_cols + glb_cols
    weights = pd.DataFrame(0.0, index=ctx.dates, columns=codes)

    def _combine_scores(base_w: dict[str, float]) -> pd.DataFrame:
        factor_dfs = {
            "momentum": ctx.f_momentum,
            "stability": ctx.f_stability,
            "anti_crowd": ctx.f_anti_crowd,
            "volume": ctx.f_volume,
        }
        active_w = {k: v for k, v in base_w.items() if k != drop_factor and v > 0}
        tot = sum(active_w.values())
        # 严格跳过被移除的零权重列，彻底避免 0.0 * NaN = NaN 导致被移除因子的缺失值误杀候选！
        acc: pd.DataFrame | None = None
        for k, v in active_w.items():
            term = (v / tot) * factor_dfs[k]
            acc = term if acc is None else (acc + term)
        return acc if acc is not None else pd.DataFrame(0.0, index=ctx.dates, columns=codes)

    score_offense = _combine_scores({"momentum": 0.42, "stability": 0.23, "anti_crowd": 0.20, "volume": 0.15})
    score_neutral = _combine_scores({"momentum": 0.28, "stability": 0.37, "anti_crowd": 0.23, "volume": 0.12})

    prev_alloc: dict[str, float] = {}
    prev_regime: str | None = None
    last_reb_idx = -999

    for i, t in enumerate(ctx.dates):
        if i < MIN_LISTED_DAYS:
            continue
        reg = str(ctx.macro.loc[t, "regime"])

        held_risk = [c for c in prev_alloc if c in risk_cols]
        stop_triggered = any(
            (
                pd.isna(ctx.ma20.loc[t, c])
                or (
                    ctx.close_adj.loc[t, c] < ctx.ma20.loc[t, c] * 0.965
                    and pd.notna(ctx.ma60.loc[t, c])
                    and ctx.close_adj.loc[t, c] < ctx.ma60.loc[t, c]
                )
            )
            for c in held_risk
        )
        prem_trim_triggered = any(
            (c in ctx.premium.columns and pd.notna(ctx.premium.loc[t, c]) and float(ctx.premium.loc[t, c]) > 0.08)
            for c in prev_alloc
        )
        regime_shift = (prev_regime is not None) and (reg != prev_regime) and ((i - last_reb_idx >= 10) or reg == "defense")
        # 非调仓日亦每日复算现有权重 60 日 PSD 组合波动，一旦波动上行突破目标上限即刻触发降仓再平衡
        vol_breached = bool(prev_alloc) and (_portfolio_ann_vol_60d(ctx, i, prev_alloc) > target_port_vol)
        need_rebalance = (
            (i - last_reb_idx >= rebalance_step)
            or stop_triggered
            or prem_trim_triggered
            or regime_shift
            or vol_breached
            or (not prev_alloc)
        )

        if not need_rebalance:
            for k, v in prev_alloc.items():
                weights.loc[t, k] = v
            continue

        valid_glb = [
            c
            for c in glb_cols
            if ctx.listed_age.loc[t, c] >= MIN_LISTED_DAYS
            and pd.notna(ctx.ma20.loc[t, c])
            and pd.notna(ctx.ma60.loc[t, c])
            and ctx.close_adj.loc[t, c] > ctx.ma20.loc[t, c]
            and ctx.close_adj.loc[t, c] > ctx.ma60.loc[t, c]
            and pd.notna(ctx.ret_20d.loc[t, c])
            and ctx.ret_20d.loc[t, c] > 0.0
            and pd.notna(ctx.bias_20d.loc[t, c])
            and ctx.bias_20d.loc[t, c] <= 0.10
            and (_is_buy_allowed_at_t(ctx, t, c) or (c in prev_alloc and (pd.isna(ctx.premium.loc[t, c]) or float(ctx.premium.loc[t, c]) <= 0.08)))
        ]

        valid_off = [
            c
            for c in off_cols
            if ctx.listed_age.loc[t, c] >= MIN_LISTED_DAYS
            and pd.notna(ctx.ma20.loc[t, c])
            and pd.notna(ctx.ma60.loc[t, c])
            and ctx.close_adj.loc[t, c] > ctx.ma20.loc[t, c]
            and ctx.close_adj.loc[t, c] > ctx.ma60.loc[t, c]
            and pd.notna(ctx.ret_20d.loc[t, c])
            and ctx.ret_20d.loc[t, c] > 0.0
            and pd.notna(ctx.bias_20d.loc[t, c])
            and ctx.bias_20d.loc[t, c] <= 0.09
            and _is_buy_allowed_at_t(ctx, t, c)
        ]

        erp_pct = ctx.macro.loc[t, "hs300_erp_pct_3y"]
        erp_adj = 0.05 if (pd.notna(erp_pct) and float(erp_pct) >= 75.0) else (-0.05 if (pd.notna(erp_pct) and float(erp_pct) <= 25.0) else 0.0)

        if reg == "offense":
            active_score = score_offense.loc[t]
            a_budget = min(0.56, max(0.35, 0.48 + erp_adj))
            g_budget = 0.24
            a_picks, g_picks = 3, 2
        elif reg == "neutral":
            active_score = score_neutral.loc[t]
            a_budget = min(0.38, max(0.20, 0.28 + erp_adj))
            g_budget = 0.24
            a_picks, g_picks = 2, 2
        else:
            active_score = score_neutral.loc[t]
            a_budget = 0.14
            g_budget = 0.26
            a_picks, g_picks = 1, 2

        a_alloc = _vol_weighted_picks(
            ctx, t, active_score, valid_off, set(held_risk), max_picks=a_picks, budget=a_budget, buffer_rank=9
        )
        g_alloc = _vol_weighted_picks(
            ctx, t, active_score, valid_glb, set(held_risk), max_picks=g_picks, budget=g_budget, buffer_rank=4
        )

        for c in list(g_alloc.keys()):
            if not _is_buy_allowed_at_t(ctx, t, c):
                g_alloc[c] = min(g_alloc[c], prev_alloc.get(c, 0.0))
                if g_alloc[c] < 0.04:
                    g_alloc.pop(c, None)

        risk_alloc = {**a_alloc, **g_alloc}
        rem = max(0.0, 0.98 - sum(risk_alloc.values()))
        def_alloc = _allocate_defense(ctx, t, rem)
        merged = {**risk_alloc, **def_alloc}

        # 使用严格60日PSD协方差矩阵核算全组合波动：先缩权益切债券，若终态复算仍超标（含纯防御仓波动飙升）则等比降至现金！
        for _ in range(2):
            port_vol = _portfolio_ann_vol_60d(ctx, i, merged)
            if port_vol <= target_port_vol or not risk_alloc:
                break
            scale = max(0.35, target_port_vol / port_vol)
            risk_alloc = {c: round(w * scale, 4) for c, w in risk_alloc.items() if w * scale >= 0.04}
            rem = max(0.0, 0.98 - sum(risk_alloc.values()))
            def_alloc = _allocate_defense(ctx, t, rem)
            merged = {**risk_alloc, **def_alloc}

        # 终态复核：舍入与剔除小仓位后循环再验真实输出权重波动，防止负协方差下截断削弱对冲导致微幅超限
        for _ in range(3):
            final_vol = _portfolio_ann_vol_60d(ctx, i, merged)
            if final_vol <= target_port_vol or not merged:
                break
            cash_scale = (target_port_vol / final_vol) * 0.995
            merged = {c: math.floor(w * cash_scale * 10000.0) / 10000.0 for c, w in merged.items() if w * cash_scale >= 0.03}
        for _ in range(6):
            post_vol = _portfolio_ann_vol_60d(ctx, i, merged)
            if post_vol <= target_port_vol or not merged:
                break
            exact_scale = (target_port_vol / post_vol) * 0.995
            merged = {c: math.floor(w * exact_scale * 10000.0) / 10000.0 for c, w in merged.items()}
            merged = {c: w for c, w in merged.items() if w > 0.0}
        if merged and _portfolio_ann_vol_60d(ctx, i, merged) > target_port_vol:
            merged = {}

        for k, v in merged.items():
            weights.loc[t, k] = v
        prev_alloc = merged
        prev_regime = reg
        last_reb_idx = i

    return weights


def _build_low_vol_all_weather(ctx: FactorContext, rebalance_step: int = 20) -> pd.DataFrame:
    """选手2：低波全天候 · 独立风险平价（不跟随宏观择时开关，按60日波动率倒数与趋势过滤均衡配置）。"""
    codes = list(ctx.close_adj.columns)
    weights = pd.DataFrame(0.0, index=ctx.dates, columns=codes)

    bucket_cn = [c for c in ("512890", "510880", "510300", "159928") if c in codes]
    bucket_global = [c for c in ("513500", "513100", "513520", "513030", "159920") if c in codes]
    bucket_gold = [c for c in ("518880",) if c in codes]

    prev_alloc: dict[str, float] = {}

    for i, t in enumerate(ctx.dates):
        if i < MIN_LISTED_DAYS:
            continue
        prem_trim = any(
            (c in ctx.premium.columns and pd.notna(ctx.premium.loc[t, c]) and float(ctx.premium.loc[t, c]) > 0.08)
            for c in prev_alloc
        )
        if (i % rebalance_step != 0) and prev_alloc and not prem_trim:
            for k, v in prev_alloc.items():
                weights.loc[t, k] = v
            continue

        def _best_in_bucket(pool: list[str], top_k: int) -> list[tuple[str, float, bool]]:
            res = []
            for c in pool:
                if ctx.listed_age.loc[t, c] < MIN_LISTED_DAYS or pd.isna(ctx.vol_60d.loc[t, c]):
                    continue
                can_hold_or_buy = _is_buy_allowed_at_t(ctx, t, c) or (
                    c in prev_alloc and (pd.isna(ctx.premium.loc[t, c]) or float(ctx.premium.loc[t, c]) <= 0.08)
                )
                if not can_hold_or_buy:
                    continue
                r60 = float(ctx.ret_60d.loc[t, c]) if pd.notna(ctx.ret_60d.loc[t, c]) else 0.0
                v60 = float(ctx.vol_60d.loc[t, c])
                above60 = bool(pd.notna(ctx.ma60.loc[t, c]) and ctx.close_adj.loc[t, c] >= ctx.ma60.loc[t, c])
                res.append((c, r60 / max(v60, 0.05), above60))
            res.sort(key=lambda x: x[1], reverse=True)
            return res[:top_k]

        picks_cn = _best_in_bucket(bucket_cn, 2)
        picks_gl = _best_in_bucket(bucket_global, 2)
        picks_au = _best_in_bucket(bucket_gold, 1)

        alloc: dict[str, float] = {}
        extra_to_bond = 0.0

        def _assign_bucket(picks: list[tuple[str, float, bool]], target_share: float) -> None:
            nonlocal extra_to_bond
            if not picks:
                extra_to_bond += target_share
                return
            ivs = {c: 1.0 / max(float(ctx.vol_60d.loc[t, c]), 0.04) for c, _, _ in picks}
            tot = sum(ivs.values())
            for c, _, above60 in picks:
                w = target_share * (ivs[c] / tot)
                if not above60:
                    extra_to_bond += w * 0.60
                    w *= 0.40
                if not _is_buy_allowed_at_t(ctx, t, c):
                    w = min(w, prev_alloc.get(c, 0.0))
                if w >= 0.03:
                    alloc[c] = round(alloc.get(c, 0.0) + w, 4)

        _assign_bucket(picks_cn, 0.24)
        _assign_bucket(picks_gl, 0.24)
        _assign_bucket(picks_au, 0.16)

        bond_budget = max(0.0, 0.98 - sum(alloc.values()))
        if bond_budget >= 0.03:
            if "511260" in codes and pd.notna(ctx.close_raw.loc[t, "511260"]) and ctx.listed_age.loc[t, "511260"] >= MIN_LISTED_DAYS:
                px_10y = float(ctx.close_raw.loc[t, "511260"])
                lot_w = (px_10y * LOT_SIZE) / INITIAL_CAPITAL if px_10y > 0 else 0.14
                lots = int(min(bond_budget * 0.45, 0.42) // lot_w) if lot_w > 0 else 0
                if lots >= 1:
                    w_10y = round(min(bond_budget, lots * lot_w + 0.005), 4)
                    alloc["511260"] = w_10y
                    bond_budget = max(0.0, bond_budget - w_10y)
            if bond_budget >= 0.02 and LOW_TICKET_BOND_CODE in codes and ctx.listed_age.loc[t, LOW_TICKET_BOND_CODE] >= MIN_LISTED_DAYS:
                alloc[LOW_TICKET_BOND_CODE] = round(min(bond_budget, MAX_SINGLE_DEFENSE_WEIGHT), 4)

        for k, v in alloc.items():
            weights.loc[t, k] = v
        prev_alloc = alloc

    return weights


def _build_value_dca(ctx: FactorContext, rebalance_step: int = 20) -> pd.DataFrame:
    codes = list(ctx.close_adj.columns)
    weights = pd.DataFrame(0.0, index=ctx.dates, columns=codes)
    core_pool = [c for c in ("510300", "510880", "512890", "513500", "159920") if c in codes]
    prev_alloc: dict[str, float] = {}

    for i, t in enumerate(ctx.dates):
        if i < MIN_LISTED_DAYS:
            continue
        prem_trim = any(
            (c in ctx.premium.columns and pd.notna(ctx.premium.loc[t, c]) and float(ctx.premium.loc[t, c]) > 0.08)
            for c in prev_alloc
        )
        if (i % rebalance_step != 0) and prev_alloc and not prem_trim:
            for k, v in prev_alloc.items():
                weights.loc[t, k] = v
            continue

        erp_pct = ctx.macro.loc[t, "hs300_erp_pct_3y"]
        if pd.notna(erp_pct) and float(erp_pct) >= 70.0:
            max_eq_cap = 0.80
        elif pd.notna(erp_pct) and float(erp_pct) <= 30.0:
            max_eq_cap = 0.60
        else:
            max_eq_cap = 0.72

        core_alloc: dict[str, float] = {}
        for c in core_pool:
            if ctx.listed_age.loc[t, c] < MIN_LISTED_DAYS:
                continue
            pe_p = ctx.pe_pct_3y.loc[t, c] if c in ctx.pe_pct_3y.columns else np.nan
            pr_p = ctx.price_pct_252.loc[t, c]
            val_pct = float(pe_p) if pd.notna(pe_p) else (float(pr_p) if pd.notna(pr_p) else 50.0)

            if val_pct <= 25.0:
                w = 0.20
            elif val_pct <= 45.0:
                w = 0.16
            elif val_pct <= 70.0:
                w = 0.12
            elif val_pct <= 88.0:
                w = 0.08
            else:
                w = 0.05

            if not _is_buy_allowed_at_t(ctx, t, c):
                prev_w = prev_alloc.get(c, 0.0)
                prem = ctx.premium.loc[t, c] if c in ctx.premium.columns else np.nan
                if pd.notna(prem) and float(prem) > 0.08:
                    w = 0.0
                else:
                    w = min(w, prev_w)
            if w >= 0.03:
                core_alloc[c] = w

        tot_eq = sum(core_alloc.values())
        if tot_eq > max_eq_cap and tot_eq > 0:
            scale = max_eq_cap / tot_eq
            core_alloc = {c: round(w * scale, 4) for c, w in core_alloc.items()}

        rem = max(0.0, 0.98 - sum(core_alloc.values()))
        def_alloc = _allocate_defense(ctx, t, rem)
        merged = {**core_alloc, **def_alloc}
        for k, v in merged.items():
            weights.loc[t, k] = v
        prev_alloc = merged

    return weights


def _build_static_global_benchmark(ctx: FactorContext, rebalance_step: int = 20) -> pd.DataFrame:
    """
    照妖镜基准：同资产池静态均衡（代码与文案小数点级 100% 一致）：
    25% 沪深300(510300) + 15% 海外(513500 7.5% + 159920 7.5%) + 15% 黄金(518880) + 44% 债券(511260 20% + 511220 24%) + 1% 缓冲。
    """
    codes = list(ctx.close_adj.columns)
    weights = pd.DataFrame(0.0, index=ctx.dates, columns=codes)
    static_target = {
        "510300": 0.25,
        "513500": 0.075,
        "159920": 0.075,
        "518880": 0.15,
        "511260": 0.20,
        LOW_TICKET_BOND_CODE: 0.24,
    }
    prev_alloc: dict[str, float] = {}
    for i, t in enumerate(ctx.dates):
        if i < MIN_LISTED_DAYS:
            continue
        if (i % rebalance_step != 0) and prev_alloc:
            for k, v in prev_alloc.items():
                weights.loc[t, k] = v
            continue
        alloc = {
            c: w
            for c, w in static_target.items()
            if c in codes and pd.notna(ctx.close_raw.loc[t, c]) and ctx.listed_age.loc[t, c] >= MIN_LISTED_DAYS
        }
        for k, v in alloc.items():
            weights.loc[t, k] = v
        prev_alloc = alloc
    return weights


def generate_all_strategy_weights(ctx: FactorContext) -> dict[str, pd.DataFrame]:
    codes = list(ctx.close_adj.columns)
    hs300_w = pd.DataFrame(0.0, index=ctx.dates, columns=codes)
    hs300_w[BENCHMARK_CODE] = 0.99
    cash_w = pd.DataFrame(0.0, index=ctx.dates, columns=codes)

    return {
        "ai_adaptive": _build_ai_adaptive(ctx),
        "low_vol_all_weather": _build_low_vol_all_weather(ctx),
        "value_dca": _build_value_dca(ctx),
        "benchmark_static_global": _build_static_global_benchmark(ctx),
        "benchmark_hs300": hs300_w,
        "benchmark_cash": cash_w,
    }


def build_decision_cards(
    ctx: FactorContext,
    strategy_id: str,
    target_weights: pd.Series,
    prev_weights: pd.Series | None = None,
    dt: pd.Timestamp | None = None,
) -> dict:
    """生成 100% 与代码逻辑一致的决策证据卡（杜绝“无条件卖出/硬止损”等夸大词）。"""
    t = ctx.dates[-1] if dt is None else dt
    m = ctx.macro.loc[t]
    reg = str(m["regime"])
    reg_label = {"offense": "进攻期（偏强）", "neutral": "震荡期（结构为主）", "defense": "防守期（风控优先）"}[reg]

    tw = target_weights[target_weights > 0.005].sort_values(ascending=False)
    pw = pd.Series(0.0, index=target_weights.index) if prev_weights is None else prev_weights

    offense_sum = float(sum(v for k, v in tw.items() if ASSET_BY_CODE[k].role == "offense"))
    global_sum = float(sum(v for k, v in tw.items() if ASSET_BY_CODE[k].role == "global"))
    defense_sum = float(sum(v for k, v in tw.items() if ASSET_BY_CODE[k].role == "defense"))
    cash_sum = max(0.0, 1.0 - offense_sum - global_sum - defense_sum)

    cards = []
    for code, w in tw.items():
        asset = ASSET_BY_CODE[code]
        raw_c = float(ctx.close_raw.loc[t, code])
        r20 = float(ctx.ret_20d.loc[t, code]) if pd.notna(ctx.ret_20d.loc[t, code]) else 0.0
        vol60 = float(ctx.vol_60d.loc[t, code]) if pd.notna(ctx.vol_60d.loc[t, code]) else 0.15
        bias20 = float(ctx.bias_20d.loc[t, code]) if pd.notna(ctx.bias_20d.loc[t, code]) else 0.0
        prem = float(ctx.premium.loc[t, code]) if (code in ctx.premium.columns and pd.notna(ctx.premium.loc[t, code])) else None
        nav_age = float(ctx.nav_age_days.loc[t, code]) if (code in ctx.nav_age_days.columns and pd.notna(ctx.nav_age_days.loc[t, code])) else None
        sub_st = ctx.subscription_status.get(code)
        gate_ok, gate_msg = evaluate_buy_gate(
            code, prem, sub_st, global_data_ok=ctx.quality.get("trade_gate_ok", False), nav_age_days=nav_age
        )

        pe_v = float(ctx.pe_val.loc[t, code]) if pd.notna(ctx.pe_val.loc[t, code]) else None
        pe_p = float(ctx.pe_pct_3y.loc[t, code]) if pd.notna(ctx.pe_pct_3y.loc[t, code]) else None
        fm = float(ctx.f_momentum.loc[t, code]) if pd.notna(ctx.f_momentum.loc[t, code]) else 50.0
        fs = float(ctx.f_stability.loc[t, code]) if pd.notna(ctx.f_stability.loc[t, code]) else 50.0
        fac = float(ctx.f_anti_crowd.loc[t, code]) if pd.notna(ctx.f_anti_crowd.loc[t, code]) else 50.0

        prev_w = float(pw.get(code, 0.0))
        if prev_w < 0.005:
            action = "新进建仓"
        elif abs(w - prev_w) >= 0.04:
            action = "调仓增持" if w > prev_w else "调仓减持"
        else:
            action = "继续持有"

        vol_tag = "高波限仓" if vol60 >= 0.35 else ("中波适度" if vol60 >= 0.22 else "低波稳健")
        est_shares = int((INITIAL_CAPITAL * w) // (raw_c * LOT_SIZE)) * LOT_SIZE
        est_amount = round(est_shares * raw_c, 0)
        max_buy_px = round(raw_c * (1.0 + BUY_UPWARD_CHASE_TOLERANCE), 4)

        prem_txt = f"官方净值溢价 {prem*100:+.2f}%" if prem is not None else "官方净值待更新"
        pe_txt = f" | 中证PE {pe_v:.1f}（历史分位 {pe_p:.0f}%）" if (pe_v is not None and pe_p is not None) else ""

        if asset.role == "defense":
            reason = f"债券/避险压舱石（{asset.settlement}）：近20日 {r20*100:+.2f}%、60日年化波动 {vol60*100:.1f}%，{prem_txt}；1手约 ¥{raw_c*100:,.0f}。"
            counter = "最强反证：股市单边走强时会跑输权益；若利率上行或金价回撤，债券/黄金同样存在短期波动。"
            discipline = "日频收盘复核：按月度再平衡或权益转强时调出，不设盘中实时止损。"
        elif asset.role == "global":
            reason = f"场内跨境分散（{asset.settlement}，信号与开盘双重溢价闸门校验）：近20日 {r20*100:+.2f}%、波动 {vol60*100:.1f}%、{prem_txt}。"
            counter = "最强反证：受海外市场与人民币汇率双重波动影响；若后续溢价率飙升超过 +8%，系统将在收盘触发高溢价兑现卖出。"
            discipline = f"次日开盘防追高上限 ¥{max_buy_px:.3f}（+3.5%，且按开盘实价二次复验溢价<=2.5%）；若收盘跌破60日线且低于20日线3.5%，次日开盘按实价委托卖出（不设向下价格带，仅跌停一字板或停牌无法成交）。"
        else:
            reason = f"【{asset.sector}】（{asset.settlement}）：近20日 {r20*100:+.2f}%、波动 {vol60*100:.1f}%、平稳度 {fs:.0f}、{prem_txt}{pe_txt}。"
            counter = (
                f"最强反证：{'高于20日线 ' + f'{bias20*100:.1f}% 存在短线回踩风险；' if bias20 > 0.05 else ''}"
                f"本策略为日频收盘调仓，盘中突发暴跌不会盘中实时止损，须承受当日波动并于次日开盘按实价委托离场。"
            )
            discipline = f"次日开盘防追高上限 ¥{max_buy_px:.3f}（+3.5%）；若收盘跌破60日线且低于20日线3.5%，次日开盘按实价委托卖出（不设向下价格带，仅跌停一字板或停牌无法成交）。"

        cards.append(
            {
                "code": code,
                "name": asset.name,
                "sector": asset.sector,
                "role": asset.role,
                "settlement": asset.settlement,
                "vol_tag": vol_tag,
                "vol_60d": round(vol60, 4),
                "action": action,
                "target_weight": round(float(w), 4),
                "prev_weight": round(prev_w, 4),
                "est_shares_100k": est_shares,
                "est_amount_100k": est_amount,
                "last_close": round(raw_c, 4),
                "max_buy_price": max_buy_px,
                "premium_pct": None if prem is None else round(prem, 5),
                "pe": None if pe_v is None else round(pe_v, 2),
                "pe_pct_3y": None if pe_p is None else round(pe_p, 1),
                "buy_gate_ok": gate_ok,
                "buy_gate_msg": gate_msg,
                "factors": {
                    "momentum": round(fm, 1),
                    "stability": round(fs, 1),
                    "anti_crowd": round(fac, 1),
                },
                "reason": reason,
                "counter_evidence": counter,
                "discipline": discipline,
            }
        )

    blocked_snapshot = []
    for c in GLOBAL_CODES:
        if c not in ctx.premium.columns:
            continue
        p = ctx.premium.loc[t, c]
        prem_f = float(p) if pd.notna(p) else None
        nav_age = float(ctx.nav_age_days.loc[t, c]) if (c in ctx.nav_age_days.columns and pd.notna(ctx.nav_age_days.loc[t, c])) else None
        ok, msg = evaluate_buy_gate(c, prem_f, ctx.subscription_status.get(c), global_data_ok=True, nav_age_days=nav_age)
        if not ok:
            blocked_snapshot.append(
                {
                    "code": c,
                    "name": ASSET_BY_CODE[c].name,
                    "premium_pct": None if prem_f is None else round(prem_f, 5),
                    "sgzt": (ctx.subscription_status.get(c) or {}).get("sgzt"),
                    "reason": msg,
                }
            )

    risk_total = offense_sum + global_sum
    if risk_total >= 0.55:
        headline = f"多元均衡配置：A股 {offense_sum*100:.0f}% + 低溢价跨境 {global_sum*100:.0f}% + 债金 {defense_sum*100:.0f}% + 现金 {cash_sum*100:.0f}%"
    elif risk_total >= 0.25:
        headline = f"稳健攻守平衡：A股 {offense_sum*100:.0f}% + 跨境 {global_sum*100:.0f}% + 债金 {defense_sum*100:.0f}% + 现金 {cash_sum*100:.0f}%"
    else:
        headline = f"防御债券主导：债金 {defense_sum*100:.0f}% + 少量权益 {risk_total*100:.0f}% + 现金 {cash_sum*100:.0f}%"

    return {
        "strategy_id": strategy_id,
        "strategy_name": STRATEGY_BY_ID[strategy_id].name,
        "asof": str(t.date()),
        "regime": reg,
        "regime_label": reg_label,
        "macro_score": round(float(m["macro_score"]), 1),
        "headline": headline,
        "allocation_summary": {
            "offense": round(offense_sum, 4),
            "global": round(global_sum, 4),
            "defense": round(defense_sum, 4),
            "cash": round(cash_sum, 4),
        },
        "cards": cards,
        "blocked_high_premium_today": blocked_snapshot,
    }
