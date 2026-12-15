"""V3.1 宏观大盘温度计 + 真实PE/ERP基本面 + 严控新鲜度点时溢价率 + 正交低相关多因子引擎。"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .config import (
    ASSET_BY_CODE,
    BENCHMARK_CODE,
    DEFENSE_CODES,
    MIN_LISTED_DAYS,
    OFFENSE_CODES,
    RISK_ASSET_CODES,
    UNIVERSE,
)
from .data_loader import CorporateAction, MarketBundle
from .execution import evaluate_buy_gate


@dataclass
class FactorContext:
    dates: pd.DatetimeIndex
    close_adj: pd.DataFrame
    open_adj: pd.DataFrame
    close_raw: pd.DataFrame
    open_raw: pd.DataFrame
    volume: pd.DataFrame
    listed_age: pd.DataFrame
    premium: pd.DataFrame            # T日收盘盘后可得的官方净值溢价率（绝不置空极端正溢价）
    nav_asof: pd.DataFrame           # T日收盘盘后可得的官方单位净值（A股<=T-1日；跨境QDII<=T-2自然日）
    nav_age_days: pd.DataFrame       # 收盘时点官方净值滞后自然日数
    nav_open_asof: pd.DataFrame      # T日09:25开盘前确定已发布的官方单位净值（绝无盘后披露前瞻）
    nav_open_age_days: pd.DataFrame  # T日09:25开盘前官方净值滞后自然日数
    pe_val: pd.DataFrame
    pe_pct_3y: pd.DataFrame          # 扩张至3年(756日, min_periods=250)的历史PE分位
    ret_1d: pd.DataFrame
    ret_5d: pd.DataFrame
    ret_20d: pd.DataFrame
    ret_60d: pd.DataFrame
    ma10: pd.DataFrame
    ma20: pd.DataFrame
    ma60: pd.DataFrame
    vol_20d: pd.DataFrame
    vol_60d: pd.DataFrame
    drawdown_60d: pd.DataFrame
    bias_20d: pd.DataFrame
    price_pct_252: pd.DataFrame
    # 正交去共线性横截面因子 (0-100)
    f_momentum: pd.DataFrame         # 趋势动量
    f_stability: pd.DataFrame        # 低波与回撤平滑度（与动量正交，替代原高相关 quality）
    f_anti_crowd: pd.DataFrame       # 防追高/低拥挤
    f_volume: pd.DataFrame           # 量价确认
    macro: pd.DataFrame
    corporate_actions: dict[str, list[CorporateAction]]
    subscription_status: dict[str, dict]
    quality: dict
    factor_diagnostics: dict


def rolling_past_percentile(s: pd.Series, window: int = 252, min_periods: int = 120) -> pd.Series:
    """严格仅使用过去 window 个交易日（不含当日）计算当日的经验百分位 0-100。"""
    vals = s.to_numpy(dtype=float)
    out = np.full(len(vals), np.nan, dtype=float)
    for i in range(min_periods, len(vals)):
        cur = vals[i]
        if not np.isfinite(cur):
            continue
        hist = vals[max(0, i - window) : i]
        hist = hist[np.isfinite(hist)]
        if len(hist) < min_periods:
            continue
        out[i] = 100.0 * ((hist < cur).sum() + 0.5 * (hist == cur).sum()) / len(hist)
    return pd.Series(out, index=s.index)


def _cross_rank_pct(df: pd.DataFrame, valid_mask: pd.DataFrame) -> pd.DataFrame:
    masked = df.where(valid_mask)
    return masked.rank(axis=1, pct=True, method="average") * 100.0


def _build_point_in_time_premium(
    dates: pd.DatetimeIndex,
    close_raw: pd.DataFrame,
    bundle: MarketBundle,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    严格按基金法披露时点对齐官方单位净值与新鲜度（彻底防重复除权与盘后泄露）：
    - 国内 ETF（A股/债券/黄金）：估值日 D 的净值于 D 日晚间披露，T 日 09:25 开盘前 100% 可得 <= 前1个交易日净值；
    - 跨境 QDII ETF：招募说明书允许在 T+2 个工作日内披露，因此在历史回测中保守取 <= 前3个交易日（滞后3个交易日，确保跨周末/T+2盘后披露也不泄露给 09:25 撮合）；
      前瞻模拟盘开盘撮合则进一步直接使用前一日锁单时冻结落盘的真实盘前快照 nav_at_lock；
    - 防重复除权：拆股时区分“净值换口径日 nav_event_date”与“场内除权日 act.date”，仅对严格早于 nav_event_date 的旧口径净值除以 split_ratio，绝不把已换口径的净值二次除权！
    """
    codes = list(close_raw.columns)
    nav_asof_df = pd.DataFrame(np.nan, index=dates, columns=codes)
    nav_age_df = pd.DataFrame(np.nan, index=dates, columns=codes)
    nav_open_asof_df = pd.DataFrame(np.nan, index=dates, columns=codes)
    nav_open_age_df = pd.DataFrame(np.nan, index=dates, columns=codes)
    prem_df = pd.DataFrame(np.nan, index=dates, columns=codes)

    date_s = pd.Series(dates, index=dates)
    prev_1_td = date_s.shift(1)
    prev_2_td = date_s.shift(2)
    prev_3_td = date_s.shift(3)

    for code in codes:
        nd = bundle.etf_nav.get(code)
        if nd is None or nd.empty or "nav" not in nd.columns:
            continue
        asset = ASSET_BY_CODE[code]
        nav_clean = nd[["nav"]].dropna().sort_index().reset_index()
        nav_clean.columns = ["nav_date", "nav"]

        # 1) 盘后锁单时点可得净值：国内 <= 前1交易日；跨境QDII按T+2工作日披露法规保守取 <= 前2交易日（周一收盘绝不拿周二才披露的周五净值）
        close_cut_series = prev_2_td if asset.role == "global" else prev_1_td
        valid_close_df = pd.DataFrame({"date": dates, "cutoff": close_cut_series.values}).dropna(subset=["cutoff"])
        if not valid_close_df.empty:
            merged_close = pd.merge_asof(
                valid_close_df,
                nav_clean,
                left_on="cutoff",
                right_on="nav_date",
                direction="backward",
                allow_exact_matches=True,
                tolerance=pd.Timedelta(days=15),
            ).set_index("date").reindex(dates)
        else:
            merged_close = pd.DataFrame({"nav_date": pd.NaT, "nav": np.nan}, index=dates)

        # 2) T 日 09:25 开盘前 100% 确定已披露的保守净值（国内 <= 前1交易日；跨境QDII <= 前3交易日以覆盖T+2工作日披露期）
        open_cut_series = prev_3_td if asset.role == "global" else prev_1_td
        valid_open_df = pd.DataFrame({"date": dates, "cutoff": open_cut_series.values}).dropna(subset=["cutoff"])
        if not valid_open_df.empty:
            merged_open = pd.merge_asof(
                valid_open_df,
                nav_clean,
                left_on="cutoff",
                right_on="nav_date",
                direction="backward",
                allow_exact_matches=True,
                tolerance=pd.Timedelta(days=15),
            ).set_index("date").reindex(dates)
        else:
            merged_open = pd.DataFrame({"nav_date": pd.NaT, "nav": np.nan}, index=dates)

        def _adjust_for_corporate_actions(nav_s: pd.Series, nav_dt_s: pd.Series) -> pd.Series:
            out = nav_s.copy()
            for act in bundle.corporate_actions.get(code, []):
                # 关键：用净值换口径日 nav_event_date 区分净值本身是否已处于新口径，绝不对已换口径净值二次除权！
                nav_switch_dt = pd.Timestamp(act.nav_event_date) if act.nav_event_date else act.date
                if act.kind == "SPLIT":
                    affected = (dates >= act.date) & (nav_dt_s.notna()) & (nav_dt_s < nav_switch_dt)
                    out = out.mask(affected, out / act.value)
                elif act.kind == "DIVIDEND":
                    affected = (dates >= act.date) & (nav_dt_s.notna()) & (nav_dt_s < nav_switch_dt)
                    out = out.mask(affected, (out - act.value).clip(lower=1e-4))
            return out

        nav_close_s = _adjust_for_corporate_actions(merged_close["nav"], merged_close["nav_date"])
        age_close_s = (date_s - merged_close["nav_date"]).dt.days.astype(float)

        nav_open_s = _adjust_for_corporate_actions(merged_open["nav"], merged_open["nav_date"])
        age_open_s = (date_s - merged_open["nav_date"]).dt.days.astype(float)

        nav_asof_df[code] = nav_close_s
        nav_age_df[code] = age_close_s
        nav_open_asof_df[code] = nav_open_s
        nav_open_age_df[code] = age_open_s

        raw_c = close_raw[code]
        prem_df[code] = (raw_c / nav_close_s - 1.0).where((raw_c > 0) & (nav_close_s > 0))

    return nav_asof_df, nav_age_df, nav_open_asof_df, nav_open_age_df, prem_df


def build_factor_context(bundle: MarketBundle) -> FactorContext:
    hs300 = bundle.indices["hs300"].sort_index()
    dates = hs300.index
    codes = [a.code for a in UNIVERSE if a.code in bundle.etf_adj]

    close_adj = pd.DataFrame({c: bundle.etf_adj[c]["close"].reindex(dates) for c in codes}, index=dates)
    open_adj = pd.DataFrame({c: bundle.etf_adj[c]["open"].reindex(dates) for c in codes}, index=dates)
    close_raw = pd.DataFrame({c: bundle.etf_raw[c]["close"].reindex(dates) for c in codes}, index=dates)
    open_raw = pd.DataFrame({c: bundle.etf_raw[c]["open"].reindex(dates) for c in codes}, index=dates)
    volume = pd.DataFrame({c: bundle.etf_raw[c]["volume"].reindex(dates) for c in codes}, index=dates)

    listed_age = close_adj.notna().cumsum()
    eligible = close_adj.notna() & (listed_age >= MIN_LISTED_DAYS)

    nav_asof, nav_age_days, nav_open_asof, nav_open_age_days, premium = _build_point_in_time_premium(dates, close_raw, bundle)

    # 基本面估值：中证官方 PE-TTM，扩张至3年(756日，min_periods=250确保至少满1完整年才给估值分位)
    pe_val = pd.DataFrame(np.nan, index=dates, columns=codes)
    pe_pct_3y = pd.DataFrame(np.nan, index=dates, columns=codes)
    for code in codes:
        csi_code = ASSET_BY_CODE[code].csi_index
        if csi_code and csi_code in bundle.csi_pe and not bundle.csi_pe[csi_code].empty:
            s_pe = bundle.csi_pe[csi_code].reindex(dates).ffill(limit=5)
            pe_val[code] = s_pe
            pe_pct_3y[code] = rolling_past_percentile(s_pe, window=756, min_periods=250)

    ret_1d = close_adj.pct_change(1, fill_method=None)
    ret_5d = close_adj.pct_change(5, fill_method=None)
    ret_20d = close_adj.pct_change(20, fill_method=None)
    ret_60d = close_adj.pct_change(60, fill_method=None)
    ma10 = close_adj.rolling(10, min_periods=10).mean()
    ma20 = close_adj.rolling(20, min_periods=20).mean()
    ma60 = close_adj.rolling(60, min_periods=60).mean()
    vol_20d = ret_1d.rolling(20, min_periods=15).std() * np.sqrt(252.0)
    vol_60d = ret_1d.rolling(60, min_periods=30).std() * np.sqrt(252.0)
    rolling_max_60 = close_adj.rolling(60, min_periods=20).max()
    drawdown_60d = close_adj / rolling_max_60 - 1.0
    bias_20d = close_adj / ma20 - 1.0
    price_pct_252 = pd.DataFrame(
        {c: rolling_past_percentile(close_adj[c], window=252, min_periods=120) for c in codes},
        index=dates,
    )

    # 4大低相关正交横截面因子（剔除原与动量0.86共线的quality，改用纯波动率与回撤平稳度 f_stability）
    raw_mom = 0.55 * ret_20d + 0.45 * ret_60d
    raw_stability = -(vol_60d.clip(lower=0.05)) + 0.50 * drawdown_60d
    vol_ratio_5 = volume.rolling(5, min_periods=5).mean() / volume.rolling(60, min_periods=20).mean().clip(lower=1.0)
    overheat_penalty = (bias_20d - 0.04).clip(lower=0.0) * 10.0 + (vol_ratio_5 - 1.8).clip(lower=0.0) * 0.4
    raw_anti_crowd = -overheat_penalty - ret_5d.clip(lower=0.05) * 3.0
    up_vol = volume.where(ret_1d > 0, 0.0).rolling(10, min_periods=5).mean()
    dn_vol = volume.where(ret_1d < 0, 0.0).rolling(10, min_periods=5).mean()
    raw_vol_confirm = np.log((up_vol + 1.0) / (dn_vol + 1.0))

    off_cols = [c for c in OFFENSE_CODES if c in close_adj.columns]
    risk_cols = [c for c in RISK_ASSET_CODES if c in close_adj.columns]
    def_cols = [c for c in DEFENSE_CODES if c in close_adj.columns]
    off_mask = eligible[off_cols]
    risk_mask = eligible[risk_cols]

    f_momentum = pd.DataFrame(np.nan, index=dates, columns=codes)
    f_stability = pd.DataFrame(np.nan, index=dates, columns=codes)
    f_anti_crowd = pd.DataFrame(np.nan, index=dates, columns=codes)
    f_volume = pd.DataFrame(np.nan, index=dates, columns=codes)

    f_momentum[risk_cols] = _cross_rank_pct(raw_mom[risk_cols], risk_mask)
    f_stability[risk_cols] = _cross_rank_pct(raw_stability[risk_cols], risk_mask)
    f_anti_crowd[risk_cols] = _cross_rank_pct(raw_anti_crowd[risk_cols], risk_mask)
    f_volume[risk_cols] = _cross_rank_pct(raw_vol_confirm[risk_cols], risk_mask)

    if def_cols:
        def_mask = eligible[def_cols]
        f_momentum[def_cols] = _cross_rank_pct(raw_mom[def_cols], def_mask)
        f_stability[def_cols] = _cross_rank_pct(raw_stability[def_cols], def_mask)
        f_anti_crowd[def_cols] = _cross_rank_pct(raw_anti_crowd[def_cols], def_mask)
        f_volume[def_cols] = _cross_rank_pct(raw_vol_confirm[def_cols], def_mask)

    factor_map = {
        "momentum": f_momentum[risk_cols],
        "stability": f_stability[risk_cols],
        "anti_crowd": f_anti_crowd[risk_cols],
        "volume": f_volume[risk_cols],
    }
    corr_summary: dict[str, float] = {}
    keys = list(factor_map.keys())
    sample_dates = dates[-252::5] if len(dates) >= 252 else dates[::5]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            corrs = []
            for dt in sample_dates:
                both = pd.concat([factor_map[k1].loc[dt], factor_map[k2].loc[dt]], axis=1).dropna()
                if len(both) >= 8:
                    corrs.append(float(both.iloc[:, 0].corr(both.iloc[:, 1])))
            corr_summary[f"{k1}_vs_{k2}"] = round(float(np.mean(corrs)), 3) if corrs else 0.0

    # --- 宏观大盘温度计 + 真实基本面股债性价比 (ERP) ---
    hs_c = hs300["close"]
    hs_r1 = hs_c.pct_change(1, fill_method=None)
    hs_r20 = hs_c.pct_change(20, fill_method=None)
    hs_ma20 = hs_c.rolling(20, min_periods=20).mean()
    hs_ma60 = hs_c.rolling(60, min_periods=60).mean()
    hs_dd60 = hs_c / hs_c.rolling(60, min_periods=20).max() - 1.0
    hs_vol20 = hs_r1.rolling(20, min_periods=15).std()

    macro_trend = (
        (hs_c > hs_ma20).astype(float) * 45.0
        + (hs_c > hs_ma60).astype(float) * 35.0
        + ((hs_ma20 / hs_ma20.shift(5) - 1.0) > 0).astype(float) * 20.0
    )
    off_above_ma20 = (close_adj[off_cols] > ma20[off_cols]).where(off_mask)
    macro_breadth = off_above_ma20.mean(axis=1) * 100.0
    macro_sentiment = 0.50 * rolling_past_percentile(hs_r20) + 0.50 * rolling_past_percentile(hs_dd60)

    vol_med = hs300["volume"].rolling(20, min_periods=15).median().clip(lower=1.0)
    dn_pressure = (hs300["volume"] / vol_med).where(hs_r1 < 0, 0.0).rolling(10, min_periods=5).mean()
    macro_pressure = 0.60 * rolling_past_percentile(-hs_vol20) + 0.40 * rolling_past_percentile(-dn_pressure)

    vix_pct = rolling_past_percentile(bundle.vix).rename("vix_pct").rename_axis("us_date").reset_index()
    vix_aligned = pd.merge_asof(
        pd.DataFrame({"date": dates}),
        vix_pct.sort_values("us_date"),
        left_on="date",
        right_on="us_date",
        direction="backward",
        allow_exact_matches=False,
        tolerance=pd.Timedelta(days=7),
    ).set_index("date")
    vix_safe = 100.0 - vix_aligned["vix_pct"].fillna(50.0)

    hs300_pe = pe_val[BENCHMARK_CODE] if BENCHMARK_CODE in pe_val.columns else pd.Series(np.nan, index=dates)
    hs300_pe_pct = pe_pct_3y[BENCHMARK_CODE] if BENCHMARK_CODE in pe_pct_3y.columns else pd.Series(np.nan, index=dates)
    cn10y = bundle.cn10y_yield.reindex(dates).ffill(limit=10) if not bundle.cn10y_yield.empty else pd.Series(np.nan, index=dates)
    erp = (100.0 / hs300_pe.replace(0.0, np.nan)) - cn10y
    erp_pct_3y = rolling_past_percentile(erp, window=756, min_periods=250)

    if "511260" in ret_20d.columns:
        eq_bond_pct = rolling_past_percentile(ret_20d[BENCHMARK_CODE] - ret_20d["511260"]).fillna(50.0)
    else:
        eq_bond_pct = pd.Series(50.0, index=dates)
    macro_risk_appetite = 0.40 * vix_safe + 0.35 * eq_bond_pct + 0.25 * erp_pct_3y.fillna(50.0)

    macro_score = (
        0.25 * macro_trend
        + 0.25 * macro_breadth.fillna(50.0)
        + 0.20 * macro_sentiment.fillna(50.0)
        + 0.15 * macro_pressure.fillna(50.0)
        + 0.15 * macro_risk_appetite.fillna(50.0)
    )

    regime = pd.Series("neutral", index=dates)
    offense_cap = pd.Series(0.55, index=dates)
    is_offense = (macro_score >= 58.0) & (hs_c >= hs_ma20) & (macro_breadth >= 48.0)
    is_defense = (macro_score < 38.0) | ((hs_c < hs_ma20) & (hs_c < hs_ma60) & (macro_breadth < 32.0))
    regime = regime.mask(is_offense, "offense").mask(is_defense, "defense")
    offense_cap = offense_cap.mask(is_offense, 0.85).mask(is_defense, 0.20)

    macro = pd.DataFrame(
        {
            "hs300_close": hs_c,
            "hs300_ret_1d": hs_r1,
            "hs300_ret_20d": hs_r20,
            "hs300_above_ma20": hs_c >= hs_ma20,
            "hs300_above_ma60": hs_c >= hs_ma60,
            "hs300_pe": hs300_pe,
            "hs300_pe_pct_3y": hs300_pe_pct,
            "cn10y_yield": cn10y,
            "hs300_erp": erp,
            "hs300_erp_pct_3y": erp_pct_3y,
            "macro_trend": macro_trend,
            "macro_breadth": macro_breadth,
            "macro_sentiment": macro_sentiment,
            "macro_pressure": macro_pressure,
            "macro_risk_appetite": macro_risk_appetite,
            "vix_percentile": vix_aligned["vix_pct"],
            "vix_us_date": vix_aligned["us_date"],
            "macro_score": macro_score,
            "regime": regime,
            "offense_cap": offense_cap,
        },
        index=dates,
    )

    return FactorContext(
        dates=dates,
        close_adj=close_adj,
        open_adj=open_adj,
        close_raw=close_raw,
        open_raw=open_raw,
        volume=volume,
        listed_age=listed_age,
        premium=premium,
        nav_asof=nav_asof,
        nav_age_days=nav_age_days,
        nav_open_asof=nav_open_asof,
        nav_open_age_days=nav_open_age_days,
        pe_val=pe_val,
        pe_pct_3y=pe_pct_3y,
        ret_1d=ret_1d,
        ret_5d=ret_5d,
        ret_20d=ret_20d,
        ret_60d=ret_60d,
        ma10=ma10,
        ma20=ma20,
        ma60=ma60,
        vol_20d=vol_20d,
        vol_60d=vol_60d,
        drawdown_60d=drawdown_60d,
        bias_20d=bias_20d,
        price_pct_252=price_pct_252,
        f_momentum=f_momentum,
        f_stability=f_stability,
        f_anti_crowd=f_anti_crowd,
        f_volume=f_volume,
        macro=macro,
        corporate_actions=bundle.corporate_actions,
        subscription_status=bundle.subscription_status,
        quality=bundle.quality,
        factor_diagnostics={
            "pairwise_corr_last_year": corr_summary,
            "pe_percentile_window": "扩张至756交易日(约3年)，min_periods=250(至少满1年才出值)",
        },
    )


def build_branch_snapshot(ctx: FactorContext, dt: pd.Timestamp | None = None) -> list[dict]:
    t = ctx.dates[-1] if dt is None else dt
    rows = []
    for a in UNIVERSE:
        c = a.code
        if c not in ctx.close_adj.columns or pd.isna(ctx.close_adj.loc[t, c]):
            continue
        r1 = float(ctx.ret_1d.loc[t, c]) if pd.notna(ctx.ret_1d.loc[t, c]) else 0.0
        r5 = float(ctx.ret_5d.loc[t, c]) if pd.notna(ctx.ret_5d.loc[t, c]) else 0.0
        r20 = float(ctx.ret_20d.loc[t, c]) if pd.notna(ctx.ret_20d.loc[t, c]) else 0.0
        r60 = float(ctx.ret_60d.loc[t, c]) if pd.notna(ctx.ret_60d.loc[t, c]) else 0.0
        dd60 = float(ctx.drawdown_60d.loc[t, c]) if pd.notna(ctx.drawdown_60d.loc[t, c]) else 0.0
        bias20 = float(ctx.bias_20d.loc[t, c]) if pd.notna(ctx.bias_20d.loc[t, c]) else 0.0
        above20 = bool(ctx.close_adj.loc[t, c] > ctx.ma20.loc[t, c]) if pd.notna(ctx.ma20.loc[t, c]) else False
        above60 = bool(ctx.close_adj.loc[t, c] > ctx.ma60.loc[t, c]) if pd.notna(ctx.ma60.loc[t, c]) else False

        fm = float(ctx.f_momentum.loc[t, c]) if pd.notna(ctx.f_momentum.loc[t, c]) else 50.0
        fs = float(ctx.f_stability.loc[t, c]) if pd.notna(ctx.f_stability.loc[t, c]) else 50.0
        fac = float(ctx.f_anti_crowd.loc[t, c]) if pd.notna(ctx.f_anti_crowd.loc[t, c]) else 50.0
        fv = float(ctx.f_volume.loc[t, c]) if pd.notna(ctx.f_volume.loc[t, c]) else 50.0
        composite = 0.40 * fm + 0.25 * fs + 0.20 * fac + 0.15 * fv

        prem = float(ctx.premium.loc[t, c]) if pd.notna(ctx.premium.loc[t, c]) else None
        nav_v = float(ctx.nav_asof.loc[t, c]) if pd.notna(ctx.nav_asof.loc[t, c]) else None
        nav_age = float(ctx.nav_age_days.loc[t, c]) if pd.notna(ctx.nav_age_days.loc[t, c]) else None
        sub_st = ctx.subscription_status.get(c)
        gate_ok, gate_msg = evaluate_buy_gate(c, prem, sub_st, global_data_ok=True, nav_age_days=nav_age)

        pe_v = float(ctx.pe_val.loc[t, c]) if pd.notna(ctx.pe_val.loc[t, c]) else None
        pe_p = float(ctx.pe_pct_3y.loc[t, c]) if pd.notna(ctx.pe_pct_3y.loc[t, c]) else None

        if not gate_ok:
            status = "高溢价/闸门拦截"
        elif a.role == "defense":
            status = "避险走强" if (above20 and r20 > 0) else "避险平稳"
        elif above20 and bias20 > 0.08:
            status = "短期过热"
        elif above20 and composite >= 70:
            status = "主线领涨"
        elif above20 and composite >= 52:
            status = "稳步走强"
        elif not above20 and not above60:
            status = "弱势回避"
        else:
            status = "震荡观察"

        rows.append(
            {
                "code": c,
                "name": a.name,
                "sector": a.sector,
                "role": a.role,
                "settlement": a.settlement,
                "close": round(float(ctx.close_raw.loc[t, c]), 4),
                "nav_asof": None if nav_v is None else round(nav_v, 4),
                "nav_age_days": None if nav_age is None else int(nav_age),
                "premium_pct": None if prem is None else round(prem, 5),
                "sgzt": (sub_st or {}).get("sgzt"),
                "buy_gate_ok": gate_ok,
                "buy_gate_msg": gate_msg,
                "pe": None if pe_v is None else round(pe_v, 2),
                "pe_pct_3y": None if pe_p is None else round(pe_p, 1),
                "ret_1d": round(r1, 5),
                "ret_5d": round(r5, 5),
                "ret_20d": round(r20, 5),
                "ret_60d": round(r60, 5),
                "vol_20d": round(float(ctx.vol_20d.loc[t, c]), 4) if pd.notna(ctx.vol_20d.loc[t, c]) else None,
                "drawdown_60d": round(dd60, 5),
                "bias_20d": round(bias20, 5),
                "above_ma20": above20,
                "above_ma60": above60,
                "f_momentum": round(fm, 1),
                "f_stability": round(fs, 1),
                "f_anti_crowd": round(fac, 1),
                "f_volume": round(fv, 1),
                "composite_score": round(composite, 1),
                "status": status,
            }
        )
    rows.sort(key=lambda x: (x["role"] == "defense", not x["buy_gate_ok"], -x["composite_score"]))
    return rows
