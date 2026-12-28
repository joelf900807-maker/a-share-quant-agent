"""V3.1 多源公开数据底座：无日内偷看的公告/净值公司行动重建 + 严格8路全覆盖双源核验 + 中证官方PE + CN10Y。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import time
import logging
import tempfile
import os
from zoneinfo import ZoneInfo

import baostock as bs
import numpy as np
import pandas as pd
import requests

from .config import (
    BROAD_INDICES,
    CROSSCHECK_TARGETS,
    CSI_VALUATION_INDICES,
    HISTORY_START_YEAR,
    UNIVERSE,
)

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
TZ_CN_FIXED = timezone(timedelta(hours=8))


@dataclass
class CorporateAction:
    date: pd.Timestamp     # 交易所实际除权/除息生效日
    code: str
    kind: str              # "DIVIDEND" | "SPLIT"
    value: float           # DIVIDEND: 每份现金分红(元); SPLIT: 份额变化倍数(如1拆2=2.0, 合并≈0.365)
    note: str = ""
    nav_event_date: str = ""  # 基金公司净值变动登记日


@dataclass
class MarketBundle:
    asof: pd.Timestamp
    indices: dict[str, pd.DataFrame]
    etf_adj: dict[str, pd.DataFrame]
    etf_raw: dict[str, pd.DataFrame]
    etf_nav: dict[str, pd.DataFrame]
    subscription_status: dict[str, dict]
    corporate_actions: dict[str, list[CorporateAction]]
    csi_pe: dict[str, pd.Series]
    cn10y_yield: pd.Series
    vix: pd.Series
    quality: dict


LOG = logging.getLogger(__name__)


class PermanentLoginError(RuntimeError):
    """明确的供应商拒绝不应在短时间反复冲击服务。"""


def _retry(label, operation, attempts: int = 3, delays: tuple[float, ...] | None = None):
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except PermanentLoginError:
            raise
        except (RuntimeError, ValueError, OSError, requests.RequestException) as exc:
            LOG.warning("%s 第%d/%d次失败: %s", label, attempt, attempts, exc)
            if attempt == attempts:
                raise
            wait_s = delays[attempt - 1] if (delays and attempt - 1 < len(delays)) else (2 ** (attempt - 1))
            time.sleep(wait_s)


def _baostock_login():
    def attempt():
        lg = bs.login()
        if lg.error_code != "0":
            msg = f"BaoStock 登录失败 [{lg.error_code}]: {lg.error_msg}"
            if str(lg.error_code) == "10001011" or "黑名单" in str(lg.error_msg):
                raise PermanentLoginError(msg)
            raise RuntimeError(msg)
        return lg
    return _retry("BaoStock 登录", attempt, attempts=4, delays=(5, 15, 30))


def _load_core_raw(cache_path, bs_code, end_date_str, force_refresh, required_session=None):
    def attempt():
        df = _load_or_update_bs_raw(cache_path, bs_code, end_date_str, force_refresh)
        if df.empty or (required_session is not None and required_session not in df.index):
            raise ValueError(f"{bs_code} 未覆盖核心目标交易日 {required_session}")
        return df
    return _retry(f"核心行情 {bs_code}", attempt)


def _to_bs_code(symbol: str) -> str:
    return f"{symbol[:2]}.{symbol[2:]}"


def _make_session(use_proxy: bool, referer: str | None = None) -> requests.Session:
    s = requests.Session()
    s.trust_env = use_proxy
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    if referer:
        headers["Referer"] = referer
    s.headers.update(headers)
    return s


def _request_with_fallback(
    url: str,
    timeout: int = 15,
    prefer_direct: bool = True,
    referer: str | None = None,
    attempts_per_route: int = 3,
) -> bytes:
    order = [False, True] if prefer_direct else [True, False]
    last_err: Exception | None = None
    for use_proxy in order:
        sess = _make_session(use_proxy, referer=referer)
        for attempt in range(attempts_per_route):
            try:
                resp = sess.get(url, timeout=timeout)
                resp.raise_for_status()
                if len(resp.content) < 16:
                    raise ValueError(f"响应内容过短: {len(resp.content)}B")
                return resp.content
            except Exception as exc:
                last_err = exc
                if attempt + 1 < attempts_per_route:
                    time.sleep(0.4 * 2 ** attempt)
    raise RuntimeError(f"请求失败 {url}: {last_err}") from last_err


def _fetch_baostock_kline(bs_code: str, start_date: str, end_date: str, adjustflag: str = "3") -> pd.DataFrame:
    rs = bs.query_history_k_data_plus(
        bs_code,
        "date,open,high,low,close,volume,amount",
        start_date=start_date,
        end_date=end_date,
        frequency="d",
        adjustflag=adjustflag,
    )
    if rs.error_code != "0":
        raise RuntimeError(f"BaoStock 查询失败 {bs_code}: {rs.error_msg}")
    df = rs.get_data()
    if rs.error_code != "0":
        raise RuntimeError(f"BaoStock 读取失败 {bs_code}: {rs.error_msg}")
    if df.empty:
        return pd.DataFrame(columns=["open", "close", "high", "low", "volume", "amount"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[(df["open"] > 0) & (df["close"] > 0)]
    df = df[~df.index.duplicated(keep="last")]
    return df[["open", "close", "high", "low", "volume", "amount"]]


def _load_or_update_bs_raw(
    cache_path: Path,
    bs_code: str,
    end_date_str: str,
    force_refresh: bool = False,
) -> pd.DataFrame:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: pd.DataFrame | None = None
    if cache_path.exists() and not force_refresh:
        try:
            cached = pd.read_csv(cache_path, index_col="date", parse_dates=True).sort_index()
            if cached.empty or "open" not in cached.columns:
                cached = None
        except Exception:
            cached = None

    full_start = f"{HISTORY_START_YEAR}-01-01"
    if cached is not None and not force_refresh:
        inc_start = (cached.index.max() - pd.Timedelta(days=20)).strftime("%Y-%m-%d")
        recent = _fetch_baostock_kline(bs_code, inc_start, end_date_str, adjustflag="3")
        if recent.empty:
            return cached
        overlap = cached.index.intersection(recent.index)
        seam_broken = False
        if len(overlap) >= 3:
            check_idx = overlap[-min(10, len(overlap)) :]
            for col in ("open", "close", "high", "low"):
                diff = (cached.loc[check_idx, col] - recent.loc[check_idx, col]).abs().max()
                if pd.notna(diff) and float(diff) > 0.002:
                    seam_broken = True
                    break
        if not seam_broken:
            merged = pd.concat([cached, recent])
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
            merged.to_csv(cache_path, index_label="date")
            return merged

    full = _fetch_baostock_kline(bs_code, full_start, end_date_str, adjustflag="3")
    if full.empty:
        raise ValueError(f"BaoStock 返回空行情: {bs_code}")
    full.to_csv(cache_path, index_label="date")
    return full


def _fetch_eastmoney_nav_history(code: str, cache_path: Path, offline: bool, force_refresh: bool) -> pd.DataFrame:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: pd.DataFrame | None = None
    if cache_path.exists():
        try:
            cached = pd.read_csv(cache_path, index_col="date", parse_dates=True).sort_index()
        except Exception:
            cached = None

    if offline:
        return cached if cached is not None else pd.DataFrame(columns=["nav", "eq_ret", "note"])

    url = f"https://fund.eastmoney.com/pingzhongdata/{code}.js"
    try:
        raw = _request_with_fallback(url, timeout=15, prefer_direct=True, referer="https://fund.eastmoney.com/")
        txt = raw.decode("utf-8", errors="ignore")
        m = re.search(r"var\s+Data_netWorthTrend\s*=\s*(\[.*?\]);", txt)
        if not m:
            raise ValueError(f"未解析到 Data_netWorthTrend: {code}")
        nw = json.loads(m.group(1))
        rows = []
        for x in nw:
            ts_ms = x.get("x")
            y = x.get("y")
            if ts_ms is None or y in (None, ""):
                continue
            dt_str = datetime.fromtimestamp(ts_ms / 1000.0, tz=TZ_CN_FIXED).strftime("%Y-%m-%d")
            eq = x.get("equityReturn")
            eq_val = float(eq) / 100.0 if eq not in (None, "") else np.nan
            rows.append(
                {
                    "date": dt_str,
                    "nav": float(y),
                    "eq_ret": eq_val,
                    "note": str(x.get("unitMoney") or "").strip(),
                }
            )
        if not rows:
            raise ValueError(f"净值序列为空: {code}")
        df = pd.DataFrame(rows).drop_duplicates("date", keep="last").set_index("date")
        df.index = pd.to_datetime(df.index)
        df = df.sort_index().loc[f"{HISTORY_START_YEAR - 1}-01-01":]
        df.to_csv(cache_path, index_label="date")
        return df
    except Exception:
        return cached if cached is not None else pd.DataFrame(columns=["nav", "eq_ret", "note"])


def _fetch_latest_subscription_status(code: str) -> dict:
    url = f"https://api.fund.eastmoney.com/f10/lsjz?fundCode={code}&pageIndex=1&pageSize=3"
    raw = _request_with_fallback(url, timeout=12, prefer_direct=True, referer="https://fundf10.eastmoney.com/")
    d = json.loads(raw.decode("utf-8", errors="ignore"))
    lst = (d.get("Data") or {}).get("LSJZList") or []
    if not lst:
        return {"ok": False, "sgzt": "未知", "shzt": "未知", "nav_date": None, "nav": None}
    latest = lst[0]
    return {
        "ok": True,
        "sgzt": str(latest.get("SGZT") or "未知"),
        "shzt": str(latest.get("SHZT") or "未知"),
        "nav_date": str(latest.get("FSRQ") or ""),
        "nav": float(latest["DWJZ"]) if latest.get("DWJZ") not in (None, "") else None,
        "fhsp": str(latest.get("FHSP") or ""),
    }


def _reconstruct_actions_and_adj(
    code: str,
    raw_df: pd.DataFrame,
    nav_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[CorporateAction]]:
    """
    严格无日内偷看的公司行动（拆分/折算与现金分红）重建：
    - 拆分/折算日直接按交易所制度映射：基金份额折算基准日为 nav_date，交易所复牌除权生效日为 nav_date 之后首个交易日
      （若 nav_date 当天已除权则落当日，判断仅使用 nav_date 当日已公开净值比例与次日开盘前已知除权规则，绝不使用当日收盘价！）；
    - 现金分红生效日直接取官方分红公告除息日 nav_date（若非交易日顺延至首个交易日）。
    """
    if raw_df.empty:
        return raw_df.copy(), []

    actions: list[CorporateAction] = []
    raw_dates = raw_df.index

    if not nav_df.empty and len(nav_df) >= 2:
        nd = nav_df.sort_index().copy()
        nd["prev_nav"] = nd["nav"].shift(1)
        nd["exp_nav"] = nd["prev_nav"] * (1.0 + nd["eq_ret"].fillna(0.0))
        nd["k"] = nd["exp_nav"] / nd["nav"].replace(0.0, np.nan)
        nd["implied_div"] = nd["exp_nav"] - nd["nav"]
        nd["raw_ratio"] = nd["prev_nav"] / nd["nav"].replace(0.0, np.nan)

        for dt, row in nd.iterrows():
            if pd.isna(row["prev_nav"]) or row["prev_nav"] <= 0 or row["nav"] <= 0:
                continue
            note = str(row.get("note") or "")
            k = float(row["k"]) if pd.notna(row["k"]) else 1.0
            raw_ratio = float(row["raw_ratio"]) if pd.notna(row["raw_ratio"]) else 1.0
            implied_div = float(row["implied_div"]) if pd.notna(row["implied_div"]) else 0.0

            is_split_note = ("拆分" in note) or ("折算" in note) or ("合并" in note)
            is_div_note = "分红" in note
            is_unmarked_split = (not is_div_note) and (abs(raw_ratio - 1.0) > 0.25) and (abs(k - 1.0) > 0.20)

            if is_split_note or is_unmarked_split:
                split_k = k if (pd.notna(k) and 0.1 <= k <= 10.0 and abs(k - 1.0) > 0.15) else raw_ratio
                if not (0.1 <= split_k <= 10.0 and abs(split_k - 1.0) > 0.15):
                    continue
                # 严格按交易所基金份额折算公告规则：折算基准日为 nav_date (dt)，
                # 场内除权复牌生效日固定为紧接基准日之后的下一个交易所交易日（绝不读取任何开盘价或收盘价反推！）
                after_dates = raw_dates[raw_dates > dt]
                if len(after_dates) > 0:
                    eff_dt = after_dates[0]
                    rounded_int = round(split_k)
                    clean_k = float(rounded_int) if (rounded_int >= 2 and abs(split_k - rounded_int) < 0.015) else round(split_k, 5)
                    actions.append(
                        CorporateAction(
                            date=eff_dt,
                            code=code,
                            kind="SPLIT",
                            value=clean_k,
                            note=note or f"份额折算({clean_k:.4f}x)",
                            nav_event_date=str(dt.date()),
                        )
                    )
            elif is_div_note and implied_div > 0.0005 and 1.0005 <= k <= 1.60 and implied_div < float(row["prev_nav"]) * 0.45:
                cand_dates = raw_dates[(raw_dates >= dt) & (raw_dates <= dt + pd.Timedelta(days=7))]
                if len(cand_dates) > 0:
                    actions.append(
                        CorporateAction(
                            date=cand_dates[0],
                            code=code,
                            kind="DIVIDEND",
                            value=round(implied_div, 5),
                            note=note,
                            nav_event_date=str(dt.date()),
                        )
                    )

    actions.sort(key=lambda a: (a.date, 0 if a.kind == "SPLIT" else 1))

    # 基于 raw + 官方公告/净值重建的公司行动倒推纯净前复权 OHLC
    adj_factor = pd.Series(1.0, index=raw_dates, dtype=float)
    for act in actions:
        if act.date not in raw_dates:
            continue
        pos = raw_dates.get_loc(act.date)
        if pos == 0:
            continue
        if act.kind == "SPLIT":
            adj_factor.iloc[:pos] /= act.value
        elif act.kind == "DIVIDEND":
            prev_c = float(raw_df.iloc[pos - 1]["close"])
            if prev_c > act.value > 0:
                adj_factor.iloc[:pos] *= (prev_c - act.value) / prev_c

    adj_df = raw_df.copy()
    for col in ("open", "close", "high", "low"):
        adj_df[col] = (raw_df[col] * adj_factor).round(6)
    return adj_df, actions


def _fetch_csi_pe_history(index_code: str, cache_path: Path, end_date_str: str, offline: bool) -> pd.Series:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: pd.Series | None = None
    if cache_path.exists():
        try:
            df_c = pd.read_csv(cache_path, index_col="date", parse_dates=True).sort_index()
            if "pe" in df_c.columns and not df_c.empty:
                cached = df_c["pe"].astype(float)
        except Exception:
            cached = None

    if offline:
        return cached if cached is not None else pd.Series(dtype=float, name=index_code)

    start_s = f"{HISTORY_START_YEAR}0101"
    if cached is not None and len(cached) > 200:
        start_s = (cached.index.max() - pd.Timedelta(days=15)).strftime("%Y%m%d")
    end_s = end_date_str.replace("-", "")
    url = f"https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode={index_code}&startDate={start_s}&endDate={end_s}"
    try:
        raw = _request_with_fallback(url, timeout=15, prefer_direct=True, referer="https://www.csindex.com.cn/")
        d = json.loads(raw.decode("utf-8", errors="ignore"))
        rows = d.get("data") or []
        recs = [(pd.to_datetime(str(x["tradeDate"]), format="%Y%m%d"), float(x["peg"])) for x in rows if x.get("tradeDate") and x.get("peg") is not None]
        if not recs:
            raise ValueError(f"中证PE返回空: {index_code}")
        s_new = pd.Series({dt: v for dt, v in recs}, name="pe").sort_index()
        merged = pd.concat([cached, s_new]) if cached is not None else s_new
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        merged.to_frame("pe").to_csv(cache_path, index_label="date")
        return merged
    except Exception:
        return cached if cached is not None else pd.Series(dtype=float, name=index_code)


def _fetch_cn10y_yield(cache_path: Path, offline: bool) -> pd.Series:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: pd.Series | None = None
    if cache_path.exists():
        try:
            df_c = pd.read_csv(cache_path, index_col="date", parse_dates=True).sort_index()
            if "yield" in df_c.columns and not df_c.empty:
                cached = df_c["yield"].astype(float)
        except Exception:
            cached = None

    if offline:
        return cached if cached is not None else pd.Series(dtype=float, name="cn10y")

    pages = 1 if (cached is not None and cached.index.min() <= pd.Timestamp(f"{HISTORY_START_YEAR}-03-01")) else 5
    recs: dict[pd.Timestamp, float] = {}
    try:
        for pg in range(1, pages + 1):
            url = (
                "https://datacenter-web.eastmoney.com/api/data/v1/get"
                "?reportName=RPTA_WEB_TREASURYYIELD"
                "&columns=SOLAR_DATE,EMM00166466"
                "&sortColumns=SOLAR_DATE&sortTypes=-1"
                f"&pageSize=500&pageNumber={pg}"
            )
            raw = _request_with_fallback(url, timeout=15, prefer_direct=True)
            rows = (json.loads(raw.decode("utf-8", errors="ignore")).get("result") or {}).get("data") or []
            if not rows:
                break
            for x in rows:
                dt_s, yv = x.get("SOLAR_DATE"), x.get("EMM00166466")
                if dt_s and yv is not None:
                    recs[pd.to_datetime(str(dt_s)[:10])] = float(yv)
            if recs and min(recs.keys()) <= pd.Timestamp(f"{HISTORY_START_YEAR}-01-01"):
                break
        if not recs:
            raise ValueError("10年期国债收益率返回空")
        s_new = pd.Series(recs, name="yield").sort_index()
        merged = pd.concat([cached, s_new]) if cached is not None else s_new
        merged = merged[~merged.index.duplicated(keep="last")].sort_index().loc[f"{HISTORY_START_YEAR}-01-01":]
        merged.to_frame("yield").to_csv(cache_path, index_label="date")
        return merged
    except Exception:
        return cached if cached is not None else pd.Series(dtype=float, name="cn10y")


def _fetch_sina_recent(symbol: str, datalen: int = 60) -> pd.DataFrame:
    url = (
        f"https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20data=/"
        f"CN_MarketDataService.getKLineData?symbol={symbol}&scale=240&ma=no&datalen={datalen}"
    )
    raw = _request_with_fallback(url, timeout=15, prefer_direct=True).decode("utf-8", errors="ignore")
    m = re.search(r"var\s+data=\((\[.*\])\)", raw, re.S)
    if not m:
        raise ValueError(f"新浪交叉验证返回格式异常: {symbol}")
    df = pd.DataFrame(json.loads(m.group(1)))
    df["day"] = pd.to_datetime(df["day"])
    df = df.set_index("day").sort_index()
    for col in ["open", "close", "high", "low", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[["open", "close", "high", "low", "volume"]].dropna()


def _validate_vix(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    s.index = pd.DatetimeIndex(s.index)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if s.empty or not np.isfinite(s).all() or not (s > 0).all():
        raise ValueError("VIX 缺失或包含无效数值")
    s.name = "vix"
    return s


def _fetch_cboe_vix() -> pd.Series:
    url = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
    raw = _request_with_fallback(url, timeout=20, prefer_direct=False, attempts_per_route=1)
    df = pd.read_csv(io.BytesIO(raw))
    if not {"DATE", "CLOSE"}.issubset(df):
        raise ValueError("CBOE VIX 返回字段不完整")
    df["DATE"] = pd.to_datetime(df["DATE"], format="%m/%d/%Y")
    return _validate_vix(df.set_index("DATE")["CLOSE"])


def _fetch_fred_vix() -> pd.Series:
    # FRED VIXCLS 的原始发布方也是 CBOE；缺失节假日为 "."，不填造数值。
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS"
    raw = _request_with_fallback(url, timeout=20, prefer_direct=False, attempts_per_route=1)
    df = pd.read_csv(io.BytesIO(raw))
    date_col = "observation_date" if "observation_date" in df else "DATE"
    if not {date_col, "VIXCLS"}.issubset(df):
        raise ValueError("FRED VIXCLS 返回字段不完整")
    df[date_col] = pd.to_datetime(df[date_col])
    return _validate_vix(df.set_index(date_col)["VIXCLS"])


def _usable_vix(series: pd.Series, asof: pd.Timestamp) -> pd.Series:
    s = _validate_vix(series)
    prior = s.loc[s.index < asof]
    # 与 factors.py 的严格前一日/7天对齐一致；不把陈旧缓存伪装成当天数值。
    if len(prior) < 120 or asof - prior.index[-1] > pd.Timedelta(days=7):
        raise ValueError(f"VIX 未覆盖 {asof.date()} 所需的历史或最近7天有效值")
    return s


def _write_vix_cache(path: Path, series: pd.Series):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = tmp.name
    try:
        series.to_frame("vix").to_csv(name, index_label="date")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _load_vix(path: Path, asof: pd.Timestamp, warnings: list[str]) -> tuple[pd.Series, str]:
    try:
        vix = _retry("CBOE VIX", lambda: _usable_vix(_fetch_cboe_vix(), asof))
        _write_vix_cache(path, vix)
        return vix, "CBOE"
    except (RuntimeError, ValueError, OSError, requests.RequestException) as exc:
        warnings.append(f"CBOE VIX 拉取失败: {exc}")
    if path.exists():
        try:
            cached = pd.read_csv(path, index_col="date", parse_dates=True)["vix"]
            vix = _usable_vix(cached, asof)
            warnings.append("VIX 降级使用有效缓存，未伪造新报价")
            return vix, "cache"
        except (KeyError, ValueError, OSError) as exc:
            warnings.append(f"VIX 缓存不可用: {exc}")
    try:
        vix = _retry("FRED VIXCLS", lambda: _usable_vix(_fetch_fred_vix(), asof))
        _write_vix_cache(path, vix)
        warnings.append("VIX 使用 FRED VIXCLS（原始发布方 CBOE）兜底")
        return vix, "FRED VIXCLS"
    except (RuntimeError, ValueError, OSError, requests.RequestException) as exc:
        raise RuntimeError(f"VIX 无有效在线或缓存数据，停止本轮发布，等待下一次重试: {exc}") from exc


def resolve_latest_closed_date(hs300_df: pd.DataFrame, now: datetime, explicit_asof: str | None) -> pd.Timestamp:
    if explicit_asof:
        target = pd.Timestamp(explicit_asof)
        valid = hs300_df.index[hs300_df.index <= target]
        if valid.empty:
            raise ValueError(f"指定日期 {explicit_asof} 之前无有效交易日数据")
        return valid.max()

    today = pd.Timestamp(now.date())
    cutoff = today if (now.hour > 15 or (now.hour == 15 and now.minute >= 30)) else today - pd.Timedelta(days=1)
    valid = hs300_df.index[hs300_df.index <= cutoff]
    if valid.empty:
        raise ValueError("无法确定最新已收盘交易日")
    return valid.max()


def _compute_data_digest(asof: pd.Timestamp, etf_raw: dict[str, pd.DataFrame]) -> str:
    h = hashlib.sha256()
    h.update(str(asof.date()).encode("utf-8"))
    for code in sorted(etf_raw.keys()):
        df = etf_raw[code]
        if not df.empty and asof in df.index:
            row = df.loc[asof]
            h.update(f"|{code}:{row['open']:.4f}:{row['close']:.4f}:{row['volume']:.0f}".encode("utf-8"))
    return h.hexdigest()[:16]


def load_market_bundle(
    cache_dir: Path,
    asof: str | None = None,
    offline: bool = False,
    force_refresh: bool = False,
    require_asof: bool = False,
) -> MarketBundle:
    now = datetime.now(SHANGHAI_TZ)
    if require_asof and not asof:
        raise ValueError("require_asof 必须提供目标交易日")
    required_session = pd.Timestamp(asof) if require_asof else None
    if required_session is not None:
        from .exchange_calendar import latest_closed_session, is_exchange_session
        if (not is_exchange_session(required_session.date())
                or required_session > pd.Timestamp(latest_closed_session(now))):
            raise ValueError("目标必须是已收盘且日历覆盖的交易日")
    end_date_str = max(now.date(), date.today()).strftime("%Y-%m-%d")
    kline_dir = cache_dir / "klines"
    nav_dir = cache_dir / "nav"
    fund_dir = cache_dir / "fundamentals"
    for d in (kline_dir, nav_dir, fund_dir):
        d.mkdir(parents=True, exist_ok=True)

    indices: dict[str, pd.DataFrame] = {}
    etf_raw: dict[str, pd.DataFrame] = {}
    etf_nav: dict[str, pd.DataFrame] = {}
    etf_adj: dict[str, pd.DataFrame] = {}
    corporate_actions: dict[str, list[CorporateAction]] = {}
    subscription_status: dict[str, dict] = {}
    errors: list[str] = []

    if offline:
        for key, (sym, _) in BROAD_INDICES.items():
            indices[key] = pd.read_csv(kline_dir / f"idx_{sym}.csv", index_col="date", parse_dates=True).sort_index()
        for asset in UNIVERSE:
            p = kline_dir / f"etf_{asset.code}_raw.csv"
            if p.exists():
                etf_raw[asset.code] = pd.read_csv(p, index_col="date", parse_dates=True).sort_index()
        vix = pd.read_csv(cache_dir / "vix.csv", index_col="date", parse_dates=True).sort_index()["vix"].astype(float)
        vix_source = "offline cache"
        sub_cache = cache_dir / "subscription_status.json"
        if sub_cache.exists():
            subscription_status = json.loads(sub_cache.read_text(encoding="utf-8"))
    else:
        _baostock_login()
        try:
            for key, (sym, _) in BROAD_INDICES.items():
                try:
                    args = (kline_dir / f"idx_{sym}.csv", _to_bs_code(sym), end_date_str, force_refresh)
                    indices[key] = (_load_core_raw(*args, required_session=required_session)
                                    if key == "hs300" else _load_or_update_bs_raw(*args))
                except Exception as exc:
                    errors.append(f"idx:{key} -> {exc}")

            for asset in UNIVERSE:
                bs_code = _to_bs_code(asset.symbol)
                try:
                    args = (kline_dir / f"etf_{asset.code}_raw.csv", bs_code, end_date_str, force_refresh)
                    etf_raw[asset.code] = (_load_core_raw(*args, required_session=required_session)
                                           if asset.code == "510300" else _load_or_update_bs_raw(*args))
                except Exception as exc:
                    errors.append(f"etf:{asset.code} -> {exc}")
        finally:
            bs.logout()

    if "hs300" not in indices or "510300" not in etf_raw:
        raise RuntimeError(f"核心基准数据缺失，中止运行: {errors}")

    asof_ts = resolve_latest_closed_date(indices["hs300"], now, asof)
    if (required_session is not None and asof_ts != required_session) or asof_ts not in etf_raw["510300"].index:
        raise RuntimeError(f"核心基准未覆盖目标收盘日 {required_session or asof_ts}，停止发布")
    if not offline:
        vix, vix_source = _load_vix(cache_dir / "vix.csv", asof_ts, errors)

    for k in list(indices.keys()):
        indices[k] = indices[k].loc[:asof_ts].copy()
    for code in list(etf_raw.keys()):
        etf_raw[code] = etf_raw[code].loc[:asof_ts].copy()

    split_count = 0
    div_count = 0
    for asset in UNIVERSE:
        code = asset.code
        if code not in etf_raw:
            continue
        nd = _fetch_eastmoney_nav_history(code, nav_dir / f"nav_{code}.csv", offline=offline, force_refresh=force_refresh)
        if not nd.empty:
            nd = nd.loc[:asof_ts].copy()
        etf_nav[code] = nd
        adj_df, acts = _reconstruct_actions_and_adj(code, etf_raw[code], nd)
        etf_adj[code] = adj_df
        corporate_actions[code] = acts
        split_count += sum(1 for a in acts if a.kind == "SPLIT")
        div_count += sum(1 for a in acts if a.kind == "DIVIDEND")

        if not offline and (asset.role == "global" or code == "518880"):
            try:
                subscription_status[code] = _fetch_latest_subscription_status(code)
            except Exception as exc:
                subscription_status[code] = {"ok": False, "sgzt": "拉取失败", "error": str(exc)}

    if not offline and subscription_status:
        (cache_dir / "subscription_status.json").write_text(
            json.dumps(subscription_status, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    csi_pe: dict[str, pd.Series] = {}
    for idx_code in CSI_VALUATION_INDICES:
        s = _fetch_csi_pe_history(idx_code, fund_dir / f"pe_{idx_code}.csv", end_date_str, offline=offline)
        csi_pe[idx_code] = s.loc[:asof_ts].copy() if not s.empty else s

    cn10y_yield = _fetch_cn10y_yield(fund_dir / "cn10y_yield.csv", offline=offline)
    if not cn10y_yield.empty:
        cn10y_yield = cn10y_yield.loc[:asof_ts].copy()

    # 严格8路双源核验：必须8只全齐备、全部覆盖目标收盘日 asof_ts、且离线模式绝不默认放行实盘闸门
    crosscheck: dict[str, dict] = {}
    if not offline:
        for code, sym in CROSSCHECK_TARGETS:
            if code not in etf_raw:
                crosscheck[code] = {"ok": False, "reason": "主源缺失该标的"}
                continue
            try:
                sina_df = _fetch_sina_recent(sym, datalen=60).loc[:asof_ts]
                raw_df = etf_raw[code]
                if asof_ts not in raw_df.index or asof_ts not in sina_df.index:
                    crosscheck[code] = {
                        "ok": False,
                        "reason": f"未覆盖目标收盘日 {asof_ts.date()}",
                        "primary_last": str(raw_df.index.max().date()) if not raw_df.empty else None,
                        "sina_last": str(sina_df.index.max().date()) if not sina_df.empty else None,
                    }
                    continue
                common = raw_df.index.intersection(sina_df.index)[-20:]
                if len(common) < 5:
                    crosscheck[code] = {"ok": False, "reason": "重叠交易日不足"}
                else:
                    max_diff = float((raw_df.loc[common, "close"] - sina_df.loc[common, "close"]).abs().max())
                    crosscheck[code] = {
                        "ok": max_diff <= 0.008,
                        "max_abs_diff": round(max_diff, 5),
                        "checked_days": int(len(common)),
                        "latest_primary": float(raw_df.loc[asof_ts, "close"]),
                        "latest_sina": float(sina_df.loc[asof_ts, "close"]),
                    }
            except Exception as exc:
                crosscheck[code] = {"ok": False, "reason": str(exc)}
    else:
        for code, _ in CROSSCHECK_TARGETS:
            crosscheck[code] = {"ok": False, "reason": "离线模式未执行在线双源核验"}

    adj_anomalies = []
    for code, df in etf_adj.items():
        r1 = df["close"].pct_change().dropna()
        bad = r1[r1.abs() > 0.24]
        for dt, val in bad.items():
            adj_anomalies.append(f"{code}@{dt.date()}:{val*100:+.1f}%")

    # 8路必须全部齐全且全部 ok；离线模式下 trade_gate_ok 强制为 False（只读分析，禁止实盘新买锁单）
    crosscheck_passed = (
        (not offline)
        and len(crosscheck) == len(CROSSCHECK_TARGETS)
        and all(v.get("ok", False) for v in crosscheck.values())
    )
    covered_latest = sum(1 for df in etf_raw.values() if not df.empty and df.index.max() == asof_ts)
    data_digest = _compute_data_digest(asof_ts, etf_raw)

    quality = {
        "asof": str(asof_ts.date()),
        "generated_at": now.isoformat(timespec="seconds"),
        "source": "BaoStock(不复权) + 天天基金(全历史NAV/申赎/公告分红拆分) + 中证官方PE + CN10Y + 新浪8路全量核验 + CBOE VIX",
        "offline": offline,
        "universe_total": len(UNIVERSE),
        "universe_loaded": len(etf_raw),
        "universe_up_to_date": covered_latest,
        "corporate_actions_detected": {"splits": split_count, "dividends": div_count},
        "adj_anomalies": adj_anomalies,
        "csi_pe_loaded": {k: int(len(v)) for k, v in csi_pe.items()},
        "cn10y_latest": round(float(cn10y_yield.iloc[-1]), 4) if not cn10y_yield.empty else None,
        "vix_source": vix_source,
        "vix_latest_date": str(vix.index.max().date()) if not vix.empty else None,
        "crosscheck": crosscheck,
        "crosscheck_passed": crosscheck_passed,
        "trade_gate_ok": bool(crosscheck_passed and len(adj_anomalies) == 0 and covered_latest >= len(UNIVERSE) - 2),
        "data_sha256": data_digest,
        "warnings": errors,
    }
    return MarketBundle(
        asof=asof_ts,
        indices=indices,
        etf_adj=etf_adj,
        etf_raw=etf_raw,
        etf_nav=etf_nav,
        subscription_status=subscription_status,
        corporate_actions=corporate_actions,
        csi_pe=csi_pe,
        cn10y_yield=cn10y_yield,
        vix=vix,
        quality=quality,
    )
