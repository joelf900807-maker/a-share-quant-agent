from datetime import datetime
import json
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from quant_agent import data_loader as dl
from quant_agent.exchange_calendar import latest_closed_session
from quant_agent.workflow_freshness import freshness, verify

TZ = ZoneInfo("Asia/Shanghai")


@pytest.mark.parametrize(("now", "expected"), [
    ("2026-12-22 15:29:59", "2026-12-21"),
    ("2026-12-22 15:30:00", "2026-12-22"),
    ("2026-12-23 00:01:00", "2026-12-22"),
    ("2026-12-23 08:30:00", "2026-12-22"),
    ("2026-12-26 19:00:00", "2026-12-25"),
    ("2026-12-28 08:30:00", "2026-12-25"),
    ("2026-10-08 08:30:00", "2026-09-30"),
    ("2026-10-07 20:00:00", "2026-09-30"),
    ("2026-10-10 20:00:00", "2026-10-09"),  # 调休周六仍休市
    ("2027-01-01 08:30:00", "2026-12-31"),
    ("2027-01-01 19:00:00", "2026-12-31"),  # 2027元旦周五休市
    ("2027-01-04 18:15:00", "2027-01-04"),  # 2027新年首个交易日
    ("2027-01-31 19:00:00", "2027-01-29"),  # 春节调休周日仍休市
    ("2027-02-14 19:00:00", "2027-02-04"),  # 春节长假+调休周日仍回溯至节前02-04
    ("2027-05-08 19:00:00", "2027-05-07"),  # 五一调休周六仍休市
    ("2027-06-09 19:00:00", "2027-06-08"),  # 端午周三单日休市
    ("2027-09-15 19:00:00", "2027-09-14"),  # 中秋周三单日休市
    ("2027-10-07 20:00:00", "2027-09-30"),  # 国庆长假休市
    ("2027-10-09 20:00:00", "2027-10-08"),  # 国庆调休周六仍休市
    ("2028-01-01 08:30:00", "2027-12-31"),
])
def test_latest_closed(now, expected):
    assert latest_closed_session(datetime.fromisoformat(now).replace(tzinfo=TZ)) == expected


def test_unknown_calendar_fails_closed():
    with pytest.raises(ValueError, match="日历不覆盖"):
        latest_closed_session(datetime(2028, 1, 4, 16, tzinfo=TZ))


def write_dates(root, report, ledger):
    (root / "docs").mkdir(exist_ok=True)
    (root / "data").mkdir(exist_ok=True)
    (root / "docs/report.json").write_text(json.dumps({"meta": {"asof": report}}))
    (root / "data/paper_ledger.json").write_text(json.dumps({"last_processed_date": ledger}))


@pytest.mark.parametrize("event", ["schedule", "workflow_dispatch", "push"])
def test_fresh_skip_even_external_or_delayed(tmp_path, event):
    write_dates(tmp_path, "2026-12-22", "2026-12-22")
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github/quant-refresh.request").write_text("2026-12-22")
    assert freshness(tmp_path, datetime(2026, 12, 23, 8, 30, tzinfo=TZ), event) == (False, "2026-12-22")


def test_stale_report_or_ledger_retries_and_blocks_publish(tmp_path):
    write_dates(tmp_path, "2026-12-22", "2026-12-21")
    assert freshness(tmp_path, datetime(2026, 12, 22, 20, tzinfo=TZ), "schedule") == (True, "2026-12-22")
    with pytest.raises(RuntimeError, match="禁止发布"):
        verify(tmp_path, "2026-12-22")
    write_dates(tmp_path, "2026-12-22", "2026-12-22")
    verify(tmp_path, "2026-12-22")


def test_reject_future_push(tmp_path):
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github/quant-refresh.request").write_text("2026-12-23")
    with pytest.raises(ValueError):
        freshness(tmp_path, datetime(2026, 12, 23, 8, 30, tzinfo=TZ), "push")


def test_baostock_login_backoff(monkeypatch):
    outcomes = iter([SimpleNamespace(error_code="1", error_msg="timeout"),
                     SimpleNamespace(error_code="10002007", error_msg="network recv error"),
                     SimpleNamespace(error_code="2", error_msg="temporary"),
                     SimpleNamespace(error_code="0", error_msg="")])
    waits = []
    monkeypatch.setattr(dl.bs, "login", lambda: next(outcomes))
    monkeypatch.setattr(dl.time, "sleep", waits.append)
    assert dl._baostock_login().error_code == "0"
    assert waits == [5, 15, 30]


def test_baostock_blacklist_not_hammered(monkeypatch):
    calls = []
    def denied():
        calls.append(1)
        return SimpleNamespace(error_code="10001011", error_msg="黑名单用户")
    monkeypatch.setattr(dl.bs, "login", denied)
    with pytest.raises(dl.PermanentLoginError):
        dl._baostock_login()
    assert calls == [1]


def test_stale_core_data_retried(monkeypatch, tmp_path):
    stale = pd.DataFrame({"close": [1]}, index=pd.to_datetime(["2026-12-21"]))
    exact = pd.DataFrame({"close": [2]}, index=pd.to_datetime(["2026-12-22"]))
    responses = iter([stale, stale, exact])
    waits = []
    monkeypatch.setattr(dl, "_load_or_update_bs_raw", lambda *a: next(responses))
    monkeypatch.setattr(dl.time, "sleep", waits.append)
    assert dl._load_core_raw(tmp_path / "x", "sh.510300", "2026-12-22", False,
                            pd.Timestamp("2026-12-22")).equals(exact)
    assert waits == [1, 2]


def vix_series(end="2026-12-21"):
    return pd.Series(20.0, index=pd.date_range(end=end, periods=150, freq="B"), name="vix")


def unavailable():
    raise RuntimeError("temporary network error")


def test_vix_uses_valid_cache_on_transient_failure(monkeypatch, tmp_path):
    path = tmp_path / "vix.csv"
    dl._write_vix_cache(path, vix_series())
    monkeypatch.setattr(dl, "_fetch_cboe_vix", unavailable)
    monkeypatch.setattr(dl.time, "sleep", lambda _: None)
    warnings = []
    result, source = dl._load_vix(path, pd.Timestamp("2026-12-22"), warnings)
    assert source == "cache"
    assert result.index.max() == pd.Timestamp("2026-12-21")
    assert any("缓存" in w for w in warnings)


@pytest.mark.parametrize("stale_cache", [False, True])
def test_vix_fred_fallback_without_usable_cache(monkeypatch, tmp_path, stale_cache):
    path = tmp_path / "vix.csv"
    if stale_cache:
        dl._write_vix_cache(path, vix_series("2026-12-11"))
    monkeypatch.setattr(dl, "_fetch_cboe_vix", unavailable)
    monkeypatch.setattr(dl, "_fetch_fred_vix", vix_series)
    monkeypatch.setattr(dl.time, "sleep", lambda _: None)
    result, source = dl._load_vix(path, pd.Timestamp("2026-12-22"), [])
    assert source == "FRED VIXCLS"
    assert path.exists()
    assert result.index.max() == pd.Timestamp("2026-12-21")


def test_vix_all_sources_failed_no_fabrication(monkeypatch, tmp_path):
    path = tmp_path / "vix.csv"
    monkeypatch.setattr(dl, "_fetch_cboe_vix", unavailable)
    monkeypatch.setattr(dl, "_fetch_fred_vix", unavailable)
    monkeypatch.setattr(dl.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="停止本轮发布"):
        dl._load_vix(path, pd.Timestamp("2026-12-22"), [])
    assert not path.exists()
