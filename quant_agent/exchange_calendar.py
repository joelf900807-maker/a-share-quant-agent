"""单一交易所日历：调度与锁单共用相同覆盖范围，不猜测未知年份。"""
from datetime import date, datetime, timedelta, time
from zoneinfo import ZoneInfo

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

CALENDAR_SUPPORTED_MIN_DATE = "2024-01-01"
CALENDAR_SUPPORTED_MAX_DATE = "2027-12-31"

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
        # 2027（依据国办发明电〔2026〕10号及交易所休市规则，周末及调休周末自动休市）
        "2027-01-01",
        "2027-02-05", "2027-02-08", "2027-02-09", "2027-02-10", "2027-02-11", "2027-02-12",
        "2027-04-05",
        "2027-05-03", "2027-05-04", "2027-05-05",
        "2027-06-09",
        "2027-09-15",
        "2027-10-01", "2027-10-04", "2027-10-05", "2027-10-06", "2027-10-07",
    }
)

def is_exchange_session(day: date) -> bool:
    iso = day.isoformat()
    return (CALENDAR_SUPPORTED_MIN_DATE <= iso <= CALENDAR_SUPPORTED_MAX_DATE
            and day.weekday() < 5 and iso not in CN_EXCHANGE_HOLIDAYS)


def latest_closed_session(now: datetime) -> str:
    local = now.replace(tzinfo=SHANGHAI_TZ) if now.tzinfo is None else now.astimezone(SHANGHAI_TZ)
    day = local.date()
    if local.time() < time(15, 30):
        day -= timedelta(days=1)
    if not CALENDAR_SUPPORTED_MIN_DATE <= day.isoformat() <= CALENDAR_SUPPORTED_MAX_DATE:
        raise ValueError(f"收盘日历不覆盖 {day}；请先维护官方休市日历，不猜测日期")
    while day.isoformat() >= CALENDAR_SUPPORTED_MIN_DATE:
        if is_exchange_session(day):
            return day.isoformat()
        day -= timedelta(days=1)
    raise ValueError("无法确定日历覆盖范围内的已收盘交易日")
