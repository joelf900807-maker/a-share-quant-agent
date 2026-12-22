"""GitHub Actions 收盘日门禁；无第三方依赖，可在安装依赖前运行。"""
from datetime import date, datetime
import argparse
import json
import os
from pathlib import Path

from .exchange_calendar import SHANGHAI_TZ, is_exchange_session, latest_closed_session


def read_dates(root: Path) -> tuple[str, str]:
    def read(path, *keys):
        try:
            obj = json.loads((root / path).read_text(encoding="utf-8"))
            for key in keys:
                obj = obj[key]
            return date.fromisoformat(obj).isoformat()
        except (OSError, ValueError, TypeError, KeyError):
            return ""
    return read("docs/report.json", "meta", "asof"), read("data/paper_ledger.json", "last_processed_date")


def freshness(root: Path, now: datetime, event: str) -> tuple[bool, str]:
    expected = latest_closed_session(now)
    if event == "push":
        requested = (root / ".github/quant-refresh.request").read_text(encoding="utf-8").strip()
        day = date.fromisoformat(requested)
        if requested != day.isoformat() or requested > expected or not is_exchange_session(day):
            raise ValueError("补跑日期必须是日历覆盖范围内已收盘的交易日")
        # 请求是最低要求；始终追到最近已收盘交易日，避免旧请求覆盖新报告。
    report, ledger = read_dates(root)
    run = min(report, ledger) < expected
    print(f"报告={report}；账本={ledger}；目标={expected}；运行={run}")
    return run, expected


def verify(root: Path, expected: str) -> None:
    report, ledger = read_dates(root)
    if report != expected or ledger != expected:
        raise RuntimeError(f"目标 {expected} 行情未完整更新：报告 {report}，账本 {ledger}，禁止发布")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify")
    args = parser.parse_args()
    if args.verify:
        verify(Path("."), args.verify)
        return
    run, expected = freshness(Path("."), datetime.now(SHANGHAI_TZ), os.environ["EVENT_NAME"])
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        print("run=" + str(run).lower(), file=out)
        print("expected=" + expected, file=out)


if __name__ == "__main__":
    main()
