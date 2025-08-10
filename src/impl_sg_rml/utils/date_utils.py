# src/impl_sg_rml/utils/date_utils.py
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Union

_FMT_ERR = "Date string must be in 'YYYY-MM-DD' format"


def _to_date(x: Union[str, date, datetime]) -> date:
    if isinstance(x, date) and not isinstance(x, datetime):
        return x
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, str):
        try:
            return datetime.strptime(x, "%Y-%m-%d").date()
        except ValueError:
            raise ValueError(_FMT_ERR)
    raise TypeError("Expected str|date|datetime")


def rep_snap_fmt(rep_snap: Union[str, date, datetime], fmt: str = "%Y-%m-%d") -> str:
    return _to_date(rep_snap).strftime(fmt)


def add_months(d: Union[str, date, datetime], months: int) -> date:
    d = _to_date(d)
    m = d.month - 1 + months
    y = d.year + m // 12
    m = m % 12 + 1
    # clamp day to last day of target month
    month_days = [31, 29 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 28,
                  31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    day = min(d.day, month_days[m - 1])
    return date(y, m, day)


def last_day_of_month(d: Union[str, date, datetime]) -> date:
    d = _to_date(d)
    nm = d.replace(day=28) + timedelta(days=4)
    return nm - timedelta(days=nm.day)
