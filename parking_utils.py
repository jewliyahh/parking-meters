"""Reusable helpers for measuring parking meter utilization in San Diego's Uptown.

Pipeline
--------
0. ``fetch_live_data``    download the latest city files (cached; re-fetched only when changed)
1. ``load_payments``      read the raw payments CSV (only the columns we need)
2. ``subset_uptown``      keep the Uptown neighborhoods, add a ``neighborhood`` column
3. ``clean_payments``     parse timestamps, drop bad rows, remove overlapping paid time
4. ``load_meter_locations``    per-meter hours and coordinates
5. ``paid_minutes_in_window``  clip paid time to each meter's enforcement hours
5. ``utilization_per_pole``    paid minutes / (available minutes x spots), per pole
6. ``summarize``          roll up by neighborhood / hour / weekday
7. ``build_html``         write a self-contained HTML report (GitHub Pages friendly)

Definition of utilization
-------------------------
For one pole with ``spots`` parking spaces::

    utilization = minutes paid for inside enforcement hours
                  ---------------------------------------------
                  enforcement minutes x spots  (spot-minutes available)

A single-space meter has ``spots = 1``. A multi-space pole (a pay station that
serves a whole block, e.g. AD-1700N) has many, so its payments are measured
against *all* its spots. The city's inventory has no spot counts (its
``multi_space`` column is just a "Y" flag and misses poles such as AD-1700N),
so multi-space poles are found from the payments data and their spots are
estimated from how many paid sessions overlap at once. See
``identify_multi_space`` and ``estimate_spots``. Override with real counts via
``spot_overrides``.

The payments data only says how long a customer *paid* for, not when they
actually left, so this is "paid utilization", an upper bound on true occupancy.
Overlapping payments on the same *single-space* pole (a driver topping up) are
merged so no minute is counted twice. On multi-space poles overlaps are
different cars, so they are kept.
"""
from __future__ import annotations

import json
import os
import shutil
import urllib.request
from datetime import datetime, time, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

# The CSV has no "Medical Complex", "Middletown" or "Park West" labels, so we
# map the data's `area` names onto the requested neighborhoods.
#   * Five Points (India St / San Diego Ave / Winder St) is Middletown.
#   * Bankers Hill and Park West are one neighborhood label.
#   * Medical Complex has no area of its own; add sub_area prefixes to
#     ``SUB_AREA_OVERRIDES`` if you want to carve it out of Hillcrest.
AREA_TO_NEIGHBORHOOD = {
    "Bankers Hill": "Bankers Hill/Park West",
    "Hillcrest": "Hillcrest",
    "Five Points": "Middletown",
    "Mission Hills": "Mission Hills",
    "University Heights": "University Heights",
}
SUB_AREA_OVERRIDES: dict[str, str] = {}  # e.g. {"100 WASHINGTON ST": "Medical Complex"}

NEIGHBORHOOD_ORDER = [
    "Bankers Hill/Park West",
    "Hillcrest",
    "Medical Complex",
    "Middletown",
    "Mission Hills",
    "University Heights",
]

# Fallback hours for poles missing from the meter locations file (payments
# cluster 8am-8pm, Monday-Saturday). Poles in that file use their own hours.
ENFORCEMENT_START = time(8, 0)
ENFORCEMENT_END = time(20, 0)
ENFORCEMENT_WEEKDAYS = (0, 1, 2, 3, 4, 5)  # Mon=0 ... Sat=5

# Known spot counts for multi-space poles, e.g. {"AD-1700N": 20}. Wins over the
# estimate from ``estimate_spots``.
SPOT_OVERRIDES: dict[str, int] = {}
SPOT_QUANTILE = 0.99  # share of enforced time the estimated spot count covers

USECOLS = ["pole_id", "meter_type", "date_trans_start", "date_meter_expire",
           "trans_amt", "pay_method", "zone", "area", "sub_area"]


# --------------------------------------------------------------------------
# 0. Live data from data.sandiego.gov
# --------------------------------------------------------------------------

DATASD = "https://seshat.datasd.org"
PAYMENTS_URL = DATASD + "/parking_meters_transactions/treas_parking_payments_{year}_datasd.csv"
METERS_URL = DATASD + "/parking_meters_locations/parking_meters_current.csv"
CACHE_DIR = Path(__file__).with_name("data_cache")


def download_if_stale(url: str, dest: str | Path) -> Path:
    """Download ``url`` to ``dest`` unless the local copy is already current.

    The city refreshes these files daily. We compare the server's
    ``Last-Modified`` and size with the local file, so re-running is free when
    nothing changed. The download is streamed to a temp file and moved into
    place only when complete, so an interrupted run never leaves a half file.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        size = int(r.headers["Content-Length"])
        remote = parsedate_to_datetime(r.headers["Last-Modified"])
    if dest.exists():
        local = datetime.fromtimestamp(dest.stat().st_mtime, tz=timezone.utc)
        if dest.stat().st_size == size and local >= remote:
            return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    os.utime(tmp, (remote.timestamp(), remote.timestamp()))
    tmp.replace(dest)
    return dest


def fetch_live_data(year: int | None = None, cache_dir: str | Path = CACHE_DIR) -> tuple[Path, Path]:
    """Get the latest payments (for ``year``, default this year) and meter inventory.

    Returns ``(payments_csv, meters_csv)`` paths in ``cache_dir``, ready for
    ``run_pipeline``.
    """
    year = year or datetime.now().year
    cache_dir = Path(cache_dir)
    return (download_if_stale(PAYMENTS_URL.format(year=year), cache_dir / f"treas_parking_payments_{year}_datasd.csv"),
            download_if_stale(METERS_URL, cache_dir / "parking_meters_current.csv"))


# --------------------------------------------------------------------------
# 1-2. Load and subset
# --------------------------------------------------------------------------

def load_payments(path: str | Path) -> pd.DataFrame:
    """Read the raw payments CSV, keeping only the columns the analysis uses."""
    return pd.read_csv(
        path,
        usecols=USECOLS,
        dtype={"pole_id": "string", "meter_type": "category", "pay_method": "category",
               "zone": "category", "area": "category", "sub_area": "string"},
    )


def subset_uptown(df: pd.DataFrame,
                  area_map: dict[str, str] | None = None,
                  sub_area_overrides: dict[str, str] | None = None) -> pd.DataFrame:
    """Keep rows in the Uptown neighborhoods and add a ``neighborhood`` column.

    Matching is on the ``area`` name regardless of ``zone``, because the city
    files part of University Heights under Mid-City and part of Mission Hills
    under City.
    """
    area_map = AREA_TO_NEIGHBORHOOD if area_map is None else area_map
    overrides = SUB_AREA_OVERRIDES if sub_area_overrides is None else sub_area_overrides

    out = df[df["area"].isin(area_map)].copy()
    out["neighborhood"] = out["area"].astype(str).map(area_map)
    for prefix, name in overrides.items():
        out.loc[out["sub_area"].str.startswith(prefix, na=False), "neighborhood"] = name
    return out



def _hour(txt) -> int | None:
    """'8am' -> 8, '10pm' -> 22."""
    if not isinstance(txt, str) or not txt.strip():
        return None
    t = pd.to_datetime(txt.strip(), format="%I%p", errors="coerce")
    return None if pd.isna(t) else int(t.hour)


def load_meter_locations(path: str | Path) -> pd.DataFrame:
    """Meter inventory: coordinates plus each meter's own enforcement hours.

    Returns ``pole_id, lat, lon, start_hour, end_hour, last_weekday`` (plus
    ``inventory_multi``, the city's "multi_space = Y" flag, which is incomplete)
    where
    ``last_weekday`` is 4 for Mon-Fri and 5 for Mon-Sat (Sunday is clamped to
    Saturday; Sunday payments are too sparse to measure).
    """
    m = pd.read_csv(path, dtype=str)
    out = pd.DataFrame({
        "pole_id": m["pole"],
        "lat": pd.to_numeric(m["latitude"], errors="coerce"),
        "lon": pd.to_numeric(m["longitude"], errors="coerce"),
        "start_hour": m["time_start"].map(_hour),
        "end_hour": m["time_end"].map(_hour),
        "last_weekday": np.where(m["days_in_operation"].str.contains("Fri", na=False), 4, 5),
        "time_limit": m["time_limit"],
        "inventory_multi": m["multi_space"].eq("Y"),
        "configname": m["configname"],
    })
    return out.drop_duplicates("pole_id")


def attach_schedule(poles: pd.DataFrame, meters: pd.DataFrame | None) -> pd.DataFrame:
    """Add start_hour / end_hour / last_weekday / lat / lon to a pole table.

    Poles absent from the meter file get the default hours and no coordinates.
    """
    out = poles.drop(columns=[c for c in ("lat", "lon", "start_hour", "end_hour", "last_weekday")
                              if c in poles.columns])
    if meters is not None:
        out = out.merge(meters.drop(columns=["time_limit", "inventory_multi", "configname"],
                                    errors="ignore"), on="pole_id", how="left")
    for c in ("lat", "lon", "start_hour", "end_hour", "last_weekday"):
        if c not in out:
            out[c] = np.nan
    out["start_hour"] = out["start_hour"].fillna(ENFORCEMENT_START.hour).astype(int)
    out["end_hour"] = out["end_hour"].fillna(ENFORCEMENT_END.hour).astype(int)
    out["last_weekday"] = out["last_weekday"].fillna(max(ENFORCEMENT_WEEKDAYS)).astype(int)
    return out


# --------------------------------------------------------------------------
# 3. Clean
# --------------------------------------------------------------------------

def clean_payments(df: pd.DataFrame, max_hours: float = 12,
                   multi_poles: set[str] | frozenset[str] = frozenset()) -> pd.DataFrame:
    """Parse times, drop unusable rows and merge overlapping paid time per pole.

    Returns one row per *non-overlapping* paid interval with columns
    ``start`` and ``end`` (the paid time that is new, not already covered by an
    earlier payment on the same pole). Poles in ``multi_poles`` are left
    unmerged: overlapping payments there are different cars in different spots.
    """
    out = df.copy()
    out["start"] = pd.to_datetime(out["date_trans_start"], errors="coerce")
    out["end"] = pd.to_datetime(out["date_meter_expire"], errors="coerce")
    out = out.dropna(subset=["start", "end", "pole_id"])
    # Drop zero/negative durations and implausibly long ones.
    dur_h = (out["end"] - out["start"]).dt.total_seconds() / 3600
    out = out[(dur_h > 0) & (dur_h <= max_hours)]

    # Merge overlaps: a payment only contributes time after the latest expiry
    # already seen on that pole.
    out = out.sort_values(["pole_id", "start", "end"])
    multi = out["pole_id"].isin(multi_poles)
    prev_end = (out.groupby("pole_id", observed=True)["end"].cummax()
                   .groupby(out["pole_id"], observed=True).shift())
    merged = out["start"].where(prev_end.isna() | (out["start"] > prev_end), prev_end)
    out["start"] = out["start"].where(multi, merged)
    out = out[out["end"] > out["start"]]
    return out.drop(columns=["date_trans_start", "date_meter_expire"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# 3b. Multi-space poles and spot counts
# --------------------------------------------------------------------------

def identify_multi_space(payments: pd.DataFrame, meters: pd.DataFrame | None = None) -> set[str]:
    """Poles that serve more than one parking spot.

    A pole counts as multi-space if *any* of its payments came from a
    multi-space pay station (``meter_type == "MS"``) or the city inventory flags
    it ``multi_space == "Y"``. Checking only the majority ``meter_type`` is
    wrong: poles like AD-1700N log both ``SS`` and ``MS`` rows, and the inventory
    flag is blank for them.
    """
    multi = set(payments.loc[payments["meter_type"].astype(str) == "MS", "pole_id"].dropna())
    if meters is not None:
        multi |= set(meters.loc[meters["inventory_multi"], "pole_id"])
    return multi & set(payments["pole_id"].dropna())  # only poles in this subset


def estimate_spots(clean: pd.DataFrame, schedule: pd.DataFrame, poles: set[str] | frozenset[str],
                   quantile: float = SPOT_QUANTILE,
                   overrides: dict[str, int] | None = None) -> pd.Series:
    """Estimate the number of spots behind each pole in ``poles``.

    The city publishes no stall counts, so we use how many paid sessions were
    active at once during enforcement hours: the smallest count that covers
    ``quantile`` of the enforced time. Using a quantile rather than the maximum
    keeps a few bad records from inflating the count. Paid sessions can never
    outnumber the real spots, so this is a floor; pass ``overrides`` with the
    true counts when you have them. Every pole gets at least 1.

    ``clean`` must be unmerged (``clean_payments(..., multi_poles=poles)``).
    ``schedule`` needs ``pole_id, start_hour, end_hour, last_weekday``.
    """
    overrides = SPOT_OVERRIDES if overrides is None else overrides
    sch = schedule.set_index("pole_id")[["start_hour", "end_hour", "last_weekday"]]
    out: dict[str, int] = {}
    for pole, g in clean[clean["pole_id"].isin(poles)].groupby("pole_id", observed=True):
        # Sweep over start (+1) and end (-1) events to get concurrent sessions.
        ev = pd.concat([pd.Series(1, index=g["start"].values), pd.Series(-1, index=g["end"].values)])
        ev = ev.groupby(level=0).sum().sort_index().cumsum()
        t = pd.DatetimeIndex(ev.index)
        secs = np.append((t[1:] - t[:-1]).total_seconds(), 0.0)
        s_h, e_h, lw = sch.loc[pole] if pole in sch.index else (ENFORCEMENT_START.hour, ENFORCEMENT_END.hour, 5)
        live = (t.hour >= s_h) & (t.hour < e_h) & (t.dayofweek <= lw)
        w = pd.Series(secs[live], index=ev.values[live]).groupby(level=0).sum().sort_index()
        if w.sum() > 0:
            cdf = w.cumsum() / w.sum()
            out[pole] = int(cdf[cdf >= quantile].index[0])
    res = pd.Series(out, dtype="int64").reindex(list(poles)).fillna(1).clip(lower=1).astype(int)
    for pole, n in overrides.items():
        if pole in res.index:
            res[pole] = n
    return res.rename("spots")


def add_spots(poles: pd.DataFrame, multi_spots: pd.Series) -> pd.DataFrame:
    """Add ``spots`` (1 for single-space poles) and ``multi_space`` columns to a pole table."""
    out = poles.copy()
    out["spots"] = out["pole_id"].map(multi_spots).fillna(1).astype(int)
    out["multi_space"] = out["pole_id"].isin(multi_spots.index)
    return out


# --------------------------------------------------------------------------
# 4. Clip to enforcement hours
# --------------------------------------------------------------------------

def paid_minutes_in_window(clean: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    """Split paid intervals by clock hour and clip to each pole's enforcement hours.

    ``schedule`` needs ``pole_id, start_hour, end_hour, last_weekday`` (see
    ``attach_schedule``). Returns ``pole_id, neighborhood, date, hour, weekday, paid_min``.
    """
    sch = schedule.set_index("pole_id")[["start_hour", "end_hour", "last_weekday"]]
    iv = clean[["pole_id", "neighborhood", "start", "end"]].reset_index(drop=True)
    iv = iv.join(sch, on="pole_id").dropna(subset=["start_hour"])

    # Paid intervals are at most 12h, so they touch at most 2 calendar days.
    pieces = []
    for offset in (0, 1):
        day = iv["start"].dt.normalize() + pd.Timedelta(days=offset)
        w0 = day + pd.to_timedelta(iv["start_hour"], unit="h")
        w1 = day + pd.to_timedelta(iv["end_hour"], unit="h")
        s = iv["start"].where(iv["start"] > w0, w0)
        e = iv["end"].where(iv["end"] < w1, w1)
        keep = (e > s) & (day.dt.dayofweek <= iv["last_weekday"])
        pieces.append(pd.DataFrame({"pole_id": iv["pole_id"][keep], "neighborhood": iv["neighborhood"][keep],
                                    "start": s[keep], "end": e[keep]}))
    seg = pd.concat(pieces, ignore_index=True)

    # Split each segment at hour boundaries.
    rows = []
    first_hour = seg["start"].dt.floor("h")
    for k in range(16):
        h0 = first_hour + pd.Timedelta(hours=k)
        h1 = h0 + pd.Timedelta(hours=1)
        s = seg["start"].where(seg["start"] > h0, h0)
        e = seg["end"].where(seg["end"] < h1, h1)
        m = (e - s).dt.total_seconds() / 60
        keep = m > 0
        if not keep.any():
            break
        rows.append(pd.DataFrame({"pole_id": seg["pole_id"][keep], "neighborhood": seg["neighborhood"][keep],
                                  "date": h0[keep].dt.normalize(), "hour": h0[keep].dt.hour,
                                  "paid_min": m[keep]}))
    hourly = pd.concat(rows, ignore_index=True)
    hourly["weekday"] = hourly["date"].dt.dayofweek
    return (hourly.groupby(["pole_id", "neighborhood", "date", "hour", "weekday"],
                           observed=True, as_index=False)["paid_min"].sum())


# --------------------------------------------------------------------------
# 5. Utilization per pole
# --------------------------------------------------------------------------

def enforcement_days(clean: pd.DataFrame,
                     weekdays: tuple[int, ...] = ENFORCEMENT_WEEKDAYS,
                     min_poles: int = 20) -> pd.DatetimeIndex:
    """Days meters were actually enforced: allowed weekdays with real activity.

    Holidays (when meters are free) show up as days with almost no payments, so
    we keep only days where at least ``min_poles`` poles took a payment.
    """
    day = clean["start"].dt.normalize()
    n = clean.groupby(day)["pole_id"].nunique()
    days = n[n >= min_poles].index
    return days[days.dayofweek.isin(weekdays)]


def utilization_per_pole(hourly: pd.DataFrame, days: pd.DatetimeIndex,
                         poles: pd.DataFrame, span: str = "pole") -> pd.DataFrame:
    """Utilization for every pole, per spot.

    ``poles`` must carry the schedule columns from ``attach_schedule`` and a
    ``spots`` column from ``add_spots``. Available time is spot-minutes: a
    20-spot pole is available 20x as long as a single meter.
    ``span='pole'`` only counts days between a pole's first and last payment, so
    meters installed or removed mid-year are not penalised. ``span='year'``
    counts every enforcement day.
    """
    paid = hourly.groupby("pole_id", observed=True)["paid_min"].sum()
    bounds = hourly.groupby("pole_id", observed=True)["date"].agg(first="min", last="max")

    res = poles.set_index("pole_id").join(paid.rename("paid_min")).join(bounds)
    res["paid_min"] = res["paid_min"].fillna(0)
    dow = np.asarray(days.dayofweek)
    n_days = []
    for f, l, lw in zip(res["first"], res["last"], res["last_weekday"]):
        if span == "year":
            n_days.append(int((dow <= lw).sum()))
        elif pd.isna(f):
            n_days.append(0)
        else:
            n_days.append(int(((days >= f) & (days <= l) & (dow <= lw)).sum()))
    res["days"] = n_days
    res["available_min"] = res["days"] * (res["end_hour"] - res["start_hour"]) * 60 * res["spots"]
    res["utilization"] = (res["paid_min"] / res["available_min"].where(res["available_min"] > 0)).clip(upper=1)
    return res.reset_index()


def pole_info(df: pd.DataFrame) -> pd.DataFrame:
    """One row per pole: neighborhood, block, most common meter type and transaction count."""
    g = df.groupby("pole_id", observed=True)
    return pd.DataFrame({
        "neighborhood": g["neighborhood"].agg(lambda s: s.mode().iat[0]),
        "block": g["sub_area"].agg(lambda s: s.mode().iat[0]),
        "meter_type": g["meter_type"].agg(lambda s: s.astype(str).mode().iat[0]),
        "transactions": g.size(),
        "revenue": g["trans_amt"].sum(),
    }).reset_index()


# --------------------------------------------------------------------------
# 6. Summaries
# --------------------------------------------------------------------------

def summarize(poles: pd.DataFrame, hourly: pd.DataFrame, days: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Neighborhood and weekday-by-hour roll-ups (weighted by spots).

    Rolled up as total paid minutes / total available minutes, so busy poles
    count for what they are rather than as an average of ratios.
    """
    p = poles[poles["available_min"] > 0]
    by_n = p.groupby("neighborhood", as_index=False).agg(
        poles=("pole_id", "size"), spots=("spots", "sum"), paid_min=("paid_min", "sum"), available_min=("available_min", "sum"),
        median_pole=("utilization", "median"), transactions=("transactions", "sum"),
        revenue=("revenue", "sum"))
    by_n["utilization"] = by_n["paid_min"] / by_n["available_min"]

    # Available minutes per (neighborhood, weekday, hour): each pole is available
    # for the hours of its own schedule on every enforcement day of that weekday.
    day_counts = pd.Series(days.dayofweek).value_counts()
    wd = pd.DataFrame({"weekday": day_counts.index, "n_days": day_counts.values})
    grid = p[["pole_id", "neighborhood", "start_hour", "end_hour", "last_weekday", "spots"]].merge(wd, how="cross")
    grid = grid[grid["weekday"] <= grid["last_weekday"]]
    grid = grid.loc[grid.index.repeat((grid["end_hour"] - grid["start_hour"]).astype(int))]
    grid["hour"] = grid["start_hour"] + grid.groupby(level=0).cumcount()
    grid["available_min"] = grid["n_days"] * 60 * grid["spots"]
    avail = grid.groupby(["neighborhood", "weekday", "hour"], as_index=False)["available_min"].sum()

    h = hourly[hourly["pole_id"].isin(set(p["pole_id"]))]
    paid = h.groupby(["neighborhood", "weekday", "hour"], as_index=False)["paid_min"].sum()
    by_wh = avail.merge(paid, how="left", on=["neighborhood", "weekday", "hour"]).fillna({"paid_min": 0})
    by_wh["utilization"] = (by_wh["paid_min"] / by_wh["available_min"]).clip(upper=1)
    return {"neighborhood": by_n, "weekday_hour": by_wh}


def monthly_summary(poles: pd.DataFrame, hourly: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Utilization per month, per neighborhood plus an ``All`` row.

    Uses the same rules as ``utilization_per_pole(span='pole')``: a pole is only
    available on enforcement days between its first and last payment, so meters
    installed or removed mid-year are counted only in the months they were live.
    ``poles`` must be the output of ``utilization_per_pole``. Columns:
    ``month, neighborhood, poles, days, paid_min, available_min, utilization``.
    """
    p = poles[poles["available_min"] > 0].reset_index(drop=True)
    dow = np.asarray(days.dayofweek)
    # poles x days: was this pole live and enforced on this day?
    live = ((days.values[None, :] >= p["first"].values[:, None])
            & (days.values[None, :] <= p["last"].values[:, None])
            & (dow[None, :] <= p["last_weekday"].values[:, None]))
    mins = ((p["end_hour"] - p["start_hour"]) * 60 * p["spots"]).to_numpy()
    month_of_day = days.to_period("M")

    h = hourly[hourly["pole_id"].isin(set(p["pole_id"]))].copy()
    h["month"] = h["date"].dt.to_period("M")
    paid = h.groupby(["neighborhood", "month"], observed=True)["paid_min"].sum()

    rows = []
    for m in month_of_day.unique():
        cols = np.asarray(month_of_day == m)
        n_days = live[:, cols].sum(axis=1)
        avail = n_days * mins
        for nb, idx in p.groupby("neighborhood").groups.items():
            a = avail[idx].sum()
            if a:
                rows.append((str(m), nb, int((n_days[idx] > 0).sum()), int(cols.sum()),
                             float(paid.get((nb, m), 0.0)), float(a)))
    out = pd.DataFrame(rows, columns=["month", "neighborhood", "poles", "days", "paid_min", "available_min"])
    total = out.groupby("month", as_index=False).agg(
        poles=("poles", "sum"), days=("days", "first"),
        paid_min=("paid_min", "sum"), available_min=("available_min", "sum"))
    total["neighborhood"] = "All"
    out = pd.concat([out, total], ignore_index=True)
    out["utilization"] = out["paid_min"] / out["available_min"]
    return out.sort_values(["month", "neighborhood"]).reset_index(drop=True)


def monthly_revenue(payments: pd.DataFrame, poles: pd.DataFrame) -> pd.DataFrame:
    """Dollars paid per month per neighborhood: ``month, neighborhood, revenue, payments``.

    ``payments`` is the Uptown subset (``subset_uptown``); only poles that appear
    in ``poles`` with available time are counted, so totals match ``summarize``.
    Revenue is ``trans_amt`` summed by the month the payment started.
    """
    keep = set(poles.loc[poles["available_min"] > 0, "pole_id"])
    p = payments[payments["pole_id"].isin(keep)]
    month = pd.to_datetime(p["date_trans_start"], errors="coerce").dt.to_period("M").astype(str)
    out = (p.assign(month=month).dropna(subset=["trans_amt"])
            .groupby(["month", "neighborhood"], as_index=False, observed=True)
            .agg(revenue=("trans_amt", "sum"), payments=("trans_amt", "size")))
    return out[out["month"] != "NaT"].sort_values(["month", "neighborhood"]).reset_index(drop=True)


def run_pipeline(payments_csv: str | Path, meters_csv: str | Path | None = None,
                 spot_overrides: dict[str, int] | None = None,
                 spot_quantile: float = SPOT_QUANTILE, **kwargs) -> dict:
    """Convenience wrapper: CSVs in, every intermediate table out."""
    raw = load_payments(payments_csv)
    sub = subset_uptown(raw)
    meters = load_meter_locations(meters_csv) if meters_csv else None
    info = attach_schedule(pole_info(sub), meters)
    multi = identify_multi_space(sub, meters)
    clean = clean_payments(sub, multi_poles=multi)
    spots = estimate_spots(clean, info, multi, spot_quantile, spot_overrides)
    info = add_spots(info, spots)
    hourly = paid_minutes_in_window(clean, info)
    days = enforcement_days(clean)
    poles = utilization_per_pole(hourly, days, info, **kwargs)
    return {"subset": sub, "pole_info": info, "clean": clean, "hourly": hourly,
            "days": days, "poles": poles, "spots": spots,
            "monthly": monthly_summary(poles, hourly, days),
            "revenue_monthly": monthly_revenue(sub, poles),
            **summarize(poles, hourly, days)}


# --------------------------------------------------------------------------
# 7. HTML report
# --------------------------------------------------------------------------

def build_html(poles: pd.DataFrame, summaries: dict[str, pd.DataFrame], days: pd.DatetimeIndex,
               out_path: str | Path, template_path: str | Path | None = None) -> Path:
    """Write a self-contained HTML report (data embedded as JSON; Chart.js via CDN)."""
    template_path = Path(template_path or Path(__file__).with_name("report_template.html"))
    n = summaries["neighborhood"].copy()
    n["order"] = n["neighborhood"].map({k: i for i, k in enumerate(NEIGHBORHOOD_ORDER)})
    n = n.sort_values("order").drop(columns="order")
    p = poles[poles["available_min"] > 0]
    payload = {
        "neighborhood": n.round(4).to_dict("records"),
        "weekday_hour": summaries["weekday_hour"].round(4).to_dict("records"),
        "monthly": summaries["monthly"].round(4).to_dict("records") if "monthly" in summaries else [],
        "revenue_monthly": summaries["revenue_monthly"].round(2).to_dict("records") if "revenue_monthly" in summaries else [],
        "poles": p[["pole_id", "neighborhood", "block", "paid_min", "days", "utilization", "transactions",
                    "lat", "lon", "start_hour", "end_hour", "spots"]].round(5).astype(object)
                  .where(p[["pole_id", "neighborhood", "block", "paid_min", "days", "utilization", "transactions",
                            "lat", "lon", "start_hour", "end_hour", "spots"]].notna(), None).to_dict("records"),
        "meta": {"days": int(len(days)), "from": str(days.min().date()), "to": str(days.max().date()),
                                  "poles": int(len(p)), "spots": int(p["spots"].sum()),
                 "multi_poles": int((p["spots"] > 1).sum()), "order": NEIGHBORHOOD_ORDER,
                 "overall": float(p["paid_min"].sum() / p["available_min"].sum())},
    }
    html = template_path.read_text().replace("/*__DATA__*/null", json.dumps(payload, separators=(",", ":")))
    out_path = Path(out_path)
    out_path.write_text(html)
    return out_path
