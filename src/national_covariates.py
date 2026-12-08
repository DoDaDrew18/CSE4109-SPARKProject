"""Weather and air quality for every Health Service Area, for the national backtest.

Team decisions (2026-11-09), alongside ``src.national_vintages``:

* **Weather:** NOAA nClimGrid-Daily county averages (daily mean/min/max
  temperature in deg C, precipitation in mm), lower 48 only, no humidity.
  Bulk monthly files, no key, no rate limit.
* **Air quality:** Open-Meteo's CAMS model (PM2.5, ozone), the same source as
  ``src.ingest_airquality``, at **one point per HSA**: its population-weighted
  center (one request per HSA per calendar year keeps us inside the free tier).
* **Counties -> HSA:** population-weighted (Census PEP, ``src.spatial.shapes``).
* **Point in time:** neither source is vintaged (nClimGrid's preliminary days
  are rescaled later; CAMS forecasts become analyses), so as in
  ``src.ingest_airquality`` a day counts only 7 days after it ends. The weekly
  tables carry ``available_on`` = week end + 7 days; join on ``as_of >= available_on``.

    python -m src.national_covariates weather     # ~10 min -> data/hsa_weather_weekly.parquet
    python -m src.national_covariates air         # slow, resumable -> raw/openmeteo_aq/
    python -m src.national_covariates air-build   # -> data/hsa_air_weekly.parquet
"""

from __future__ import annotations

import argparse
import io
import logging
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.ingest_airquality import AQ_API, HOURLY, _parse
from src.national_vintages import hsa_map
from src.snapshot import SnapshotStore

log = logging.getLogger(__name__)

AVAILABILITY_LAG_DAYS = 7
START = date(2024, 1, 1)
NCLIMGRID = "https://www.ncei.noaa.gov/data/nclimgrid-daily/access/averages"
WX_VARS = ("tavg", "tmin", "tmax", "prcp")
WX_CACHE = Path("raw/nclimgrid")
AQ_CACHE = Path("raw/openmeteo_aq")
_UA = {"User-Agent": "CSE4109-SPARK/national-covariates"}


# -- geography -------------------------------------------------------------

def hsa_geography(store: SnapshotStore) -> pd.DataFrame:
    """Counties with HSA id, population, centroid, and weight within the HSA."""
    from src.spatial.shapes import load_counties     # geopandas only when needed
    shapes = load_counties(resolution="20m")
    counties = hsa_map(store).merge(
        pd.DataFrame(shapes[["fips", "population", "lat", "lon"]]), on="fips", how="left")
    counties["population"] = counties["population"].astype("float").fillna(0.0)
    return counties


def hsa_centers(counties: pd.DataFrame) -> pd.DataFrame:
    """Population-weighted center of each HSA (plain mean if no population)."""
    def center(group):
        located = group.dropna(subset=["lat", "lon"])
        w = located["population"].to_numpy()
        w = w if w.sum() > 0 else np.ones(len(located))
        return pd.Series({"lat": np.average(located["lat"], weights=w),
                          "lon": np.average(located["lon"], weights=w),
                          "population": group["population"].sum(), "counties": len(group)})
    return counties.groupby("hsa").apply(center, include_groups=False).reset_index()


def weighted_to_hsa(daily: pd.DataFrame, counties: pd.DataFrame, columns) -> pd.DataFrame:
    """County daily values -> HSA daily values, weights renormalized over counties with data."""
    merged = daily.merge(counties[["fips", "hsa", "population"]], on="fips", how="inner")
    out = []
    for column in columns:
        part = merged.dropna(subset=[column])
        weight = part["population"].where(part["population"] > 0, 1.0)
        agg = (part.assign(wx=part[column] * weight, w=weight)
               .groupby(["hsa", "date"])[["wx", "w"]].sum())
        out.append((agg["wx"] / agg["w"]).rename(column))
    return pd.concat(out, axis=1).reset_index()


def weekly(daily: pd.DataFrame, means=(), sums=()) -> pd.DataFrame:
    """Daily HSA values -> MMWR weeks (Sun-Sat), with the 7-day availability date."""
    frame = daily.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["week_end"] = frame["date"] + pd.to_timedelta((5 - frame["date"].dt.weekday) % 7, unit="D")
    agg = {c: "mean" for c in means} | {c: lambda s: s.sum(min_count=1) for c in sums}
    out = frame.groupby(["hsa", "week_end"]).agg(agg)
    out["n_days"] = frame.groupby(["hsa", "week_end"])[(list(means) + list(sums))[0]].count()
    out = out.reset_index()
    out["available_on"] = out["week_end"] + pd.Timedelta(days=AVAILABILITY_LAG_DAYS)
    return out


# -- weather: NOAA nClimGrid-Daily county averages ---------------------------

def _months(start: date, end: date):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def _nclimgrid_file(var: str, year: int, month: int, today: date, root: Path) -> Path:
    """Cached monthly county file; the newest two months are always re-downloaded."""
    recent = (today.year * 12 + today.month) - (year * 12 + month) <= 1
    for kind in ("scaled", "prelim"):
        name = f"{var}-{year}{month:02d}-cty-{kind}.csv"
        path = root / name
        if path.exists() and not recent:
            return path
        resp = requests.get(f"{NCLIMGRID}/{year}/{name}", timeout=120, headers=_UA)
        if resp.status_code == 404:
            continue
        resp.raise_for_status()
        root.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resp.content)
        return path
    raise FileNotFoundError(f"nClimGrid {var} {year}-{month:02d}: no scaled or prelim file")


# nClimGrid's county ids use NCEI's alphabetical state codes (Missouri = 23,
# New Mexico = 29), not Census FIPS (Missouri = 29). Joining on the raw id
# silently puts New Mexico weather on Missouri counties, so the state comes
# from the abbreviation in the name ("MO: St. Louis County") instead.
# DC is listed as 18511; its FIPS is 11001.
STATE_FIPS = {
    "AL": "01", "AZ": "04", "AR": "05", "CA": "06", "CO": "08", "CT": "09", "DE": "10",
    "DC": "11", "FL": "12", "GA": "13", "ID": "16", "IL": "17", "IN": "18", "IA": "19",
    "KS": "20", "KY": "21", "LA": "22", "ME": "23", "MD": "24", "MA": "25", "MI": "26",
    "MN": "27", "MS": "28", "MO": "29", "MT": "30", "NE": "31", "NV": "32", "NH": "33",
    "NJ": "34", "NM": "35", "NY": "36", "NC": "37", "ND": "38", "OH": "39", "OK": "40",
    "OR": "41", "PA": "42", "RI": "44", "SC": "45", "SD": "46", "TN": "47", "TX": "48",
    "UT": "49", "VT": "50", "VA": "51", "WA": "53", "WV": "54", "WI": "55", "WY": "56",
}


def nclimgrid_fips(ncei_id: pd.Series, name: pd.Series) -> pd.Series:
    """NCEI county id + "ST: Name" -> Census FIPS."""
    state = name.str.split(":").str[0].str.strip().map(STATE_FIPS)
    county = ncei_id.str.zfill(5).str[2:].where(state != "11", "001")
    return state + county


def parse_nclimgrid(text: str) -> pd.DataFrame:
    """One monthly county file -> long rows (fips, date, var, value)."""
    raw = pd.read_csv(io.StringIO(text), header=None, dtype={1: str, 2: str}, skipinitialspace=True)
    raw[1] = nclimgrid_fips(raw[1], raw[2])
    days = raw.columns[6:]
    long = raw.melt(id_vars=[1, 3, 4, 5], value_vars=days, var_name="day", value_name="value")
    long["day"] = long["day"] - 5
    long["date"] = pd.to_datetime(dict(year=long[3], month=long[4], day=long["day"]), errors="coerce")
    long = long.dropna(subset=["date"])
    long["value"] = pd.to_numeric(long["value"], errors="coerce").where(lambda v: v > -999)
    return pd.DataFrame({"fips": long[1], "date": long["date"],
                         "var": long[5].str.lower(), "value": long["value"]})


def weather(store: SnapshotStore, end: date | None = None, root: Path = WX_CACHE,
            out: Path = Path("data/hsa_weather_weekly.parquet")) -> dict:
    end = end or date.today()
    parts = [parse_nclimgrid(_nclimgrid_file(v, y, m, end, root).read_text())
             for v in WX_VARS for y, m in _months(START, end)]
    long = pd.concat(parts, ignore_index=True)
    daily = long.pivot_table(index=["fips", "date"], columns="var", values="value").reset_index()
    counties = hsa_geography(store)
    hsa_daily = weighted_to_hsa(daily, counties, WX_VARS)
    table = weekly(hsa_daily, means=("tavg", "tmin", "tmax"), sums=("prcp",))
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    return {"county_days": len(daily), "weather_counties": daily["fips"].nunique(),
            "cdc_counties_without_weather": int((~counties["fips"].isin(daily["fips"])).sum()),
            "hsas": table["hsa"].nunique(), "weeks": table["week_end"].nunique(),
            "newest_day": str(hsa_daily["date"].max().date()), "rows": len(table)}


# -- air quality: Open-Meteo CAMS at each HSA's population-weighted center ----

def _aq_path(hsa: str, year: int, root: Path) -> Path:
    return root / f"hsa={hsa}" / f"year={year}.parquet"


def air(store: SnapshotStore, end: date | None = None, root: Path = AQ_CACHE,
        get=requests.get, wait=time.sleep, pause: float = 1.0) -> int:
    """Fetch PM2.5/ozone per HSA per year. Resumable; past years are cached for good,
    the current year is re-fetched on each run. A 429 backs off and retries."""
    end = end or date.today()
    centers = hsa_centers(hsa_geography(store))
    todo = [(r, y) for r in centers.itertuples() for y in range(START.year, end.year + 1)
            if y == end.year or not _aq_path(r.hsa, y, root).exists()]
    log.info("%d requests to make", len(todo))
    for n, (row, year) in enumerate(todo, 1):
        lo, hi = date(year, 1, 1), min(date(year, 12, 31), end)
        backoff = 60
        while True:
            try:
                resp = get(AQ_API, params={"latitude": f"{row.lat:.4f}", "longitude": f"{row.lon:.4f}",
                                           "hourly": ",".join(HOURLY), "start_date": lo.isoformat(),
                                           "end_date": hi.isoformat(), "timezone": "auto"},
                           timeout=90, headers=_UA)
            except (requests.Timeout, requests.ConnectionError) as exc:
                log.warning("HSA %s %d: %s; retrying in %ds", row.hsa, year, type(exc).__name__, backoff)
                wait(backoff)
                backoff = min(backoff * 2, 3600)
                continue
            if resp.status_code != 429:
                break
            log.warning("429 from Open-Meteo (%s); sleeping %ds", resp.text[:80], backoff)
            wait(backoff)
            backoff = min(backoff * 2, 3600)
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("error"):
            raise ValueError(f"Open-Meteo HSA {row.hsa} {year}: {payload.get('reason')}")
        daily = _parse(payload, row.hsa).rename(columns={"fips": "hsa"})
        path = _aq_path(row.hsa, year, root)
        path.parent.mkdir(parents=True, exist_ok=True)
        daily.to_parquet(path, index=False)
        if n % 50 == 0 or n == len(todo):
            log.info("[%d/%d] HSA %s %d: %d days", n, len(todo), row.hsa, year, len(daily))
        wait(pause)
    return len(todo)


def air_build(root: Path = AQ_CACHE, out: Path = Path("data/hsa_air_weekly.parquet")) -> dict:
    daily = pd.concat([pd.read_parquet(p) for p in sorted(root.glob("hsa=*/year=*.parquet"))],
                      ignore_index=True)
    table = weekly(daily, means=("pm25", "ozone"))
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    return {"hsas": table["hsa"].nunique(), "weeks": table["week_end"].nunique(),
            "newest_day": str(pd.to_datetime(daily["date"]).max().date()), "rows": len(table)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Weather and air quality per HSA.")
    parser.add_argument("step", choices=["weather", "air", "air-build"])
    parser.add_argument("--store", default="raw/snapshots")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M")
    store = SnapshotStore(args.store)
    if args.step == "weather":
        result = weather(store)
    elif args.step == "air":
        result = {"requests": air(store)}
    else:
        result = air_build()
    for key, value in result.items():
        print(f"{key:<32} {value}")


if __name__ == "__main__":
    main()
