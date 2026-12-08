"""What every US Health Service Area looked like on each past date, for a national backtest.

Scope, decided by the team on 2026-11-09: score the nowcast on the whole US, one
row per Health Service Area (HSA), not on the 7 study counties. NSSP's county
values are HSA values copied to each county in the HSA (St. Louis city and
County, Cook and DuPage), so scoring counties would count one number many times.

Two steps, from the repo root:

    python -m src.national_vintages fetch    # Delphi -> raw/delphi_national/ (resumable)
    python -m src.national_vintages build    # -> data/hsa_week.parquet

``fetch`` asks Delphi, for every epiweek W from 202416 (first archived issue) to
202638 (Delphi stopped after 2026-09-22), for all counties' values of the 8 weeks
ending at W *as of W*: what was public that Saturday. That window covers lags
0-7, enough for the gradient-boosting features (three prior weeks) and for
first prints that came a few weeks late. One request per signal per week
(381 in all); anonymous Delphi allows 60 requests an hour and at most two
ranged parameters, so the run paces itself at one request per 61 s (~6.5 h).
With ``DELPHI_API_KEY`` set it paces at 1 s. Each answer is cached as one file,
so an interrupted run resumes where it stopped. Newest weeks go first.

``build`` maps counties to HSAs with the CDC table's ``hsa_nci_id`` (latest
``cdc_nssp_*`` snapshot), keeps one value per HSA-week-vintage (and counts any
county that disagrees with its HSA), appends our own CDC vintages after the
Delphi cutoff, and attaches each HSA-week's first print and final value (the
latest CDC vintage). Columns mirror ``data/county_week.parquet`` with ``hsa``
in place of ``fips``.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from datetime import timedelta
from pathlib import Path

import pandas as pd
import requests

from src.backfill_nssp import FIRST_ARCHIVED_EPIWEEK, RateLimited, epiweek_of, epiweeks, issue_for
from src.ingest_nssp import API, LIVE_SIGNALS, _UA, mmwr_week_start
from src.snapshot import SnapshotStore

log = logging.getLogger(__name__)

LAST_DELPHI_EPIWEEK = 202638          # Delphi's covidcast API stopped after 2026-09-22
WINDOW_WEEKS = 8                      # lags 0..7 in each vintage
CACHE = Path("raw/delphi_national")
OUT = Path("data/hsa_week.parquet")
SIGNAL_COLUMN = {"pct_ed_visits_covid": "ed_covid", "pct_ed_visits_influenza": "ed_flu",
                 "pct_ed_visits_rsv": "ed_rsv"}
CDC_SOURCE = {"pct_ed_visits_covid": "cdc_nssp_covid", "pct_ed_visits_influenza": "cdc_nssp_influenza",
              "pct_ed_visits_rsv": "cdc_nssp_rsv"}
ED_COLUMNS = tuple(SIGNAL_COLUMN.values())


# -- fetch -----------------------------------------------------------------

def window(week: int) -> str:
    """The Delphi time range of the WINDOW_WEEKS weeks ending at ``week``."""
    first = epiweek_of(mmwr_week_start(week) - timedelta(weeks=WINDOW_WEEKS - 1))
    return f"{first}-{week}"


def cache_path(signal: str, week: int, root: Path = CACHE) -> Path:
    return root / signal / f"asof={week}.parquet"


def _get(params: dict) -> dict:
    key = os.environ.get("DELPHI_API_KEY")
    if key:
        params = {**params, "api_key": key}
    response = requests.get(API, params=params, timeout=180, headers=_UA)
    if response.status_code == 429:
        raise RateLimited(float(response.headers.get("retry-after", 3600)))
    if response.status_code == 401:
        raise RuntimeError(f"Delphi refused the query (401): {response.text[:200]}")
    response.raise_for_status()
    return response.json()


def fetch_one(signal: str, week: int, get=_get) -> pd.DataFrame:
    """All counties' values for the window ending at ``week``, as public at ``week``."""
    payload = get({"data_source": "nssp", "signal": signal, "time_type": "week",
                   "geo_type": "county", "geo_values": "*", "time_values": window(week),
                   "as_of": week})
    columns = ["geo_value", "time_value", "value", "delphi_issue"]
    if payload.get("result") == -2:           # archive hole: nothing public that week
        return pd.DataFrame(columns=columns)
    if payload.get("result") != 1:            # 2 = truncated; never accept a partial answer
        raise RuntimeError(f"{signal} as_of {week}: {payload.get('message')}")
    raw = pd.DataFrame(payload["epidata"])
    return pd.DataFrame({
        "geo_value": raw["geo_value"].astype(str).str.zfill(5),
        "time_value": raw["time_value"].map(mmwr_week_start).map(pd.Timestamp),
        "value": pd.to_numeric(raw["value"], errors="coerce"),
        "delphi_issue": raw["issue"].astype("int64"),
    })


def fetch(start: int = FIRST_ARCHIVED_EPIWEEK, end: int = LAST_DELPHI_EPIWEEK,
          root: Path = CACHE, get=_get, wait=time.sleep, pause: float | None = None) -> int:
    """Fill the cache, newest weeks first. Returns the number of requests made."""
    pause = pause if pause is not None else (1.0 if os.environ.get("DELPHI_API_KEY") else 61.0)
    todo = [(s, w) for w in reversed(epiweeks(start, end)) for s in LIVE_SIGNALS
            if not cache_path(s, w, root).exists()]
    log.info("%d requests to make (pause %.0fs)", len(todo), pause)
    for n, (signal, week) in enumerate(todo, 1):
        backoff = 60
        while True:
            try:
                frame = fetch_one(signal, week, get)
                break
            except RateLimited as exc:
                log.warning("%s; sleeping", exc)
                wait(exc.retry_after + 5)
            except (requests.Timeout, requests.ConnectionError) as exc:
                # Wi-Fi drops and sleep/wake show up as DNS or connection errors;
                # wait and retry rather than lose an overnight run.
                log.warning("%s as_of %s: %s; retrying in %ds", signal, week, type(exc).__name__, backoff)
                wait(backoff)
                backoff = min(backoff * 2, 1800)
        path = cache_path(signal, week, root)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        log.info("[%d/%d] %s as_of %s: %d rows", n, len(todo), signal, week, len(frame))
        if n < len(todo):
            wait(pause)
    return len(todo)


# -- build -----------------------------------------------------------------

def hsa_map(store: SnapshotStore) -> pd.DataFrame:
    """County FIPS -> HSA id and state FIPS, from the latest CDC vintage."""
    source = CDC_SOURCE["pct_ed_visits_influenza"]
    latest = store.path_for(source, store.available_issues(source)[-1])
    frame = pd.read_parquet(latest, columns=["geo_value", "hsa_nci_id"]).drop_duplicates("geo_value")
    return frame.rename(columns={"geo_value": "fips", "hsa_nci_id": "hsa"}).assign(
        hsa=lambda d: d["hsa"].astype(str), state=lambda d: d["fips"].str[:2])


def _delphi_long(root: Path) -> pd.DataFrame:
    parts = []
    for signal, column in SIGNAL_COLUMN.items():
        for path in sorted((root / signal).glob("asof=*.parquet")):
            frame = pd.read_parquet(path)
            if frame.empty:
                continue
            week = int(path.stem.split("=")[1])
            parts.append(frame.assign(as_of=issue_for(week), column=column))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _cdc_long(store: SnapshotStore, after: pd.Timestamp) -> pd.DataFrame:
    """Our own CDC vintages issued after the Delphi cutoff, same window."""
    parts = []
    for signal, source in CDC_SOURCE.items():
        for issue in store.available_issues(source):
            if issue <= after:
                continue
            frame = pd.read_parquet(store.path_for(source, issue),
                                    columns=["geo_value", "time_value", "value"])
            newest = frame["time_value"].max()
            frame = frame[frame["time_value"] > newest - pd.Timedelta(weeks=WINDOW_WEEKS)]
            parts.append(frame.assign(as_of=pd.Timestamp(issue), column=SIGNAL_COLUMN[signal]))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _to_hsa(long: pd.DataFrame, counties: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One value per (HSA, week, vintage, signal), plus disagreement counts."""
    merged = long.merge(counties, left_on="geo_value", right_on="fips", how="left")
    unmapped = merged["hsa"].isna()
    merged = merged[~unmapped & merged["value"].notna()]
    keys = ["hsa", "state", "time_value", "as_of", "column"]
    grouped = merged.groupby(keys, sort=False)["value"]
    out = grouped.first().reset_index()
    spread = grouped.agg(lambda v: v.max() - v.min())
    stats = {"county_rows": len(long), "unmapped_counties": int(long.loc[unmapped, "geo_value"].nunique()),
             "hsa_values": len(out), "hsa_values_with_disagreeing_counties": int((spread > 0.005).sum())}
    return out, stats


def _wide(hsa_long: pd.DataFrame) -> pd.DataFrame:
    wide = (hsa_long.pivot_table(index=["hsa", "state", "time_value", "as_of"], columns="column",
                                 values="value", aggfunc="first")
            .reindex(columns=list(ED_COLUMNS)).reset_index())
    wide.columns.name = None
    return wide


def build(store: SnapshotStore, root: Path = CACHE, out: Path = OUT) -> dict:
    counties = hsa_map(store)
    long = pd.concat([_delphi_long(root), _cdc_long(store, issue_for(LAST_DELPHI_EPIWEEK))],
                     ignore_index=True)
    hsa_long, stats = _to_hsa(long, counties)
    table = _wide(hsa_long)
    table["week_end"] = table["time_value"] + pd.Timedelta(days=6)
    # Weeks back from the as-of date, rounded up: on a Saturday as-of the week
    # ending that day is lag 0 and the week before is lag 1, as in src.align;
    # a Thursday CDC pull sees the week that ended 5 days earlier as lag 1.
    table["lag"] = -(-(table["as_of"] - table["week_end"]).dt.days // 7)
    table["ed_resp"] = table[list(ED_COLUMNS)].sum(axis=1, min_count=len(ED_COLUMNS))

    # First print = the earliest vintage we hold that has the week. For weeks
    # that ended before our first vintage it is unknowable, so left missing.
    # first_lag is kept: a late first print can be CDC's delay or a vintage we
    # never saved (Delphi stopped 2026-09-22; Oct 3/17/24/31 were never pulled).
    first = (table.dropna(subset=["ed_resp"]).sort_values("as_of")
             .drop_duplicates(["hsa", "week_end"])[["hsa", "week_end", "ed_resp", "lag"]]
             .rename(columns={"ed_resp": "ed_resp_first", "lag": "first_lag"}))
    first = first[first["week_end"] >= table["as_of"].min()]
    final_long, _ = _to_hsa(_cdc_long_all(store), counties)
    final = _wide(final_long).assign(week_end=lambda d: d["time_value"] + pd.Timedelta(days=6))
    final["ed_resp_final"] = final[list(ED_COLUMNS)].sum(axis=1, min_count=len(ED_COLUMNS))
    table = (table.merge(first, on=["hsa", "week_end"], how="left")
             .merge(final[["hsa", "week_end", "ed_resp_final"]], on=["hsa", "week_end"], how="left"))
    table = table.drop(columns="time_value").sort_values(["hsa", "as_of", "week_end"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    stats.update(rows=len(table), hsas=table["hsa"].nunique(), vintages=table["as_of"].nunique(),
                 first_print_at_lag1=round(float((first["first_lag"] == 1).mean()), 3))
    return stats


def _cdc_long_all(store: SnapshotStore) -> pd.DataFrame:
    """Every week of the latest CDC vintage: the 'final' values we score against."""
    parts = []
    for signal, source in CDC_SOURCE.items():
        issue = store.available_issues(source)[-1]
        frame = pd.read_parquet(store.path_for(source, issue), columns=["geo_value", "time_value", "value"])
        parts.append(frame.assign(as_of=pd.Timestamp(issue), column=SIGNAL_COLUMN[signal]))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="National HSA-level NSSP vintages.")
    parser.add_argument("step", choices=["fetch", "build"])
    parser.add_argument("--store", default="raw/snapshots")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M")
    if args.step == "fetch":
        print(f"{fetch()} requests made")
    else:
        for key, value in build(SnapshotStore(args.store)).items():
            print(f"{key:<40} {value}")


if __name__ == "__main__":
    main()
