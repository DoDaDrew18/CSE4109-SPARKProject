"""Offline tests for src.national_covariates."""

import pandas as pd

from src import national_covariates as nc


def test_nclimgrid_ids_map_to_census_fips_not_ncei_state_codes():
    ids = pd.Series(["23189", "29001", "18511", "01001"])
    names = pd.Series(["MO: St. Louis County", "NM: Bernalillo", "DC: District of Columbia",
                       "AL: Autauga"])
    assert nc.nclimgrid_fips(ids, names).tolist() == ["29189", "35001", "11001", "01001"]


def test_parse_nclimgrid_drops_missing_days_and_fake_dates():
    line = "cty,23189,MO: St. Louis County,2026,2,TAVG,  1.50,  -999.99," + ",".join(["  2.0"] * 29)
    frame = nc.parse_nclimgrid(line)
    assert set(frame["fips"]) == {"29189"}
    assert frame["date"].max() == pd.Timestamp("2026-02-28")   # no Feb 29-31
    assert frame["value"].isna().sum() == 1


def test_weighted_to_hsa_uses_population_and_skips_missing():
    counties = pd.DataFrame({"fips": ["a", "b", "c"], "hsa": ["1", "1", "1"],
                             "population": [300.0, 100.0, 600.0]})
    day = pd.Timestamp("2026-01-05")
    daily = pd.DataFrame({"fips": ["a", "b", "c"], "date": [day] * 3,
                          "tavg": [10.0, 20.0, float("nan")]})
    out = nc.weighted_to_hsa(daily, counties, ["tavg"])
    assert out["tavg"].iloc[0] == 12.5                     # (300*10 + 100*20) / 400


def test_weekly_uses_mmwr_weeks_and_a_seven_day_lag():
    days = pd.date_range("2026-01-04", "2026-01-10")       # Sunday .. Saturday
    daily = pd.DataFrame({"hsa": "1", "date": days, "prcp": 1.0, "tavg": range(7)})
    out = nc.weekly(daily, means=("tavg",), sums=("prcp",))
    assert len(out) == 1
    row = out.iloc[0]
    assert row["week_end"] == pd.Timestamp("2026-01-10")
    assert row["available_on"] == pd.Timestamp("2026-01-17")
    assert (row["tavg"], row["prcp"], row["n_days"]) == (3.0, 7.0, 7)
