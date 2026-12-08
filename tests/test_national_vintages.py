"""Offline tests for src.national_vintages (no network: Delphi is a fake ``get``)."""

import pandas as pd
import pytest

from src import national_vintages as nv


def _payload(rows, result=1):
    return {"result": result, "message": "ok", "epidata": rows}


def test_window_spans_year_end():
    assert nv.window(202603) == "202549-202603"


def test_fetch_one_parses_and_keeps_holes_empty():
    rows = [{"geo_value": "1001", "time_value": 202540, "value": 1.5, "issue": 202541}]
    frame = nv.fetch_one("pct_ed_visits_influenza", 202541, get=lambda p: _payload(rows))
    assert frame["geo_value"].tolist() == ["01001"]
    assert frame["time_value"].iloc[0] == pd.Timestamp("2025-09-28")

    hole = nv.fetch_one("pct_ed_visits_influenza", 202541, get=lambda p: {"result": -2})
    assert hole.empty


def test_fetch_one_refuses_truncated_answer():
    with pytest.raises(RuntimeError):
        nv.fetch_one("pct_ed_visits_influenza", 202541, get=lambda p: _payload([], result=2))


def test_fetch_is_resumable(tmp_path):
    calls = []

    def get(params):
        calls.append((params["signal"], params["as_of"]))
        return {"result": -2}

    assert nv.fetch(202540, 202541, root=tmp_path, get=get, wait=lambda s: None) == 6
    assert nv.fetch(202540, 202541, root=tmp_path, get=get, wait=lambda s: None) == 0
    assert calls[0][1] == 202541                     # newest week first
    assert len(calls) == 6


def test_to_hsa_keeps_one_value_and_counts_disagreement():
    counties = pd.DataFrame({"fips": ["29510", "29189", "17031"], "hsa": ["1", "1", "2"],
                             "state": ["29", "29", "17"]})
    week, as_of = pd.Timestamp("2025-12-21"), pd.Timestamp("2026-01-03")
    long = pd.DataFrame({"geo_value": ["29510", "29189", "17031", "99999"],
                         "time_value": [week] * 4, "value": [5.0, 5.0, 3.0, 9.0],
                         "as_of": [as_of] * 4, "column": ["ed_flu"] * 4})
    out, stats = nv._to_hsa(long, counties)
    assert sorted(out["hsa"]) == ["1", "2"]          # St. Louis city + County count once
    assert stats["unmapped_counties"] == 1
    assert stats["hsa_values_with_disagreeing_counties"] == 0

    long.loc[1, "value"] = 6.0
    _, stats = nv._to_hsa(long, counties)
    assert stats["hsa_values_with_disagreeing_counties"] == 1
