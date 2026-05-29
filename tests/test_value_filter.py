"""Tests for premium / discount value filter."""

from __future__ import annotations

import pandas as pd
import pytest

from tjr_slim.value_filter import apply_value_filter, calculate_equilibrium, get_fvg_entry_price


def _make_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _base_row(**overrides) -> dict:
    row = {
        "timestamp": "2024-01-01 09:00",
        "open": 90.0,
        "high": 100.0,
        "low": 80.0,
        "close": 95.0,
        "volume": 1000,
        "swing_high": False,
        "swing_low": False,
        "bullish_fvg": False,
        "bearish_fvg": False,
        "fvg_low": float("nan"),
        "fvg_high": float("nan"),
    }
    row.update(overrides)
    return row


def test_equilibrium_is_calculated_correctly():
    df = _make_df(
        [
            _base_row(timestamp="t0", swing_high=True, high=100.0),
            _base_row(timestamp="t1"),
            _base_row(timestamp="t2", swing_low=True, low=80.0),
            _base_row(timestamp="t3"),
        ]
    )

    result = apply_value_filter(df)

    assert result.iloc[3]["range_high"] == 100.0
    assert result.iloc[3]["range_low"] == 80.0
    assert result.iloc[3]["equilibrium"] == 90.0
    assert calculate_equilibrium(100.0, 80.0) == 90.0


def test_bullish_fvg_below_equilibrium_passes():
    df = _make_df(
        [
            _base_row(timestamp="t0", swing_high=True, high=100.0),
            _base_row(timestamp="t1", swing_low=True, low=80.0),
            _base_row(
                timestamp="t2",
                bullish_fvg=True,
                fvg_low=82.0,
                fvg_high=85.0,
            ),
        ]
    )

    result = apply_value_filter(df)

    assert result.iloc[2]["entry_price"] == 85.0
    assert result.iloc[2]["in_discount"] == True
    assert result.iloc[2]["in_premium"] == False
    assert result.iloc[2]["value_filter_passed"] == True


def test_bullish_fvg_above_equilibrium_fails():
    df = _make_df(
        [
            _base_row(timestamp="t0", swing_high=True, high=100.0),
            _base_row(timestamp="t1", swing_low=True, low=80.0),
            _base_row(
                timestamp="t2",
                bullish_fvg=True,
                fvg_low=92.0,
                fvg_high=95.0,
            ),
        ]
    )

    result = apply_value_filter(df)

    assert result.iloc[2]["entry_price"] == 95.0
    assert result.iloc[2]["in_premium"] == True
    assert result.iloc[2]["value_filter_passed"] == False


def test_bearish_fvg_above_equilibrium_passes():
    df = _make_df(
        [
            _base_row(timestamp="t0", swing_high=True, high=100.0),
            _base_row(timestamp="t1", swing_low=True, low=80.0),
            _base_row(
                timestamp="t2",
                bearish_fvg=True,
                fvg_low=95.0,
                fvg_high=98.0,
            ),
        ]
    )

    result = apply_value_filter(df)

    assert result.iloc[2]["entry_price"] == 95.0
    assert result.iloc[2]["in_premium"] == True
    assert result.iloc[2]["in_discount"] == False
    assert result.iloc[2]["value_filter_passed"] == True


def test_bearish_fvg_below_equilibrium_fails():
    df = _make_df(
        [
            _base_row(timestamp="t0", swing_high=True, high=100.0),
            _base_row(timestamp="t1", swing_low=True, low=80.0),
            _base_row(
                timestamp="t2",
                bearish_fvg=True,
                fvg_low=85.0,
                fvg_high=88.0,
            ),
        ]
    )

    result = apply_value_filter(df)

    assert result.iloc[2]["entry_price"] == 85.0
    assert result.iloc[2]["in_discount"] == True
    assert result.iloc[2]["value_filter_passed"] == False


def test_missing_range_data_fails_safely():
    df = _make_df(
        [
            _base_row(timestamp="t0", swing_high=True, high=100.0),
            _base_row(
                timestamp="t1",
                bullish_fvg=True,
                fvg_low=82.0,
                fvg_high=85.0,
            ),
        ]
    )

    result = apply_value_filter(df)

    assert pd.isna(result.iloc[1]["range_low"])
    assert pd.isna(result.iloc[1]["equilibrium"])
    assert result.iloc[1]["value_filter_passed"] == False


def test_entry_price_for_bullish_and_bearish_fvg():
    assert get_fvg_entry_price(True, False, 80.0, 85.0) == 85.0
    assert get_fvg_entry_price(False, True, 95.0, 98.0) == 95.0
    assert get_fvg_entry_price(False, False, 80.0, 85.0) is None


def test_no_fvg_on_row_fails_filter():
    df = _make_df(
        [
            _base_row(timestamp="t0", swing_high=True, high=100.0),
            _base_row(timestamp="t1", swing_low=True, low=80.0),
            _base_row(timestamp="t2"),
        ]
    )

    result = apply_value_filter(df)

    assert pd.isna(result.iloc[2]["entry_price"])
    assert result.iloc[2]["value_filter_passed"] == False


def test_missing_swing_columns_raises_clear_error():
    df = _make_df(
        [
            {
                "timestamp": "2024-01-01 09:00",
                "open": 90.0,
                "high": 100.0,
                "low": 80.0,
                "close": 95.0,
                "volume": 1000,
                "bullish_fvg": False,
                "bearish_fvg": False,
                "fvg_low": float("nan"),
                "fvg_high": float("nan"),
            },
        ]
    )

    with pytest.raises(ValueError, match="Swing columns are required"):
        apply_value_filter(df)


def test_missing_fvg_columns_raises_clear_error():
    df = _make_df(
        [
            {
                "timestamp": "2024-01-01 09:00",
                "open": 90.0,
                "high": 100.0,
                "low": 80.0,
                "close": 95.0,
                "volume": 1000,
                "swing_high": True,
                "swing_low": False,
            },
        ]
    )

    with pytest.raises(ValueError, match="FVG columns are required"):
        apply_value_filter(df)
