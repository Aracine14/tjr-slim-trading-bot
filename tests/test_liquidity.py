"""Tests for liquidity sweep detection."""

from __future__ import annotations

import pandas as pd
import pytest

from tjr_slim.liquidity import detect_liquidity_sweeps


def _make_df(rows: list[dict]) -> pd.DataFrame:
    """Build a minimal OHLCV DataFrame with swing columns."""
    return pd.DataFrame(rows)


def test_bsl_sweep_detected():
    """Price wicks above a prior swing high but closes back below it."""
    df = _make_df(
        [
            {
                "timestamp": "2024-01-01 09:00",
                "open": 98,
                "high": 100,
                "low": 97,
                "close": 99,
                "volume": 1000,
                "swing_high": True,
                "swing_low": False,
            },
            {
                "timestamp": "2024-01-01 09:05",
                "open": 99,
                "high": 102,
                "low": 98,
                "close": 99,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
            },
        ]
    )

    result = detect_liquidity_sweeps(df)

    assert result.iloc[1]["swept_bsl"] == True
    assert result.iloc[1]["swept_ssl"] == False
    assert result.iloc[1]["swept_level"] == 100.0
    assert result.iloc[1]["sweep_direction"] == "bearish"


def test_ssl_sweep_detected():
    """Price wicks below a prior swing low but closes back above it."""
    df = _make_df(
        [
            {
                "timestamp": "2024-01-01 09:00",
                "open": 102,
                "high": 103,
                "low": 100,
                "close": 101,
                "volume": 1000,
                "swing_high": False,
                "swing_low": True,
            },
            {
                "timestamp": "2024-01-01 09:05",
                "open": 101,
                "high": 102,
                "low": 98,
                "close": 101,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
            },
        ]
    )

    result = detect_liquidity_sweeps(df)

    assert result.iloc[1]["swept_ssl"] == True
    assert result.iloc[1]["swept_bsl"] == False
    assert result.iloc[1]["swept_level"] == 100.0
    assert result.iloc[1]["sweep_direction"] == "bullish"


def test_no_bsl_sweep_when_price_closes_above_swing_high():
    """A break-and-close above the swing high is not a liquidity sweep."""
    df = _make_df(
        [
            {
                "timestamp": "2024-01-01 09:00",
                "open": 98,
                "high": 100,
                "low": 97,
                "close": 99,
                "volume": 1000,
                "swing_high": True,
                "swing_low": False,
            },
            {
                "timestamp": "2024-01-01 09:05",
                "open": 99,
                "high": 103,
                "low": 98,
                "close": 102,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
            },
        ]
    )

    result = detect_liquidity_sweeps(df)

    assert result.iloc[1]["swept_bsl"] == False
    assert pd.isna(result.iloc[1]["swept_level"])
    assert result.iloc[1]["sweep_direction"] is None


def test_no_ssl_sweep_when_price_closes_below_swing_low():
    """A break-and-close below the swing low is not a liquidity sweep."""
    df = _make_df(
        [
            {
                "timestamp": "2024-01-01 09:00",
                "open": 102,
                "high": 103,
                "low": 100,
                "close": 101,
                "volume": 1000,
                "swing_high": False,
                "swing_low": True,
            },
            {
                "timestamp": "2024-01-01 09:05",
                "open": 101,
                "high": 102,
                "low": 97,
                "close": 98,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
            },
        ]
    )

    result = detect_liquidity_sweeps(df)

    assert result.iloc[1]["swept_ssl"] == False
    assert pd.isna(result.iloc[1]["swept_level"])
    assert result.iloc[1]["sweep_direction"] is None


def test_no_sweep_when_price_only_touches_level():
    """Touching the level without violating it is not a sweep."""
    df = _make_df(
        [
            {
                "timestamp": "2024-01-01 09:00",
                "open": 98,
                "high": 100,
                "low": 97,
                "close": 99,
                "volume": 1000,
                "swing_high": True,
                "swing_low": False,
            },
            {
                "timestamp": "2024-01-01 09:05",
                "open": 99,
                "high": 100,
                "low": 98,
                "close": 99,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
            },
            {
                "timestamp": "2024-01-01 09:10",
                "open": 102,
                "high": 103,
                "low": 100,
                "close": 101,
                "volume": 1000,
                "swing_high": False,
                "swing_low": True,
            },
            {
                "timestamp": "2024-01-01 09:15",
                "open": 101,
                "high": 102,
                "low": 100,
                "close": 101,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
            },
        ]
    )

    result = detect_liquidity_sweeps(df)

    assert result.iloc[1]["swept_bsl"] == False
    assert result.iloc[3]["swept_ssl"] == False


def test_future_swing_levels_are_not_used():
    """Only swings before the current bar can be swept."""
    df = _make_df(
        [
            {
                "timestamp": "2024-01-01 09:00",
                "open": 99,
                "high": 105,
                "low": 98,
                "close": 99,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
            },
            {
                "timestamp": "2024-01-01 09:05",
                "open": 98,
                "high": 100,
                "low": 97,
                "close": 99,
                "volume": 1000,
                "swing_high": True,
                "swing_low": False,
            },
        ]
    )

    result = detect_liquidity_sweeps(df)

    # Bar 0 cannot sweep bar 1's future swing high at 100.
    assert result.iloc[0]["swept_bsl"] == False
    assert pd.isna(result.iloc[0]["swept_level"])


def test_closest_level_when_multiple_prior_swings_swept():
    """When several levels are swept, store the closest relevant one."""
    df = _make_df(
        [
            {
                "timestamp": "2024-01-01 08:00",
                "open": 95,
                "high": 100,
                "low": 94,
                "close": 98,
                "volume": 1000,
                "swing_high": True,
                "swing_low": False,
            },
            {
                "timestamp": "2024-01-01 08:30",
                "open": 98,
                "high": 105,
                "low": 97,
                "close": 104,
                "volume": 1000,
                "swing_high": True,
                "swing_low": False,
            },
            {
                "timestamp": "2024-01-01 09:00",
                "open": 104,
                "high": 108,
                "low": 102,
                "close": 103,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
            },
        ]
    )

    result = detect_liquidity_sweeps(df)

    assert result.iloc[2]["swept_bsl"] == True
    # Highest swept swing high (closest above the close) is 105.
    assert result.iloc[2]["swept_level"] == 105.0


def test_missing_swing_columns_raises_clear_error():
    df = _make_df(
        [
            {
                "timestamp": "2024-01-01 09:00",
                "open": 98,
                "high": 100,
                "low": 97,
                "close": 99,
                "volume": 1000,
            },
        ]
    )

    with pytest.raises(ValueError, match="Swing columns are required"):
        detect_liquidity_sweeps(df)
