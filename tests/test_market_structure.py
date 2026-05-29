"""Tests for BOS and CHOCH detection."""

from __future__ import annotations

import pandas as pd
import pytest

from tjr_slim.market_structure import detect_bos_choch


def _make_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_bullish_bos_requires_close_above_swing_high():
    """Bullish BOS needs a body close above the prior swing high."""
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
                "close": 101,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
            },
            {
                "timestamp": "2024-01-01 09:10",
                "open": 100,
                "high": 105,
                "low": 99,
                "close": 104,
                "volume": 1000,
                "swing_high": True,
                "swing_low": False,
            },
            {
                "timestamp": "2024-01-01 09:15",
                "open": 104,
                "high": 108,
                "low": 103,
                "close": 106,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
            },
        ]
    )

    result = detect_bos_choch(df)

    # First break with no prior bias is classified as BOS.
    assert result.iloc[1]["bullish_bos"] == True
    assert result.iloc[1]["bullish_choch"] == False
    assert result.iloc[1]["structure_event"] == "bullish_bos"
    assert result.iloc[1]["structure_break_level"] == 100.0

    # Second break while bias is already bullish is another BOS.
    assert result.iloc[3]["bullish_bos"] == True
    assert result.iloc[3]["bullish_choch"] == False
    assert result.iloc[3]["structure_event"] == "bullish_bos"
    assert result.iloc[3]["structure_break_level"] == 105.0


def test_bearish_bos_requires_close_below_swing_low():
    """Bearish BOS needs a body close below the prior swing low."""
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
                "close": 99,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
            },
            {
                "timestamp": "2024-01-01 09:10",
                "open": 100,
                "high": 101,
                "low": 95,
                "close": 96,
                "volume": 1000,
                "swing_high": False,
                "swing_low": True,
            },
            {
                "timestamp": "2024-01-01 09:15",
                "open": 96,
                "high": 97,
                "low": 92,
                "close": 93,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
            },
        ]
    )

    result = detect_bos_choch(df)

    assert result.iloc[1]["bearish_bos"] == True
    assert result.iloc[1]["bearish_choch"] == False
    assert result.iloc[1]["structure_event"] == "bearish_bos"
    assert result.iloc[1]["structure_break_level"] == 100.0

    assert result.iloc[3]["bearish_bos"] == True
    assert result.iloc[3]["structure_event"] == "bearish_bos"
    assert result.iloc[3]["structure_break_level"] == 95.0


def test_wick_only_break_does_not_count():
    """A wick beyond the level without a confirming close is not a break."""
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
                "close": 99.5,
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
                "low": 99,
                "close": 100.5,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
            },
        ]
    )

    result = detect_bos_choch(df)

    assert result.iloc[1]["bullish_bos"] == False
    assert result.iloc[1]["bullish_choch"] == False
    assert result.iloc[1]["structure_event"] is None
    assert pd.isna(result.iloc[1]["structure_break_level"])

    assert result.iloc[3]["bearish_bos"] == False
    assert result.iloc[3]["bearish_choch"] == False


def test_bullish_choch_after_bearish_context():
    """Closing above a swing high after bearish bias is a bullish CHOCH."""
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
                "close": 99,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
            },
            {
                "timestamp": "2024-01-01 09:10",
                "open": 98,
                "high": 100,
                "low": 97,
                "close": 99,
                "volume": 1000,
                "swing_high": True,
                "swing_low": False,
            },
            {
                "timestamp": "2024-01-01 09:15",
                "open": 99,
                "high": 102,
                "low": 98,
                "close": 101,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
            },
        ]
    )

    result = detect_bos_choch(df)

    assert result.iloc[1]["bearish_bos"] == True
    assert result.iloc[3]["bullish_choch"] == True
    assert result.iloc[3]["bullish_bos"] == False
    assert result.iloc[3]["structure_event"] == "bullish_choch"
    assert result.iloc[3]["structure_break_level"] == 100.0


def test_bearish_choch_after_bullish_context():
    """Closing below a swing low after bullish bias is a bearish CHOCH."""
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
                "close": 101,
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
                "low": 97,
                "close": 99,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
            },
        ]
    )

    result = detect_bos_choch(df)

    assert result.iloc[1]["bullish_bos"] == True
    assert result.iloc[3]["bearish_choch"] == True
    assert result.iloc[3]["bearish_bos"] == False
    assert result.iloc[3]["structure_event"] == "bearish_choch"
    assert result.iloc[3]["structure_break_level"] == 100.0


def test_bullish_choch_after_recent_ssl_sweep():
    """A recent sell-side sweep can qualify the next bullish break as CHOCH."""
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
                "close": 99.5,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
                "swept_ssl": True,
            },
            {
                "timestamp": "2024-01-01 09:10",
                "open": 99,
                "high": 102,
                "low": 98,
                "close": 101,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
                "swept_ssl": False,
            },
        ]
    )

    result = detect_bos_choch(df)

    assert result.iloc[2]["bullish_choch"] == True
    assert result.iloc[2]["bullish_bos"] == False
    assert result.iloc[2]["structure_event"] == "bullish_choch"


def test_buffer_requires_close_beyond_level_plus_buffer():
    """Buffer shifts the minimum close required for a valid break."""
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
                "high": 101,
                "low": 98,
                "close": 100.05,
                "volume": 1000,
                "swing_high": False,
                "swing_low": False,
            },
        ]
    )

    without_buffer = detect_bos_choch(df, buffer=0.0)
    with_buffer = detect_bos_choch(df, buffer=0.1)

    assert without_buffer.iloc[1]["bullish_bos"] == True
    assert with_buffer.iloc[1]["bullish_bos"] == False
    assert with_buffer.iloc[1]["structure_event"] is None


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
        detect_bos_choch(df)
