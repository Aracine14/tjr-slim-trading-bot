"""Tests for Fair Value Gap detection."""

from __future__ import annotations

import pandas as pd
import pytest

from tjr_slim.fvg import calculate_atr, detect_fvg, is_displacement_candle


def _make_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _flat_bars(count: int, high: float = 10.0, low: float = 0.0) -> list[dict]:
    """Build identical-range bars to stabilize ATR for displacement tests."""
    bars = []
    for i in range(count):
        bars.append(
            {
                "timestamp": f"2024-01-01 {9 + i:02d}:00",
                "open": 5.0,
                "high": high,
                "low": low,
                "close": 5.0,
                "volume": 1000,
            }
        )
    return bars


def test_calculate_atr_uses_simple_rolling_mean():
    df = _make_df(_flat_bars(20))

    atr = calculate_atr(df, period=14)

    # True range is 10 on every bar, so ATR(14) should be 10 once warmed up.
    assert pd.isna(atr.iloc[12])
    assert atr.iloc[13] == pytest.approx(10.0)
    assert atr.iloc[19] == pytest.approx(10.0)


def test_is_displacement_candle_rules():
    assert is_displacement_candle(
        open_price=0.0,
        high=10.0,
        low=0.0,
        close=8.0,
        atr=4.0,
    )
    assert not is_displacement_candle(
        open_price=0.0,
        high=10.0,
        low=0.0,
        close=2.0,
        atr=4.0,
    )


def test_bullish_fvg_detected_with_displacement():
    bars = _flat_bars(16)
    bars.append(
        {
            "timestamp": "2024-01-01 25:00",
            "open": 5.0,
            "high": 10.0,
            "low": 0.0,
            "close": 5.0,
            "volume": 1000,
        }
    )
    bars.append(
        {
            "timestamp": "2024-01-01 26:00",
            "open": 0.0,
            "high": 20.0,
            "low": 0.0,
            "close": 18.0,
            "volume": 1000,
        }
    )
    bars.append(
        {
            "timestamp": "2024-01-01 27:00",
            "open": 18.0,
            "high": 30.0,
            "low": 12.0,
            "close": 28.0,
            "volume": 1000,
        }
    )

    result = detect_fvg(_make_df(bars))
    fvg_index = len(bars) - 1

    assert result.iloc[fvg_index]["bullish_fvg"] == True
    assert result.iloc[fvg_index]["bearish_fvg"] == False
    assert result.iloc[fvg_index]["fvg_direction"] == "bullish"
    assert result.iloc[fvg_index - 1]["displacement_candle"] == True


def test_bearish_fvg_detected_with_displacement():
    bars = _flat_bars(16)
    bars.append(
        {
            "timestamp": "2024-01-01 25:00",
            "open": 15.0,
            "high": 20.0,
            "low": 12.0,
            "close": 15.0,
            "volume": 1000,
        }
    )
    bars.append(
        {
            "timestamp": "2024-01-01 26:00",
            "open": 19.0,
            "high": 20.0,
            "low": 0.0,
            "close": 1.0,
            "volume": 1000,
        }
    )
    bars.append(
        {
            "timestamp": "2024-01-01 27:00",
            "open": 2.0,
            "high": 8.0,
            "low": -5.0,
            "close": 0.0,
            "volume": 1000,
        }
    )

    result = detect_fvg(_make_df(bars))
    fvg_index = len(bars) - 1

    assert result.iloc[fvg_index]["bearish_fvg"] == True
    assert result.iloc[fvg_index]["bullish_fvg"] == False
    assert result.iloc[fvg_index]["fvg_direction"] == "bearish"


def test_no_fvg_when_candles_overlap():
    bars = _flat_bars(16)
    bars.extend(
        [
            {
                "timestamp": "2024-01-01 25:00",
                "open": 5.0,
                "high": 12.0,
                "low": 0.0,
                "close": 5.0,
                "volume": 1000,
            },
            {
                "timestamp": "2024-01-01 26:00",
                "open": 0.0,
                "high": 20.0,
                "low": 0.0,
                "close": 18.0,
                "volume": 1000,
            },
            {
                "timestamp": "2024-01-01 27:00",
                "open": 18.0,
                "high": 11.0,
                "low": 9.0,
                "close": 10.0,
                "volume": 1000,
            },
        ]
    )

    result = detect_fvg(_make_df(bars))
    fvg_index = len(bars) - 1

    # Candle 1 high (12) is not below candle 3 low (9).
    assert result.iloc[fvg_index]["bullish_fvg"] == False
    assert result.iloc[fvg_index]["bearish_fvg"] == False
    assert result.iloc[fvg_index]["fvg_direction"] is None


def test_fvg_rejected_without_displacement():
    bars = _flat_bars(16)
    bars.extend(
        [
            {
                "timestamp": "2024-01-01 25:00",
                "open": 5.0,
                "high": 10.0,
                "low": 0.0,
                "close": 5.0,
                "volume": 1000,
            },
            {
                "timestamp": "2024-01-01 26:00",
                "open": 4.9,
                "high": 5.1,
                "low": 4.8,
                "close": 5.0,
                "volume": 1000,
            },
            {
                "timestamp": "2024-01-01 27:00",
                "open": 18.0,
                "high": 30.0,
                "low": 12.0,
                "close": 28.0,
                "volume": 1000,
            },
        ]
    )

    result = detect_fvg(_make_df(bars))
    fvg_index = len(bars) - 1

    assert result.iloc[fvg_index - 1]["displacement_candle"] == False
    assert result.iloc[fvg_index]["bullish_fvg"] == False
    assert pd.isna(result.iloc[fvg_index]["fvg_low"])


def test_bullish_fvg_zone_boundaries_and_midpoint():
    bars = _flat_bars(16)
    bars.extend(
        [
            {
                "timestamp": "2024-01-01 25:00",
                "open": 5.0,
                "high": 10.0,
                "low": 0.0,
                "close": 5.0,
                "volume": 1000,
            },
            {
                "timestamp": "2024-01-01 26:00",
                "open": 0.0,
                "high": 20.0,
                "low": 0.0,
                "close": 18.0,
                "volume": 1000,
            },
            {
                "timestamp": "2024-01-01 27:00",
                "open": 18.0,
                "high": 30.0,
                "low": 15.0,
                "close": 28.0,
                "volume": 1000,
            },
        ]
    )

    result = detect_fvg(_make_df(bars))
    fvg_index = len(bars) - 1

    assert result.iloc[fvg_index]["fvg_low"] == 10.0
    assert result.iloc[fvg_index]["fvg_high"] == 15.0
    assert result.iloc[fvg_index]["fvg_midpoint"] == 12.5


def test_bearish_fvg_zone_boundaries_and_midpoint():
    bars = _flat_bars(16)
    bars.extend(
        [
            {
                "timestamp": "2024-01-01 25:00",
                "open": 5.0,
                "high": 20.0,
                "low": 12.0,
                "close": 15.0,
                "volume": 1000,
            },
            {
                "timestamp": "2024-01-01 26:00",
                "open": 19.0,
                "high": 20.0,
                "low": 0.0,
                "close": 1.0,
                "volume": 1000,
            },
            {
                "timestamp": "2024-01-01 27:00",
                "open": 2.0,
                "high": 8.0,
                "low": -5.0,
                "close": 0.0,
                "volume": 1000,
            },
        ]
    )

    result = detect_fvg(_make_df(bars))
    fvg_index = len(bars) - 1

    assert result.iloc[fvg_index]["fvg_low"] == 8.0
    assert result.iloc[fvg_index]["fvg_high"] == 12.0
    assert result.iloc[fvg_index]["fvg_midpoint"] == 10.0


def test_missing_ohlc_columns_raises_clear_error():
    df = _make_df(
        [
            {
                "timestamp": "2024-01-01 09:00",
                "high": 10,
                "low": 0,
                "close": 5,
                "volume": 1000,
            },
        ]
    )

    with pytest.raises(ValueError, match="OHLC columns are required"):
        detect_fvg(df)
