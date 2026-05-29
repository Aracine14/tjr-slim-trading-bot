"""Liquidity sweep detection for TJR-SLIM.

Detects buy-side (BSL) and sell-side (SSL) liquidity sweeps using prior swing
highs and swing lows marked on the DataFrame (typically from market_structure).
"""

from __future__ import annotations

import pandas as pd

REQUIRED_SWING_COLUMNS = ("swing_high", "swing_low")


def _validate_swing_columns(df: pd.DataFrame) -> None:
    """Raise if swing_high / swing_low columns are missing."""
    missing = [col for col in REQUIRED_SWING_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            "Swing columns are required for liquidity sweep detection. "
            f"Missing columns: {', '.join(missing)}. "
            "Run market structure detection first to add swing_high and swing_low."
        )


def get_prior_swing_highs(df: pd.DataFrame, current_index: int) -> list[tuple[int, float]]:
    """Return (bar_index, high_price) for each swing high before current_index."""
    prior: list[tuple[int, float]] = []
    for i in range(current_index):
        if bool(df.iloc[i]["swing_high"]):
            prior.append((i, float(df.iloc[i]["high"])))
    return prior


def get_prior_swing_lows(df: pd.DataFrame, current_index: int) -> list[tuple[int, float]]:
    """Return (bar_index, low_price) for each swing low before current_index."""
    prior: list[tuple[int, float]] = []
    for i in range(current_index):
        if bool(df.iloc[i]["swing_low"]):
            prior.append((i, float(df.iloc[i]["low"])))
    return prior


def _detect_bsl_sweep(
    candle_high: float,
    candle_close: float,
    prior_swing_highs: list[tuple[int, float]],
) -> tuple[bool, float]:
    """Detect buy-side liquidity sweep; return (swept, closest_level)."""
    swept_levels: list[float] = []
    for _, level in prior_swing_highs:
        if candle_high > level and candle_close < level:
            swept_levels.append(level)

    if not swept_levels:
        return False, float("nan")

    # Highest prior swing high swept = closest relevant level above the close.
    closest_level = max(swept_levels)
    return True, closest_level


def _detect_ssl_sweep(
    candle_low: float,
    candle_close: float,
    prior_swing_lows: list[tuple[int, float]],
) -> tuple[bool, float]:
    """Detect sell-side liquidity sweep; return (swept, closest_level)."""
    swept_levels: list[float] = []
    for _, level in prior_swing_lows:
        if candle_low < level and candle_close > level:
            swept_levels.append(level)

    if not swept_levels:
        return False, float("nan")

    # Lowest prior swing low swept = closest relevant level below the close.
    closest_level = min(swept_levels)
    return True, closest_level


def detect_liquidity_sweeps(df: pd.DataFrame) -> pd.DataFrame:
    """Add liquidity sweep columns to a copy of the OHLCV DataFrame.

    New columns:
        swept_bsl: True when buy-side liquidity was swept on this bar.
        swept_ssl: True when sell-side liquidity was swept on this bar.
        swept_level: Price of the closest swept swing level, or NaN.
        sweep_direction: "bearish" (BSL), "bullish" (SSL), or None.
    """
    _validate_swing_columns(df)

    result = df.copy()
    n = len(result)

    swept_bsl = [False] * n
    swept_ssl = [False] * n
    swept_level: list[float] = [float("nan")] * n
    sweep_direction: list[str | None] = [None] * n

    for i in range(n):
        row = result.iloc[i]
        candle_high = float(row["high"])
        candle_low = float(row["low"])
        candle_close = float(row["close"])

        prior_highs = get_prior_swing_highs(result, i)
        prior_lows = get_prior_swing_lows(result, i)

        bsl, bsl_level = _detect_bsl_sweep(candle_high, candle_close, prior_highs)
        ssl, ssl_level = _detect_ssl_sweep(candle_low, candle_close, prior_lows)

        swept_bsl[i] = bsl
        swept_ssl[i] = ssl

        if bsl and ssl:
            # Both sweeps on one bar: keep the level/direction for the BSL sweep.
            swept_level[i] = bsl_level
            sweep_direction[i] = "bearish"
        elif bsl:
            swept_level[i] = bsl_level
            sweep_direction[i] = "bearish"
        elif ssl:
            swept_level[i] = ssl_level
            sweep_direction[i] = "bullish"

    result["swept_bsl"] = swept_bsl
    result["swept_ssl"] = swept_ssl
    result["swept_level"] = swept_level
    result["sweep_direction"] = sweep_direction

    return result
