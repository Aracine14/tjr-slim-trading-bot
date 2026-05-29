"""Fair Value Gap (FVG) detection for TJR-SLIM."""

from __future__ import annotations

import pandas as pd

REQUIRED_OHLC_COLUMNS = ("open", "high", "low", "close")


def _validate_ohlc_columns(df: pd.DataFrame) -> None:
    """Raise if required OHLC columns are missing."""
    missing = [col for col in REQUIRED_OHLC_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            "OHLC columns are required for FVG detection. "
            f"Missing columns: {', '.join(missing)}."
        )


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate simple rolling Average True Range (ATR)."""
    _validate_ohlc_columns(df)

    if period < 1:
        raise ValueError("ATR period must be at least 1.")

    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    return true_range.rolling(window=period, min_periods=period).mean()


def is_displacement_candle(
    open_price: float,
    high: float,
    low: float,
    close: float,
    atr: float,
    body_atr_multiplier: float = 1.5,
    body_range_ratio: float = 0.6,
) -> bool:
    """Return True if the candle qualifies as a displacement candle."""
    if pd.isna(atr) or atr <= 0:
        return False

    body = abs(close - open_price)
    candle_range = high - low
    if candle_range <= 0:
        return False

    return body >= body_atr_multiplier * atr and body >= body_range_ratio * candle_range


def detect_fvg(
    df: pd.DataFrame,
    atr_period: int = 14,
    body_atr_multiplier: float = 1.5,
    body_range_ratio: float = 0.6,
) -> pd.DataFrame:
    """Detect 3-candle Fair Value Gaps and add FVG columns to a DataFrame copy.

    Pattern uses candle 1 (i-2), candle 2 (i-1), candle 3 (i):
        Bullish FVG: candle 1 high < candle 3 low, with displacement on candle 2.
        Bearish FVG: candle 1 low > candle 3 high, with displacement on candle 2.

    New columns:
        bullish_fvg, bearish_fvg, displacement_candle (bool)
        fvg_low, fvg_high, fvg_midpoint (float or NaN)
        fvg_direction ("bullish", "bearish", or None)
    """
    _validate_ohlc_columns(df)

    result = df.copy()
    n = len(result)
    atr = calculate_atr(result, period=atr_period)

    displacement_candle = [False] * n
    bullish_fvg = [False] * n
    bearish_fvg = [False] * n
    fvg_low: list[float] = [float("nan")] * n
    fvg_high: list[float] = [float("nan")] * n
    fvg_midpoint: list[float] = [float("nan")] * n
    fvg_direction: list[str | None] = [None] * n

    for i in range(n):
        row = result.iloc[i]
        displacement_candle[i] = is_displacement_candle(
            open_price=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            atr=float(atr.iloc[i]),
            body_atr_multiplier=body_atr_multiplier,
            body_range_ratio=body_range_ratio,
        )

    for i in range(2, n):
        if not displacement_candle[i - 1]:
            continue

        candle_1 = result.iloc[i - 2]
        candle_3 = result.iloc[i]

        c1_high = float(candle_1["high"])
        c1_low = float(candle_1["low"])
        c3_high = float(candle_3["high"])
        c3_low = float(candle_3["low"])

        if c1_high < c3_low:
            zone_low = c1_high
            zone_high = c3_low
            bullish_fvg[i] = True
            fvg_low[i] = zone_low
            fvg_high[i] = zone_high
            fvg_midpoint[i] = (zone_low + zone_high) / 2
            fvg_direction[i] = "bullish"
        elif c1_low > c3_high:
            zone_low = c3_high
            zone_high = c1_low
            bearish_fvg[i] = True
            fvg_low[i] = zone_low
            fvg_high[i] = zone_high
            fvg_midpoint[i] = (zone_low + zone_high) / 2
            fvg_direction[i] = "bearish"

    result["displacement_candle"] = displacement_candle
    result["bullish_fvg"] = bullish_fvg
    result["bearish_fvg"] = bearish_fvg
    result["fvg_low"] = fvg_low
    result["fvg_high"] = fvg_high
    result["fvg_midpoint"] = fvg_midpoint
    result["fvg_direction"] = pd.Series(fvg_direction, dtype="object")

    return result
