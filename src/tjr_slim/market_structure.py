"""Market structure detection for TJR-SLIM.

Swing highs/lows are expected on the DataFrame (from swing detection or manual
labels). This module detects BOS and CHOCH events from candle closes.
"""

from __future__ import annotations

import pandas as pd

REQUIRED_SWING_COLUMNS = ("swing_high", "swing_low")

StructureBias = str | None  # "bullish", "bearish", or None


def _validate_swing_columns(df: pd.DataFrame) -> None:
    """Raise if swing_high / swing_low columns are missing."""
    missing = [col for col in REQUIRED_SWING_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            "Swing columns are required for BOS/CHOCH detection. "
            f"Missing columns: {', '.join(missing)}. "
            "Add swing_high and swing_low before running structure detection."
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


def _most_recent_broken_swing_high(
    close: float,
    prior_swing_highs: list[tuple[int, float]],
    buffer: float,
) -> float | None:
    """Return the level of the most recent prior swing high broken by close."""
    broken_level: float | None = None
    for _, level in prior_swing_highs:
        if close > level + buffer:
            broken_level = level
    return broken_level


def _most_recent_broken_swing_low(
    close: float,
    prior_swing_lows: list[tuple[int, float]],
    buffer: float,
) -> float | None:
    """Return the level of the most recent prior swing low broken by close."""
    broken_level: float | None = None
    for _, level in prior_swing_lows:
        if close < level - buffer:
            broken_level = level
    return broken_level


def _has_recent_sell_side_sweep(df: pd.DataFrame, current_index: int, lookback: int) -> bool:
    """True if swept_ssl occurred within the lookback window (inclusive)."""
    if "swept_ssl" not in df.columns:
        return False

    start = max(0, current_index - lookback + 1)
    for i in range(start, current_index + 1):
        if bool(df.iloc[i]["swept_ssl"]):
            return True
    return False


def _has_recent_buy_side_sweep(df: pd.DataFrame, current_index: int, lookback: int) -> bool:
    """True if swept_bsl occurred within the lookback window (inclusive)."""
    if "swept_bsl" not in df.columns:
        return False

    start = max(0, current_index - lookback + 1)
    for i in range(start, current_index + 1):
        if bool(df.iloc[i]["swept_bsl"]):
            return True
    return False


def detect_bos_choch(
    df: pd.DataFrame,
    buffer: float = 0.0,
    sweep_lookback: int = 3,
) -> pd.DataFrame:
    """Detect BOS and CHOCH events and add structure columns to a DataFrame copy.

    Breaks use the candle close (body), not wicks:
        bullish break: close > prior_swing_high + buffer
        bearish break: close < prior_swing_low - buffer

    New columns:
        bullish_bos, bearish_bos, bullish_choch, bearish_choch (bool)
        structure_break_level (float or NaN)
        structure_event (str or None)
    """
    _validate_swing_columns(df)

    if sweep_lookback < 1:
        raise ValueError("sweep_lookback must be at least 1.")

    result = df.copy()
    n = len(result)

    bullish_bos = [False] * n
    bearish_bos = [False] * n
    bullish_choch = [False] * n
    bearish_choch = [False] * n
    structure_break_level: list[float] = [float("nan")] * n
    structure_event: list[str | None] = [None] * n

    bias: StructureBias = None

    for i in range(n):
        row = result.iloc[i]
        close = float(row["close"])

        prior_highs = get_prior_swing_highs(result, i)
        prior_lows = get_prior_swing_lows(result, i)

        broken_high = _most_recent_broken_swing_high(close, prior_highs, buffer)
        broken_low = _most_recent_broken_swing_low(close, prior_lows, buffer)

        current_bias = bias
        event: str | None = None
        break_level = float("nan")

        if broken_high is not None:
            break_level = broken_high
            if current_bias == "bearish" or _has_recent_sell_side_sweep(
                result, i, sweep_lookback
            ):
                bullish_choch[i] = True
                event = "bullish_choch"
            else:
                bullish_bos[i] = True
                event = "bullish_bos"
            bias = "bullish"

        if broken_low is not None:
            break_level = broken_low
            if current_bias == "bullish" or _has_recent_buy_side_sweep(
                result, i, sweep_lookback
            ):
                bearish_choch[i] = True
                event = "bearish_choch"
            else:
                bearish_bos[i] = True
                event = "bearish_bos"
            bias = "bearish"

        if event is not None:
            structure_break_level[i] = break_level
            structure_event[i] = event

    result["bullish_bos"] = bullish_bos
    result["bearish_bos"] = bearish_bos
    result["bullish_choch"] = bullish_choch
    result["bearish_choch"] = bearish_choch
    result["structure_break_level"] = structure_break_level
    result["structure_event"] = pd.Series(structure_event, dtype="object")

    return result
