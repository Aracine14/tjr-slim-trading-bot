"""Premium / discount value filter for TJR-SLIM."""

from __future__ import annotations

import pandas as pd

from tjr_slim.market_structure import get_prior_swing_highs, get_prior_swing_lows

REQUIRED_SWING_COLUMNS = ("swing_high", "swing_low")
REQUIRED_FVG_COLUMNS = ("bullish_fvg", "bearish_fvg", "fvg_low", "fvg_high")


def _validate_columns(df: pd.DataFrame) -> None:
    """Raise if required swing or FVG columns are missing."""
    missing_swing = [col for col in REQUIRED_SWING_COLUMNS if col not in df.columns]
    if missing_swing:
        raise ValueError(
            "Swing columns are required for the value filter. "
            f"Missing columns: {', '.join(missing_swing)}."
        )

    missing_fvg = [col for col in REQUIRED_FVG_COLUMNS if col not in df.columns]
    if missing_fvg:
        raise ValueError(
            "FVG columns are required for the value filter. "
            f"Missing columns: {', '.join(missing_fvg)}."
        )


def get_dealing_range(
    df: pd.DataFrame,
    current_index: int,
) -> tuple[float | None, float | None]:
    """Return (range_high, range_low) from the most recent prior swings."""
    prior_highs = get_prior_swing_highs(df, current_index)
    prior_lows = get_prior_swing_lows(df, current_index)

    range_high = prior_highs[-1][1] if prior_highs else None
    range_low = prior_lows[-1][1] if prior_lows else None
    return range_high, range_low


def calculate_equilibrium(range_high: float | None, range_low: float | None) -> float | None:
    """Return the dealing-range midpoint, or None when the range is incomplete."""
    if range_high is None or range_low is None:
        return None
    return (range_high + range_low) / 2


def get_fvg_entry_price(
    bullish_fvg: bool,
    bearish_fvg: bool,
    fvg_low: float,
    fvg_high: float,
) -> float | None:
    """Return the proximal FVG entry price for the active gap."""
    if bullish_fvg:
        return fvg_high
    if bearish_fvg:
        return fvg_low
    return None


def apply_value_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Add premium/discount filter columns to a copy of the DataFrame.

    Dealing range uses the most recent prior swing high and swing low.
    Bullish FVG entry = fvg_high (must be below equilibrium to pass).
    Bearish FVG entry = fvg_low (must be above equilibrium to pass).

    New columns:
        range_high, range_low, equilibrium, entry_price (float or NaN)
        in_discount, in_premium, value_filter_passed (bool)
    """
    _validate_columns(df)

    result = df.copy()
    n = len(result)

    range_highs: list[float] = [float("nan")] * n
    range_lows: list[float] = [float("nan")] * n
    equilibriums: list[float] = [float("nan")] * n
    entry_prices: list[float] = [float("nan")] * n
    in_discount = [False] * n
    in_premium = [False] * n
    value_filter_passed = [False] * n

    for i in range(n):
        row = result.iloc[i]
        rh, rl = get_dealing_range(result, i)
        equilibrium = calculate_equilibrium(rh, rl)

        if rh is not None:
            range_highs[i] = rh
        if rl is not None:
            range_lows[i] = rl
        if equilibrium is not None:
            equilibriums[i] = equilibrium

        bullish_fvg = bool(row["bullish_fvg"])
        bearish_fvg = bool(row["bearish_fvg"])
        entry = get_fvg_entry_price(
            bullish_fvg=bullish_fvg,
            bearish_fvg=bearish_fvg,
            fvg_low=float(row["fvg_low"]),
            fvg_high=float(row["fvg_high"]),
        )

        if entry is not None:
            entry_prices[i] = entry

        if entry is None or equilibrium is None:
            continue

        if entry < equilibrium:
            in_discount[i] = True
        elif entry > equilibrium:
            in_premium[i] = True

        if bullish_fvg and entry < equilibrium:
            value_filter_passed[i] = True
        elif bearish_fvg and entry > equilibrium:
            value_filter_passed[i] = True

    result["range_high"] = range_highs
    result["range_low"] = range_lows
    result["equilibrium"] = equilibriums
    result["entry_price"] = entry_prices
    result["in_discount"] = in_discount
    result["in_premium"] = in_premium
    result["value_filter_passed"] = value_filter_passed

    return result
