"""Simulated limit order execution for TJR-SLIM."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, replace
from typing import Any

import pandas as pd

VALID_DIRECTIONS = ("long", "short")
VALID_STATUSES = ("pending", "filled", "canceled", "expired")


@dataclass
class SimulatedLimitOrder:
    """Passive limit order for backtesting."""

    order_id: str
    direction: str
    entry_price: float
    stop_loss: float
    tp1_price: float
    tp2_price: float
    contracts: int
    created_at: pd.Timestamp
    status: str = "pending"
    filled_at: pd.Timestamp | None = None
    canceled_at: pd.Timestamp | None = None


def _validate_direction(direction: str) -> str:
    normalized = direction.lower()
    if normalized not in VALID_DIRECTIONS:
        raise ValueError("direction must be 'long' or 'short'.")
    return normalized


def _validate_positive_price(name: str, price: float) -> None:
    if price <= 0:
        raise ValueError(f"{name} must be greater than 0.")


def _validate_order_prices(
    direction: str,
    entry_price: float,
    stop_loss: float,
    tp1_price: float,
    tp2_price: float,
) -> None:
    for name, price in (
        ("entry_price", entry_price),
        ("stop_loss", stop_loss),
        ("tp1_price", tp1_price),
        ("tp2_price", tp2_price),
    ):
        _validate_positive_price(name, price)

    if direction == "long":
        if not (stop_loss < entry_price < tp1_price <= tp2_price):
            raise ValueError(
                "Long orders require stop_loss < entry_price < tp1_price <= tp2_price."
            )
    else:
        if not (stop_loss > entry_price > tp1_price >= tp2_price):
            raise ValueError(
                "Short orders require stop_loss > entry_price > tp1_price >= tp2_price."
            )


def _candle_timestamp(candle: pd.Series | dict[str, Any]) -> pd.Timestamp:
    if isinstance(candle, pd.Series):
        return pd.Timestamp(candle["timestamp"])
    return pd.Timestamp(candle["timestamp"])


def _candle_high(candle: pd.Series | dict[str, Any]) -> float:
    if isinstance(candle, pd.Series):
        return float(candle["high"])
    return float(candle["high"])


def _candle_low(candle: pd.Series | dict[str, Any]) -> float:
    if isinstance(candle, pd.Series):
        return float(candle["low"])
    return float(candle["low"])


def create_limit_order(
    direction: str,
    entry_price: float,
    stop_loss: float,
    tp1_price: float,
    tp2_price: float,
    contracts: int,
    created_at: pd.Timestamp,
    order_id: str | None = None,
) -> SimulatedLimitOrder:
    """Create a validated pending limit order."""
    normalized_direction = _validate_direction(direction)

    if contracts <= 0:
        raise ValueError("contracts must be greater than 0.")

    _validate_order_prices(
        normalized_direction,
        entry_price,
        stop_loss,
        tp1_price,
        tp2_price,
    )

    return SimulatedLimitOrder(
        order_id=order_id or str(uuid.uuid4()),
        direction=normalized_direction,
        entry_price=entry_price,
        stop_loss=stop_loss,
        tp1_price=tp1_price,
        tp2_price=tp2_price,
        contracts=contracts,
        created_at=pd.Timestamp(created_at),
        status="pending",
    )


def check_order_fill(
    order: SimulatedLimitOrder,
    candle: pd.Series | dict[str, Any],
) -> SimulatedLimitOrder:
    """Return the order, marking it filled if price trades through the limit."""
    if order.status != "pending":
        return order

    fill_time = _candle_timestamp(candle)

    if order.direction == "long" and _candle_low(candle) <= order.entry_price:
        return replace(
            order,
            status="filled",
            filled_at=fill_time,
        )

    if order.direction == "short" and _candle_high(candle) >= order.entry_price:
        return replace(
            order,
            status="filled",
            filled_at=fill_time,
        )

    return order


def cancel_order(
    order: SimulatedLimitOrder,
    canceled_at: pd.Timestamp,
) -> SimulatedLimitOrder:
    """Cancel a pending order."""
    if order.status != "pending":
        return order

    return replace(
        order,
        status="canceled",
        canceled_at=pd.Timestamp(canceled_at),
    )


def simulate_order_until_filled_or_expired(
    order: SimulatedLimitOrder,
    candles: pd.DataFrame,
    max_bars_to_fill: int | None = None,
) -> SimulatedLimitOrder:
    """Walk forward through candles until the order fills, expires, or runs out of bars."""
    if max_bars_to_fill is not None and max_bars_to_fill < 1:
        raise ValueError("max_bars_to_fill must be at least 1 when provided.")

    current = order
    bars_checked = 0

    for _, candle in candles.iterrows():
        if current.status != "pending":
            break

        current = check_order_fill(current, candle)
        if current.status == "filled":
            break

        bars_checked += 1
        if max_bars_to_fill is not None and bars_checked >= max_bars_to_fill:
            current = replace(current, status="expired")
            break

    return current
