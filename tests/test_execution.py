"""Tests for simulated limit order execution."""

from __future__ import annotations

import pandas as pd
import pytest

from tjr_slim.execution import (
    SimulatedLimitOrder,
    cancel_order,
    check_order_fill,
    create_limit_order,
    simulate_order_until_filled_or_expired,
)

TS = pd.Timestamp("2024-01-01 09:00:00")


def _long_order(**kwargs) -> SimulatedLimitOrder:
    defaults = {
        "direction": "long",
        "entry_price": 100.0,
        "stop_loss": 95.0,
        "tp1_price": 105.0,
        "tp2_price": 110.0,
        "contracts": 2,
        "created_at": TS,
    }
    defaults.update(kwargs)
    return create_limit_order(**defaults)


def _short_order(**kwargs) -> SimulatedLimitOrder:
    defaults = {
        "direction": "short",
        "entry_price": 100.0,
        "stop_loss": 105.0,
        "tp1_price": 95.0,
        "tp2_price": 90.0,
        "contracts": 2,
        "created_at": TS,
    }
    defaults.update(kwargs)
    return create_limit_order(**defaults)


def _candle(
    timestamp: str,
    open_: float,
    high: float,
    low: float,
    close: float,
) -> dict:
    return {
        "timestamp": pd.Timestamp(timestamp),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
    }


def test_long_limit_order_is_created_correctly():
    order = _long_order(order_id="long-1")

    assert order.order_id == "long-1"
    assert order.direction == "long"
    assert order.entry_price == 100.0
    assert order.stop_loss == 95.0
    assert order.tp1_price == 105.0
    assert order.tp2_price == 110.0
    assert order.contracts == 2
    assert order.status == "pending"
    assert order.filled_at is None


def test_short_limit_order_is_created_correctly():
    order = _short_order()

    assert order.direction == "short"
    assert order.stop_loss == 105.0
    assert order.entry_price == 100.0
    assert order.tp1_price == 95.0
    assert order.tp2_price == 90.0
    assert order.status == "pending"


def test_long_order_fills_when_candle_low_touches_entry():
    order = _long_order()
    candle = _candle("2024-01-01 09:05", 101.0, 102.0, 99.5, 101.5)

    filled = check_order_fill(order, candle)

    assert filled.status == "filled"
    assert filled.filled_at == pd.Timestamp("2024-01-01 09:05")


def test_short_order_fills_when_candle_high_touches_entry():
    order = _short_order()
    candle = _candle("2024-01-01 09:05", 99.0, 100.5, 98.0, 99.0)

    filled = check_order_fill(order, candle)

    assert filled.status == "filled"
    assert filled.filled_at == pd.Timestamp("2024-01-01 09:05")


def test_long_order_does_not_fill_when_price_never_reaches_entry():
    order = _long_order()
    candle = _candle("2024-01-01 09:05", 101.0, 102.0, 100.5, 101.5)

    result = check_order_fill(order, candle)

    assert result.status == "pending"
    assert result.filled_at is None


def test_short_order_does_not_fill_when_price_never_reaches_entry():
    order = _short_order()
    candle = _candle("2024-01-01 09:05", 99.0, 99.5, 98.0, 99.0)

    result = check_order_fill(order, candle)

    assert result.status == "pending"
    assert result.filled_at is None


def test_order_expires_after_max_bars_to_fill():
    order = _long_order()
    candles = pd.DataFrame(
        [
            _candle("2024-01-01 09:05", 101.0, 102.0, 100.5, 101.5),
            _candle("2024-01-01 09:10", 101.0, 102.0, 100.5, 101.5),
            _candle("2024-01-01 09:15", 101.0, 102.0, 100.5, 101.5),
        ]
    )

    result = simulate_order_until_filled_or_expired(order, candles, max_bars_to_fill=3)

    assert result.status == "expired"
    assert result.filled_at is None


def test_order_can_be_manually_canceled():
    order = _long_order()
    cancel_time = pd.Timestamp("2024-01-01 09:05")

    canceled = cancel_order(order, cancel_time)

    assert canceled.status == "canceled"
    assert canceled.canceled_at == cancel_time


def test_simulate_fills_on_later_candle():
    order = _long_order()
    candles = pd.DataFrame(
        [
            _candle("2024-01-01 09:05", 101.0, 102.0, 100.5, 101.5),
            _candle("2024-01-01 09:10", 100.5, 101.0, 99.0, 100.0),
        ]
    )

    result = simulate_order_until_filled_or_expired(order, candles, max_bars_to_fill=5)

    assert result.status == "filled"
    assert result.filled_at == pd.Timestamp("2024-01-01 09:10")


def test_invalid_direction_raises_value_error():
    with pytest.raises(ValueError, match="direction must be"):
        create_limit_order(
            direction="buy",
            entry_price=100.0,
            stop_loss=95.0,
            tp1_price=105.0,
            tp2_price=110.0,
            contracts=1,
            created_at=TS,
        )


def test_invalid_contracts_raises_value_error():
    with pytest.raises(ValueError, match="contracts must be greater than 0"):
        _long_order(contracts=0)


def test_invalid_long_price_structure_raises_value_error():
    with pytest.raises(ValueError, match="Long orders require"):
        create_limit_order(
            direction="long",
            entry_price=100.0,
            stop_loss=101.0,
            tp1_price=105.0,
            tp2_price=110.0,
            contracts=1,
            created_at=TS,
        )


def test_invalid_short_price_structure_raises_value_error():
    with pytest.raises(ValueError, match="Short orders require"):
        create_limit_order(
            direction="short",
            entry_price=100.0,
            stop_loss=99.0,
            tp1_price=95.0,
            tp2_price=90.0,
            contracts=1,
            created_at=TS,
        )
