"""Tests for risk sizing."""

from __future__ import annotations

import pytest

from tjr_slim.risk import (
    calculate_position_size,
    calculate_r_multiple,
    calculate_risk_amount,
)


def test_risk_amount_is_calculated_correctly():
    assert calculate_risk_amount(100_000, 0.01) == pytest.approx(1_000.0)
    assert calculate_risk_amount(50_000, 0.02) == pytest.approx(1_000.0)


def test_position_size_is_calculated_correctly_for_nq():
    result = calculate_position_size(
        account_equity=100_000,
        entry_price=20_000.0,
        stop_loss=19_990.0,
        risk_per_trade=0.01,
        tick_size=0.25,
        tick_value=5.00,
    )

    assert result.risk_amount == pytest.approx(1_000.0)
    assert result.stop_distance_points == pytest.approx(10.0)
    assert result.stop_distance_ticks == pytest.approx(40.0)
    assert result.dollars_risked_per_contract == pytest.approx(200.0)
    assert result.contracts == 5

    as_dict = result.to_dict()
    assert as_dict["contracts"] == 5
    assert as_dict["entry_price"] == 20_000.0


def test_zero_contracts_when_account_too_small_or_stop_too_wide():
    small_account = calculate_position_size(
        account_equity=100.0,
        entry_price=20_000.0,
        stop_loss=19_990.0,
    )
    assert small_account.contracts == 0

    wide_stop = calculate_position_size(
        account_equity=100_000.0,
        entry_price=20_000.0,
        stop_loss=19_000.0,
    )
    assert wide_stop.contracts == 0


def test_contracts_are_never_negative():
    result = calculate_position_size(
        account_equity=1.0,
        entry_price=100.0,
        stop_loss=99.0,
    )
    assert result.contracts >= 0


def test_invalid_equity_raises_value_error():
    with pytest.raises(ValueError, match="account_equity"):
        calculate_risk_amount(0, 0.01)

    with pytest.raises(ValueError, match="account_equity"):
        calculate_position_size(
            account_equity=-1_000,
            entry_price=100.0,
            stop_loss=99.0,
        )


def test_invalid_risk_percentage_raises_value_error():
    with pytest.raises(ValueError, match="risk_per_trade"):
        calculate_risk_amount(100_000, 0.0)

    with pytest.raises(ValueError, match="risk_per_trade"):
        calculate_risk_amount(100_000, 0.06)

    with pytest.raises(ValueError, match="risk_per_trade"):
        calculate_position_size(
            account_equity=100_000,
            entry_price=100.0,
            stop_loss=99.0,
            risk_per_trade=0.10,
        )


def test_invalid_tick_size_or_value_raises_value_error():
    with pytest.raises(ValueError, match="tick_size"):
        calculate_position_size(
            account_equity=100_000,
            entry_price=100.0,
            stop_loss=99.0,
            tick_size=0.0,
        )

    with pytest.raises(ValueError, match="tick_value"):
        calculate_position_size(
            account_equity=100_000,
            entry_price=100.0,
            stop_loss=99.0,
            tick_value=-5.0,
        )


def test_entry_equal_to_stop_raises_value_error():
    with pytest.raises(ValueError, match="entry_price cannot equal stop_loss"):
        calculate_position_size(
            account_equity=100_000,
            entry_price=100.0,
            stop_loss=100.0,
        )


def test_long_r_multiple_is_calculated_correctly():
    # Entry 100, stop 95, exit 110 -> R = 10 / 5 = 2
    r = calculate_r_multiple(
        entry_price=100.0,
        stop_loss=95.0,
        exit_price=110.0,
        side="long",
    )
    assert r == pytest.approx(2.0)


def test_short_r_multiple_is_calculated_correctly():
    # Entry 100, stop 105, exit 95 -> R = 5 / 5 = 1
    r = calculate_r_multiple(
        entry_price=100.0,
        stop_loss=105.0,
        exit_price=95.0,
        side="short",
    )
    assert r == pytest.approx(1.0)


def test_short_r_multiple_works_with_short_side_case_insensitive():
    r = calculate_r_multiple(
        entry_price=100.0,
        stop_loss=105.0,
        exit_price=90.0,
        side="SHORT",
    )
    assert r == pytest.approx(2.0)


def test_position_size_uses_absolute_stop_distance():
    long_result = calculate_position_size(
        account_equity=100_000,
        entry_price=20_000.0,
        stop_loss=19_990.0,
    )
    short_result = calculate_position_size(
        account_equity=100_000,
        entry_price=19_990.0,
        stop_loss=20_000.0,
    )

    assert long_result.stop_distance_points == short_result.stop_distance_points
    assert long_result.contracts == short_result.contracts
