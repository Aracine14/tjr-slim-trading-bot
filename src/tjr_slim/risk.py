"""Risk sizing for TJR-SLIM."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

# NQ futures defaults
DEFAULT_TICK_SIZE = 0.25
DEFAULT_TICK_VALUE = 5.00
DEFAULT_RISK_PER_TRADE = 0.01
MAX_RISK_PER_TRADE = 0.05


@dataclass
class RiskSizingResult:
    """Position sizing output for one trade setup."""

    account_equity: float
    risk_per_trade: float
    risk_amount: float
    entry_price: float
    stop_loss: float
    stop_distance_points: float
    stop_distance_ticks: float
    dollars_risked_per_contract: float
    contracts: int

    def to_dict(self) -> dict:
        """Return the result as a plain dictionary."""
        return asdict(self)


def _validate_account_equity(account_equity: float) -> None:
    if account_equity <= 0:
        raise ValueError("account_equity must be greater than 0.")


def _validate_risk_per_trade(risk_per_trade: float) -> None:
    if risk_per_trade <= 0 or risk_per_trade > MAX_RISK_PER_TRADE:
        raise ValueError(
            f"risk_per_trade must be greater than 0 and at most {MAX_RISK_PER_TRADE}."
        )


def _validate_tick_inputs(tick_size: float, tick_value: float) -> None:
    if tick_size <= 0:
        raise ValueError("tick_size must be greater than 0.")
    if tick_value <= 0:
        raise ValueError("tick_value must be greater than 0.")


def _validate_entry_and_stop(entry_price: float, stop_loss: float) -> None:
    if entry_price == stop_loss:
        raise ValueError("entry_price cannot equal stop_loss.")


def calculate_risk_amount(account_equity: float, risk_per_trade: float = DEFAULT_RISK_PER_TRADE) -> float:
    """Return the dollar amount risked on one trade."""
    _validate_account_equity(account_equity)
    _validate_risk_per_trade(risk_per_trade)
    return account_equity * risk_per_trade


def calculate_position_size(
    account_equity: float,
    entry_price: float,
    stop_loss: float,
    risk_per_trade: float = DEFAULT_RISK_PER_TRADE,
    tick_size: float = DEFAULT_TICK_SIZE,
    tick_value: float = DEFAULT_TICK_VALUE,
) -> RiskSizingResult:
    """Calculate contract size from account equity, entry, and stop."""
    _validate_account_equity(account_equity)
    _validate_risk_per_trade(risk_per_trade)
    _validate_tick_inputs(tick_size, tick_value)
    _validate_entry_and_stop(entry_price, stop_loss)

    risk_amount = calculate_risk_amount(account_equity, risk_per_trade)
    stop_distance_points = abs(entry_price - stop_loss)
    stop_distance_ticks = stop_distance_points / tick_size
    dollars_risked_per_contract = stop_distance_ticks * tick_value

    if dollars_risked_per_contract <= 0:
        contracts = 0
    else:
        contracts = max(0, math.floor(risk_amount / dollars_risked_per_contract))

    return RiskSizingResult(
        account_equity=account_equity,
        risk_per_trade=risk_per_trade,
        risk_amount=risk_amount,
        entry_price=entry_price,
        stop_loss=stop_loss,
        stop_distance_points=stop_distance_points,
        stop_distance_ticks=stop_distance_ticks,
        dollars_risked_per_contract=dollars_risked_per_contract,
        contracts=contracts,
    )


def calculate_r_multiple(
    entry_price: float,
    stop_loss: float,
    exit_price: float,
    side: str,
) -> float:
    """Return the R-multiple for a closed trade."""
    _validate_entry_and_stop(entry_price, stop_loss)

    normalized_side = side.lower()
    if normalized_side not in {"long", "short"}:
        raise ValueError("side must be 'long' or 'short'.")

    if normalized_side == "long":
        risk_per_unit = entry_price - stop_loss
        reward = exit_price - entry_price
    else:
        risk_per_unit = stop_loss - entry_price
        reward = entry_price - exit_price

    if risk_per_unit <= 0:
        raise ValueError("Stop loss must be on the correct side of entry for the trade side.")

    return reward / risk_per_unit
