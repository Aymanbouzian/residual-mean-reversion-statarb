from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.analysis import diagnostics, performance
from src.data import synthetic_prices
from src.engine import Book, backtest
from src.strategy import Config, MODES

CFG = Config(train=40, refit=12, z_window=14, state_window=4)


def test_hand_checked_cash_ledger_with_weekend_borrow_and_liquidation():
    cfg = replace(CFG, initial_cash=1000, fee_bps=10, slippage_bps=20, borrow_bps=365)
    book = Book(cfg, 2)
    start = np.array([100.0, 50.0])
    first, _, _ = book.close(start, start, np.array([2.0, -4.0]), 1)
    assert first["fees"] == pytest.approx(0.4)
    assert first["slippage"] == pytest.approx(0.8)
    final, _, _ = book.close(start, np.array([110.0, 45.0]), np.zeros(2), 3)
    assert final["gross_pnl"] == 40
    assert final["borrow"] == pytest.approx(0.06)
    assert final["cash"] == pytest.approx(1000 + 40 - 2.4 - 0.06)
    assert final["nav"] == final["cash"]
    assert final["gross_exposure"] == 0


def test_cash_only_scales_buys_at_fill_and_includes_charges():
    book = Book(replace(CFG, long_only=True, initial_cash=100), 1)
    info, delta, _ = book.close(np.array([10.0]), np.array([12.0]), np.array([10.0]), 1)
    assert 0 < delta[0] < 100 / 12
    assert info["cash"] == pytest.approx(0, abs=1e-10)
    assert info["nav"] == pytest.approx(100 - info["fees"] - info["slippage"])


def test_debit_financing_uses_previous_cash():
    book = Book(replace(CFG, initial_cash=100, fee_bps=0, slippage_bps=0, financing_bps=365), 1)
    price = np.array([10.0])
    book.close(price, price, np.array([15.0]), 1)
    second, _, _ = book.close(price, price, np.array([15.0]), 3)
    assert second["financing"] == pytest.approx(0.015)


def test_orders_are_sized_at_signal_close_and_first_earn_two_closes_later():
    prices = synthetic_prices(CFG, 90)
    i = CFG.train + 1
    prices.loc[prices.index[i], CFG.pair[0]] *= 1.25
    run = backtest(prices, "pair", CFG)
    symbols = CFG.symbols(("pair",))
    weights = run.weights.filter(like="target_").iloc[0].to_numpy()
    assert np.abs(weights).sum() > 0
    qty = weights * CFG.initial_cash / prices.loc[prices.index[i], list(symbols)].to_numpy()
    trades = run.trades[run.trades.date == prices.index[i + 1]].set_index("symbol")
    assert (trades.signal_date == prices.index[i]).all()
    np.testing.assert_allclose(trades.shares.reindex(symbols, fill_value=0), qty)
    assert run.daily.gross_pnl.iloc[1] == 0
    change = prices[list(symbols)].diff().iloc[i + 2].to_numpy()
    assert run.daily.gross_pnl.iloc[2] == pytest.approx(qty @ change)
    assert run.daily.gross_exposure.iloc[-1] == 0


@pytest.mark.parametrize("mode", MODES)
def test_future_price_edits_leave_past_positions_and_equity_identical(mode):
    prices = synthetic_prices(CFG, 160)
    altered = prices.copy()
    ticker = CFG.pair[0] if mode == "pair" else CFG.stocks[0]
    future = prices.index[103:]
    altered.loc[future, ticker] *= np.linspace(1.4, 2.0, len(future))
    a, b = backtest(prices, mode, CFG), backtest(altered, mode, CFG)
    stop = prices.index[102]
    pd.testing.assert_frame_equal(a.weights.loc[:stop], b.weights.loc[:stop])
    pd.testing.assert_frame_equal(a.daily.loc[:stop], b.daily.loc[:stop])
    pd.testing.assert_frame_equal(a.signals[a.signals.date <= stop], b.signals[b.signals.date <= stop])
    # Positive control: a shock to an unused column would make the checks above vacuous.
    assert not a.signals.loc[a.signals.date > stop, "z"].equals(b.signals.loc[b.signals.date > stop, "z"])
    np.testing.assert_allclose(a.daily.nav, a.daily.prior_nav + a.daily.gross_pnl -
                               a.daily[["fees", "slippage", "borrow", "financing"]].sum(axis=1))
    assert (a.trades.signal_date < a.trades.date).all()


def test_diagnostics_use_first_tradable_return_and_prior_training_window():
    prices = synthetic_prices(CFG, 115)
    run = backtest(prices, "factor", CFG)
    folds, scores, _ = diagnostics(run, prices, CFG)
    assert (folds.train_end < folds.test_start).all()
    pos, fit = run.fits[0]
    names = CFG.symbols(("factor",))
    log_prices = np.log(prices[list(names)].to_numpy())
    expected = (log_prices[pos + 2] - log_prices[pos + 1]) @ fit.hedge - fit.intercept
    first = scores[scores.date == prices.index[pos]]
    np.testing.assert_allclose(first.forward_residual, expected)
    assert scores[scores.date >= prices.index[-2]].forward_residual.isna().all()
    metrics = performance(run.daily)
    assert metrics["sessions"] == len(run.daily) - 1
    assert metrics["total_return"] == pytest.approx(run.daily.nav.iloc[-1] / CFG.initial_cash - 1)
    assert metrics["max_drawdown"] == pytest.approx(run.daily.drawdown.min())
