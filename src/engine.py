"""Daily, next-close execution. Order quantities are fixed before the fill price exists."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .strategy import WalkForward


class Book:
    def __init__(self, cfg, size):
        self.cfg = cfg
        self.cash = float(cfg.initial_cash)
        self.shares = np.zeros(size)
        self.nav = self.cash

    def close(self, previous, current, desired, days):
        cfg = self.cfg
        prior_nav = self.nav
        holdings = self.shares * previous
        gross_pnl = self.shares @ (current - previous)
        borrow = np.maximum(-holdings, 0).sum() * cfg.borrow_bps / 10_000 * days / 365
        financing = max(-self.cash, 0) * cfg.financing_bps / 10_000 * days / 365
        self.cash -= borrow + financing
        delta = desired - self.shares
        if cfg.long_only:
            # Reserve enough cash at the actual close for all purchases and their charges.
            rate = (cfg.fee_bps + cfg.slippage_bps) / 10_000
            orders = delta * current
            available = self.cash - np.minimum(orders, 0).sum() * (1 - rate)
            purchase = np.maximum(orders, 0).sum() * (1 + rate)
            if purchase > max(available, 0):
                delta[delta > 0] *= max(available, 0) / purchase
        notional = delta * current
        volume = np.abs(notional).sum()
        fees = volume * cfg.fee_bps / 10_000
        slippage = volume * cfg.slippage_bps / 10_000
        self.cash -= notional.sum() + fees + slippage
        self.shares += delta
        self.nav = self.cash + self.shares @ current
        if self.nav <= 0 or not np.isfinite(self.nav):
            raise ValueError("portfolio equity exhausted")
        w = self.shares * current / self.nav
        return dict(prior_nav=prior_nav, nav=self.nav, cash=self.cash, gross_pnl=gross_pnl,
                    net_return=self.nav / prior_nav - 1, turnover=volume / prior_nav,
                    traded_notional=volume, fees=fees, slippage=slippage, borrow=borrow,
                    financing=financing, gross_exposure=np.abs(w).sum(), net_exposure=w.sum(),
                    interval_days=days), delta, w


@dataclass
class Run:
    mode: str
    daily: pd.DataFrame
    weights: pd.DataFrame
    trades: pd.DataFrame
    signals: pd.DataFrame
    # Each tuple contains the signal-row offset and the frozen training fit.
    fits: dict


def backtest(prices, mode, cfg, *, whole_share_targets=False):
    """Use fractional targets by default, or truncate at signal time for LEAN parity."""
    symbols = cfg.symbols((mode,))
    panel = prices.loc[:, list(symbols)]
    dates = panel.index
    values = panel.to_numpy(dtype=float)
    first = cfg.train + 1
    if len(panel) < first + 3:
        raise ValueError(f"need at least {first + 3} common daily closes, received {len(panel)}")
    strategy = WalkForward(mode, cfg, symbols)
    book = Book(cfg, len(symbols))
    desired = np.zeros(len(symbols))
    bench = symbols.index(cfg.benchmark)
    rows, weights, trades, signals, fits = [], [], [], [], {}
    for i, (day, current) in enumerate(zip(dates, values)):
        # Fill yesterday's order first. The final session is a scheduled liquidation.
        if i >= first:
            terminal = i == len(panel) - 1
            previous = current if i == first else values[i - 1]
            days = 0 if i == first else (day - dates[i - 1]).days
            info, delta, actual = book.close(previous, current,
                                             np.zeros_like(desired) if terminal else desired, days)
            info["benchmark_nav"] = cfg.initial_cash * current[bench] / values[first, bench]
            info["benchmark_return"] = current[bench] / previous[bench] - 1
            for j in np.flatnonzero(np.abs(delta) > 1e-12):
                traded = abs(delta[j]) * current[j]
                trades.append((day, dates[i - 1], symbols[j], delta[j], current[j], traded,
                               traded * cfg.fee_bps / 10_000, traded * cfg.slippage_bps / 10_000,
                               "final liquidation" if terminal else "rebalance"))
        decision = strategy.step(current)
        if decision is None:
            continue
        if decision.refitted:
            fits[decision.fold] = (i, decision.fit)
        for name, state, score, side in zip(decision.fit.labels, decision.state,
                                            decision.z, decision.side):
            signals.append((day, decision.fold, name, state, score, side))
        # Published targets are for the following close. The last scheduled order is flat.
        target = decision.target if i < len(panel) - 2 else np.zeros_like(desired)
        desired = target * book.nav / current
        if whole_share_targets:
            desired = np.trunc(desired)
        info.update(date=day, fold=decision.fold)
        rows.append(info)
        weights.append([day, *actual, *target])

    daily = pd.DataFrame(rows).set_index("date")
    daily["drawdown"] = daily.nav / daily.nav.cummax() - 1
    weight_names = [f"{kind}_{s}" for kind in ("held", "target") for s in symbols]
    weight_frame = pd.DataFrame(weights, columns=["date", *weight_names]).set_index("date")
    trade_frame = pd.DataFrame(trades, columns=["date", "signal_date", "symbol", "shares",
                                               "adjusted_close", "notional", "fees", "slippage", "reason"])
    signal_frame = pd.DataFrame(signals, columns=["date", "fold", "symbol", "state", "z", "side"])
    return Run(mode, daily, weight_frame, trade_frame, signal_frame, fits)
