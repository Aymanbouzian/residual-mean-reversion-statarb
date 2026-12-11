"""Retrospective diagnostics. This module is never imported by the trading model."""
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, coint


def performance(daily):
    periods = daily.loc[daily.interval_days > 0]
    if periods.empty:
        return {}
    returns = periods.net_return
    base = periods.prior_nav.iloc[0]
    growth = periods.nav.iloc[-1] / base
    elapsed = periods.interval_days.sum()
    curve = np.r_[base, periods.nav.to_numpy()]
    vol = returns.std(ddof=1)
    variance = periods.benchmark_return.var()
    beta = returns.cov(periods.benchmark_return) / variance if variance > 0 else np.nan
    return dict(sessions=len(periods), total_return=growth - 1,
                cagr=growth ** (365.25 / elapsed) - 1,
                sharpe=np.sqrt(252) * returns.mean() / vol if vol > 0 else np.nan,
                max_drawdown=(curve / np.maximum.accumulate(curve) - 1).min(),
                turnover=periods.turnover.sum(), mean_daily_turnover=periods.turnover.mean(),
                mean_gross_exposure=periods.gross_exposure.mean(),
                mean_net_exposure=periods.net_exposure.mean(), realized_market_beta=beta,
                gross_pnl=periods.gross_pnl.sum(), fees=periods.fees.sum(),
                slippage=periods.slippage.sum(), borrow=periods.borrow.sum(),
                financing=periods.financing.sum(), net_pnl=periods.nav.iloc[-1] - base,
                benchmark_return=(1 + periods.benchmark_return).prod() - 1)


def stationarity(series):
    if len(series) < 12 or series.std() < 1e-10:
        return np.nan, np.nan, np.nan
    lag = series[:-1]
    design = np.column_stack((np.ones(len(lag)), lag))
    phi = np.linalg.lstsq(design, series[1:], rcond=None)[0][1]
    half_life = -np.log(2) / np.log(phi) if 0 < phi < 1 else np.nan
    try:
        adf_p = adfuller(series, regression="c", autolag="AIC")[1]
    except ValueError:
        adf_p = np.nan
    return adf_p, phi, half_life


def diagnostics(run, prices, cfg):
    symbols = cfg.symbols((run.mode,))
    logs = np.log(prices.loc[:, list(symbols)].to_numpy())
    dates = prices.index
    rows, forwards = [], []
    for fold, (start, fit) in run.fits.items():
        stop = min(start + cfg.refit, len(dates))
        training = logs[start - cfg.train - 1:start]
        states = fit.states(training)
        pair_p = np.nan
        if run.mode == "pair" and fit.valid:
            a, b = (symbols.index(s) for s in cfg.pair)
            pair_p = coint(training[:, a], training[:, b], trend="c", autolag="aic")[1]
        for j, label in enumerate(fit.labels):
            results = stationarity(states[:, j]) if fit.valid else (np.nan,) * 3
            row = dict(fold=fold, symbol=label, train_start=dates[start - cfg.train - 1],
                       train_end=dates[start - 1], test_start=dates[start], test_end=dates[stop - 1],
                       valid=fit.valid, reason=fit.reason, coint_p=pair_p, adf_p=results[0],
                       ar1_phi=results[1], ar1_half_life_sessions=results[2], intercept=fit.intercept[j])
            row.update({f"hedge_{symbol}": weight for symbol, weight in zip(symbols, fit.hedge[:, j])})
            rows.append(row)
        if not fit.valid:
            continue
        # A decision at t first earns the return from t+1 close to t+2 close.
        # Keep the hedge from t even where the label interval crosses a refit date.
        idx = np.arange(start, min(stop, len(dates) - 2))
        increments = (logs[idx + 2] - logs[idx + 1]) @ fit.hedge
        if fit.horizon:
            increments -= fit.intercept
        frame = pd.DataFrame(increments, index=dates[idx], columns=fit.labels)
        forwards.append(frame.rename_axis("date").reset_index().melt(
            id_vars="date", var_name="symbol", value_name="forward_residual"))
    keys = ["date", "symbol"]
    future = pd.concat(forwards, ignore_index=True) if forwards else pd.DataFrame(
        {"date": pd.Series(dtype="datetime64[ns]"), "symbol": pd.Series(dtype=str),
         "forward_residual": pd.Series(dtype=float)})
    signals = run.signals.merge(future, on=keys, how="left", validate="one_to_one")
    evidence = []
    for ticker, group in signals.groupby("symbol", sort=False):
        sample = group.dropna(subset=["z", "forward_residual"])
        low = sample.loc[sample.z <= -cfg.entry_z, "forward_residual"]
        high = sample.loc[sample.z >= cfg.entry_z, "forward_residual"]
        rho = (sample.z.corr(sample.forward_residual, method="spearman")
               if sample.z.nunique() > 1 and sample.forward_residual.nunique() > 1 else np.nan)
        evidence.append(dict(symbol=ticker, observations=len(sample), rank_correlation=rho,
                             low_count=len(low), low_mean_forward=low.mean(),
                             high_count=len(high), high_mean_forward=high.mean(),
                             low_minus_high=low.mean() - high.mean()))
    return pd.DataFrame(rows), signals, pd.DataFrame(evidence)
