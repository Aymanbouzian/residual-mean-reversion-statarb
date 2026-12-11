"""The same close-to-target logic runs in research and in the LEAN project."""
from collections import deque
from dataclasses import dataclass, fields
from math import isfinite

import numpy as np


MODES = ("pair", "factor", "pca")


@dataclass(frozen=True)
class Config:
    pair: tuple = ("SMH", "SOXX")
    stocks: tuple = ("AMD", "INTC", "NVDA", "QCOM", "TXN")
    factors: tuple = ("SPY", "SOXX")
    benchmark: str = "SPY"
    train: int = 252
    refit: int = 63
    state_window: int = 10
    z_window: int = 60
    components: int = 1
    entry_z: float = 1.5
    exit_z: float = 0.35
    gross_limit: float = 1.0
    name_limit: float = 0.45
    long_only: bool = False
    blocked_shorts: tuple = ()
    initial_cash: float = 100_000
    fee_bps: float = 1.0
    slippage_bps: float = 2.0
    borrow_bps: float = 100.0
    financing_bps: float = 300.0

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError("settings must be a JSON object")
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        values = dict(values)
        for key in ("pair", "stocks", "factors", "blocked_shorts"):
            if key in values:
                if not isinstance(values[key], (list, tuple)):
                    raise ValueError(f"{key} must be a list of symbols")
                values[key] = tuple(values[key])
        return cls(**values)

    def __post_init__(self):
        for group in (self.pair, self.stocks, self.factors, self.blocked_shorts, (self.benchmark,)):
            if any(not isinstance(s, str) or not s or s.strip() != s for s in group):
                raise ValueError("use nonempty ticker strings without surrounding whitespace")
            if len(group) != len(set(group)):
                raise ValueError("duplicate ticker within a symbol list")
        if len(self.pair) != 2 or not self.factors or len(self.stocks) < 2:
            raise ValueError("provide two pair legs, at least two stocks and at least one factor")
        if set(self.stocks) & set(self.factors):
            raise ValueError("factor and stock lists must be disjoint")
        if set(self.blocked_shorts) - set(self.symbols(MODES)):
            raise ValueError("blocked_shorts contains a ticker outside the universe")
        for value in (self.train, self.refit, self.state_window, self.z_window, self.components):
            if type(value) is not int or value < 1:
                raise ValueError("window lengths and components must be positive integers")
        if self.z_window < 2 or self.train < max(20, self.state_window + self.z_window,
                                                  len(self.factors) + 2, len(self.stocks) + 1):
            raise ValueError("training history must cover standardization, features and regression")
        if self.components >= len(self.stocks):
            raise ValueError("PCA must leave at least one residual component")
        if type(self.long_only) is not bool:
            raise ValueError("long_only must be true or false")
        amounts = (self.entry_z, self.exit_z, self.gross_limit, self.name_limit, self.initial_cash,
                   self.fee_bps, self.slippage_bps, self.borrow_bps, self.financing_bps)
        if any(type(v) not in (int, float) or not isfinite(v) for v in amounts):
            raise ValueError("thresholds, limits and costs must be finite numbers")
        if not 0 <= self.exit_z < self.entry_z or self.initial_cash <= 0:
            raise ValueError("require 0 <= exit_z < entry_z and positive initial_cash")
        if not 0 < self.name_limit <= 1 or not 0 < self.gross_limit <= 2:
            raise ValueError("name_limit must be in (0,1] and gross_limit in (0,2]")
        if min(self.fee_bps, self.slippage_bps, self.borrow_bps, self.financing_bps) < 0:
            raise ValueError("costs must be nonnegative")
        if self.fee_bps + self.slippage_bps >= 10_000:
            raise ValueError("one-way execution costs must be less than traded notional")

    def symbols(self, modes):
        tickers = [self.benchmark]
        if "pair" in modes:
            tickers.extend(self.pair)
        if "factor" in modes or "pca" in modes:
            tickers.extend(self.stocks)
        if "factor" in modes:
            tickers.extend(self.factors)
        return tuple(dict.fromkeys(tickers))


@dataclass
class Fit:
    # Column j is the replicating portfolio for residual j, in raw log-return units.
    hedge: np.ndarray
    intercept: np.ndarray
    horizon: int
    labels: tuple
    valid: bool = True
    reason: str = ""

    def states(self, log_prices):
        if self.horizon:
            changes = log_prices[self.horizon:] - log_prices[:-self.horizon]
            return changes @ self.hedge - self.horizon * self.intercept
        return log_prices @ self.hedge - self.intercept


def fit_model(mode, training, symbols, cfg):
    """Fit with log closes through yesterday. training includes the first return's base close."""
    labels = (cfg.pair[0],) if mode == "pair" else cfg.stocks
    targets = [symbols.index(s) for s in labels]
    weights = np.zeros((len(symbols), len(labels)))
    weights[targets, np.arange(len(targets))] = 1.0
    fit = Fit(weights, np.zeros(len(labels)), 0 if mode == "pair" else cfg.state_window, labels)
    if mode == "pca":
        returns = np.diff(training[:, targets], axis=0)
        mean, scale = returns.mean(axis=0), returns.std(axis=0, ddof=1)
        if np.any(scale < 1e-10):
            fit.valid, fit.reason = False, "constant stock returns"
            return fit
        standardized = (returns - mean) / scale
        _, singular, loadings = np.linalg.svd(standardized, full_matrices=False)
        if singular[cfg.components] <= singular[0] * 1e-10:
            fit.valid, fit.reason = False, "no residual dimension after PCA"
            return fit
        basis = loadings[:cfg.components]
        # Transform the standardized residual projection back into tradable asset units.
        projector = np.eye(len(targets)) - basis.T @ basis
        weights[targets, :] = projector * scale[None, :] / scale[:, None]
        fit.intercept = mean @ weights[targets, :]
        return fit

    regressors = (cfg.pair[1],) if mode == "pair" else cfg.factors
    indices = [symbols.index(s) for s in regressors]
    observations = training if mode == "pair" else np.diff(training, axis=0)
    design = np.column_stack((np.ones(len(observations)), observations[:, indices]))
    coefficients, _, rank, _ = np.linalg.lstsq(design, observations[:, targets], rcond=None)
    if rank != design.shape[1] or (mode == "pair" and coefficients[1, 0] <= 0):
        fit.valid, fit.reason = False, "singular regression or non-positive pair hedge"
        return fit
    weights[indices, :] = -coefficients[1:, :]
    fit.intercept = coefficients[0]
    return fit


def positions(previous, scores, cfg):
    """Positions have hysteresis. An open sleeve exits first on a jump through the mean."""
    side = previous.copy()
    flat = previous == 0
    side[flat & (scores <= -cfg.entry_z)] = 1
    side[flat & (scores >= cfg.entry_z)] = -1
    side[(previous == 1) & (scores >= -cfg.exit_z)] = 0
    side[(previous == -1) & (scores <= cfg.exit_z)] = 0
    side[~np.isfinite(scores)] = 0
    return side


def portfolio(fit, side, symbols, cfg):
    if cfg.long_only:
        w = np.zeros(len(symbols))
        for label, direction in zip(fit.labels, side):
            if direction > 0:
                w[symbols.index(label)] = min(cfg.gross_limit, 1.0) / len(side)
    else:
        legs = fit.hedge * side
        for ticker in cfg.blocked_shorts:
            if ticker in symbols:
                legs[:, legs[symbols.index(ticker)] < 0] = 0
        norms = np.abs(legs).sum(axis=0)
        normalized = np.divide(legs, norms, out=np.zeros_like(legs), where=norms > 1e-12)
        w = cfg.gross_limit * normalized.sum(axis=1) / len(side)
    largest = np.max(np.abs(w))
    if largest > cfg.name_limit:
        w *= cfg.name_limit / largest
    return w


def limit_cash_purchases(orders, prices, settled_cash, cost_rate):
    """Cap whole-share buy orders using settled cash known at the signal close."""
    buy = orders > 0
    cost = orders[buy] @ prices[buy] * (1 + cost_rate)
    available = max(settled_cash, 0)
    if cost > available:
        orders = orders.copy()
        orders[buy] = np.floor(orders[buy] * available / cost)
    return orders


@dataclass
class Decision:
    fold: int
    refitted: bool
    fit: Fit
    state: np.ndarray
    z: np.ndarray
    side: np.ndarray
    target: np.ndarray


class WalkForward:
    def __init__(self, mode, cfg, symbols=None):
        if mode not in MODES:
            raise ValueError(f"unknown model {mode}")
        self.mode, self.cfg = mode, cfg
        self.symbols = tuple(symbols) if symbols is not None else cfg.symbols((mode,))
        self.history = deque(maxlen=cfg.train + 2)
        self.count = 0
        self.fit = None
        self.side = None

    def step(self, closes):
        row = np.asarray(closes, dtype=float)
        if row.shape != (len(self.symbols),) or not np.isfinite(row).all() or np.any(row <= 0):
            raise ValueError("one positive finite close is required for each symbol")
        self.history.append(np.log(row))
        if len(self.history) < self.history.maxlen:
            return None
        cfg = self.cfg
        refitted = self.count % cfg.refit == 0
        if refitted:
            self.fit = fit_model(self.mode, np.asarray(self.history)[:-1], self.symbols, cfg)
            self.side = np.zeros(len(self.fit.labels), dtype=int)
        fit = self.fit
        # Include today's state once and keep it out of both standardization statistics.
        need = cfg.z_window + fit.horizon + 1
        recent = np.array(list(self.history)[-need:])
        states = fit.states(recent)
        state = states[-1]
        scale = states[:-1].std(axis=0, ddof=1)
        scores = np.divide(state - states[:-1].mean(axis=0), scale,
                           out=np.full_like(state, np.nan), where=(scale > 1e-10) & fit.valid)
        self.side = positions(self.side, scores, cfg)
        decision = Decision(self.count // cfg.refit, refitted, fit, state, scores,
                            self.side.copy(), portfolio(fit, self.side, self.symbols, cfg))
        self.count += 1
        return decision
