from dataclasses import replace

import numpy as np
import pytest

from src.data import synthetic_prices
from src.strategy import Config, Fit, MODES, WalkForward, fit_model, portfolio, positions

CFG = Config(train=48, refit=13, z_window=16, state_window=4)


def test_factor_regression_recovers_known_betas_and_unexplained_return():
    rng = np.random.default_rng(1)
    cfg = replace(CFG, stocks=("A", "B"), factors=("M", "S"), benchmark="M")
    names = cfg.symbols(("factor",))
    x = rng.normal(0, 0.01, (80, 2))
    beta = np.array([[1.2, -0.5], [0.3, 0.9]])
    y = x @ beta + [0.002, -0.001]
    returns = np.column_stack([x[:, 0], y, x[:, 1]])  # M, A, B, S
    logs = np.vstack([np.zeros(4), returns.cumsum(axis=0)])
    fit = fit_model("factor", logs, names, cfg)
    np.testing.assert_allclose(fit.hedge[[0, 3]], -beta, atol=1e-10)
    np.testing.assert_allclose(fit.intercept, [0.002, -0.001], atol=1e-12)
    np.testing.assert_allclose(fit.states(logs), 0, atol=1e-12)
    shocked = logs.copy()
    shocked[-1, 1] += 0.03
    np.testing.assert_allclose(fit.states(shocked)[-1], [0.03, 0], atol=1e-12)


def test_pair_hedge_matches_log_price_relation():
    names = CFG.symbols(("pair",))
    x = np.linspace(4.0, 5, 50)
    logs = np.column_stack([x - 0.3, 0.6 + 1.3*x, x])
    fit = fit_model("pair", logs, names, CFG)
    np.testing.assert_allclose(fit.hedge[:, 0], [0, 1, -1.3])
    np.testing.assert_allclose(fit.intercept, 0.6)
    np.testing.assert_allclose(fit.states(logs), 0, atol=1e-12)


def test_pca_hedges_reproduce_out_of_sample_standardized_residuals():
    names = CFG.symbols(("pca",))
    values = np.log(synthetic_prices(CFG, 135)[list(names)].to_numpy())
    train, test = values[:90], values[90:]
    idx = [names.index(s) for s in CFG.stocks]
    r = np.diff(train[:, idx], axis=0)
    mu, sd = r.mean(axis=0), r.std(axis=0, ddof=1)
    _, _, v = np.linalg.svd((r - mu) / sd, full_matrices=False)
    top = v[:CFG.components]
    new_r = np.diff(test, axis=0)
    z = (new_r[:, idx] - mu) / sd
    fit = fit_model("pca", train, names, CFG)
    actual = new_r @ fit.hedge - fit.intercept
    np.testing.assert_allclose(actual, (z - z @ top.T @ top) * sd, atol=1e-12)
    np.testing.assert_allclose((actual / sd) @ top.T, 0, atol=1e-12)


@pytest.mark.parametrize("mode", MODES)
def test_no_future_close_in_fit_or_lagged_zscore(mode):
    names = CFG.symbols((mode,))
    prices = synthetic_prices(CFG, 144)[list(names)].to_numpy()
    model = WalkForward(mode, CFG)
    decisions = [model.step(row) for row in prices]
    first = CFG.train + 1
    assert all(d is None for d in decisions[:first])
    for i in (first, first + 1, first + CFG.refit, first + CFG.refit + 3):
        d = decisions[i]
        anchor = first + ((i - first) // CFG.refit) * CFG.refit
        training = np.log(prices[anchor - CFG.train - 1:anchor])
        fit = fit_model(mode, training, names, CFG)
        np.testing.assert_allclose(fit.hedge, d.fit.hedge)
        states = fit.states(np.log(prices[:i + 1]))
        past = states[-CFG.z_window - 1:-1]
        np.testing.assert_allclose(d.z, (states[-1] - past.mean(0)) / past.std(0, ddof=1))
    # Changing the first test close can change its score, but never its fit.
    alternative = WalkForward(mode, CFG)
    for row in prices[:first]:
        alternative.step(row)
    perturbed = alternative.step(prices[first] * np.linspace(1, 1.2, len(names)))
    np.testing.assert_allclose(perturbed.fit.hedge, decisions[first].fit.hedge)
    assert not np.allclose(perturbed.z, decisions[first].z)


def test_hysteresis_closes_before_reversing_and_ignores_unknown_scores():
    prev = np.array([0, 0, 1, -1, 1, -1, 1])
    scores = np.array([-2, 2, 3, -3, -0.8, 0.8, np.nan])
    np.testing.assert_array_equal(positions(prev, scores, CFG), [1, -1, 0, 0, 1, -1, 0])


def test_limits_preserve_hedge_and_borrow_block_removes_whole_sleeve():
    names = CFG.symbols(("pair",))
    fit = Fit(np.array([[0.0], [1.0], [-1.5]]), np.zeros(1), 0, (names[1],))
    w = portfolio(fit, np.array([1]), names, CFG)
    assert max(abs(w)) <= CFG.name_limit and sum(abs(w)) <= CFG.gross_limit
    assert w[2] / w[1] == pytest.approx(-1.5)
    blocked = replace(CFG, blocked_shorts=(names[2],))
    np.testing.assert_allclose(portfolio(fit, [1], names, blocked), 0)
    assert portfolio(fit, [-1], names, blocked)[2] > 0
    long = replace(CFG, long_only=True)
    np.testing.assert_allclose(portfolio(fit, [1], names, long), [0, CFG.name_limit, 0])
    np.testing.assert_allclose(portfolio(fit, [-1], names, long), 0)


@pytest.mark.parametrize("mode", MODES)
def test_flat_prices_produce_no_orders(mode):
    model = WalkForward(mode, CFG)
    for _ in range(CFG.train + 8):
        decision = model.step(np.full(len(model.symbols), 100.0))
    assert not decision.fit.valid
    assert np.isnan(decision.z).all()
    np.testing.assert_allclose(decision.target, 0)


def test_lean_cash_buys_use_only_settled_cash_and_account_for_charges():
    from src.strategy import limit_cash_purchases
    orders = np.array([-2, 3, 5])
    prices = np.array([200.0, 10.0, 20.0])
    np.testing.assert_array_equal(limit_cash_purchases(orders, prices, 70, 0.001), [-2, 1, 2])
    np.testing.assert_array_equal(limit_cash_purchases(orders, prices, 130, 0.001), [-2, 2, 4])
    np.testing.assert_array_equal(limit_cash_purchases(orders, prices, 0, 0.001), [-2, 0, 0])
    np.testing.assert_array_equal(orders, [-2, 3, 5])
