# Residual Mean Reversion / Statistical Arbitrage

Group 2 of the Multi-Strategy Trading on QuantConnect project (Python + QuantConnect LEAN, reproducible in Docker).

**Members:** Ayman, Yassine, Ouisse, Oussama Bouffi

## Research question

Do deviations from a common market/sector relationship mean-revert after costs, and when does that relationship break?

## Run the project

From the repository folder in Windows PowerShell, create a Python 3.11 environment and run the offline example. The example has a planted mean-reverting signal so you can check the software.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py demo
```

To reproduce the historical experiment, download daily adjusted prices and run all three models. The optional LEAN export in the first command uses the same vendor response for both engines.

```powershell
.\.venv\Scripts\python.exe run.py download --start 2015-01-01 --end 2024-12-31 --out data/semiconductors_2015_2024.csv --lean-data data/lean-us
.\.venv\Scripts\python.exe run.py backtest --prices data/semiconductors_2015_2024.csv
```

On macOS or Linux use `python3 -m venv .venv` and `.venv/bin/python`. Each run prints its results directory under `backtests/`. Start with `summary.csv` and `performance.png`. The [historical results](docs/historical-run.md) include the measured losses, their costs and the independent LEAN replay.

| Model | What generates a signal | What gets traded |
| --- | --- | --- |
| `pair` | How far SMH departs from its fitted price relationship with SOXX | SMH with the fitted SOXX hedge |
| `factor` | A chip stock’s ten-day move left over after accounting for SPY and SOXX | The stock and its market and industry hedges |
| `pca` | A chip stock’s ten-day move left over after removing the basket’s first principal component | A replicating portfolio of the five stocks |

The stock basket is AMD, INTC, NVDA, QCOM and TXN. All three models use 252 training returns and refresh the fit every 63 sessions. A signal made at today’s close first trades at the next session’s close. The [strategy specification](docs/methodology.md) gives the formulas, timing and accounting conventions.

### QuantConnect and Docker

With Docker Desktop running, this command starts the pinned official LEAN engine on the exported US equity data and saves its orders, statistics, log and run manifest. Choose `pair`, `factor` or `pca`.

```powershell
.\.venv\Scripts\python.exe run.py lean-backtest --strategy factor --data data/lean-us
```

For a QuantConnect workspace, `python run.py lean-project --strategy factor --out build/ResidualStatArb` creates a project with `main.py`, the shared `strategy.py` and its parameter file. It can run against the workspace’s daily adjusted US-equity history. The algorithm is for backtests only. [LEAN local backtest documentation](https://www.quantconnect.com/docs/v2/lean-cli/backtesting/deployment)

The smaller research image runs all three strategies using the same Python package versions as the local workflow.

```powershell
docker build --build-arg "GIT_COMMIT=$(git rev-parse HEAD)" -t residual-statarb:1 .
docker run --rm -v "${PWD}/backtests:/app/backtests" residual-statarb:1 demo
```

### Research and tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m jupyterlab research
```

1. Rebuild one hedge and trace its spread score in the [pair control notebook](research/01_pair_control.ipynb).
2. Recalculate a single stock’s unexplained return, its entry score and its subsequent return in [Ayman’s residual notebook](research/02_residual_experiment.ipynb).
3. Compare costs, drawdowns, exposures and fold stability in the [validation notebook](research/03_validation_and_costs.ipynb).

The notebooks open in synthetic demo mode. Switch `source = "csv"` in their first code cell to read the downloaded historical snapshot.

## Research ladder

1. **Control:** simple preselected related ETF pair, training-only hedge estimate, lagged spread z-score. Correlation alone is not evidence of a stationary spread.
2. **Ayman's experiment:** regress returns on market/sector factors over rolling historical windows, build a clearly defined residual state, test whether it predicts subsequent reversal.
3. **Later extension:** PCA residuals, with transformations fitted on training data only (an adaptation of the paper, not an exact replication).
4. **Evaluate:** stationarity/stability, turnover, exposure neutrality, borrow costs, short availability. If shorting is unavailable, document it and use a separately specified feasible variant.
5. **One extension at a time.** Reject the idea if costs remove the effect.

## Ownership

| Person | Focus | First evidence |
| --- | --- | --- |
| Ayman | Residual-model hypothesis and maths; rolling regression/residual feature vs pair baseline | Hypothesis note, residual notebook |
| Yassine | Mean reversion and stationarity; spread/z-score control and stability diagnostics | Pair baseline, diagnostics, limitations |
| Ouisse | Data alignment, adjusted prices, shorting assumptions; dataset checks and report | Aligned data, quality report, benchmark/exposure plots |
| Oussama Bouffi | Walk-forward validation, costs; LEAN execution and integration | Runnable algorithm, cost model, OOS plan |

## Key readings

- Avellaneda and Lee, *Statistical Arbitrage in the U.S. Equities Market*
- statsmodels `coint` and `OLS`

## Repository layout

```
docs/          hypothesis notes, paper notes, strategy spec
research/      notebooks (residual feature, pair baseline, diagnostics)
src/           shared signal / data code
algorithms/    LEAN algorithm(s)
tests/         pytest (signal lag, exposure limits, toy examples)
```

## Rules

- No lookahead: fit scalers, regressions, PCA and HMMs on training windows only.
- Report CAGR, Sharpe (state the convention), max drawdown, turnover, gross/net exposure, costs, borrow/financing assumptions.
- Never commit credentials, LEAN auth files or brokerage keys.
- Every strategy is reviewed by another member. No real-money deployment.
- Record commit, parameters, data source/date range, Docker image tag, costs and output location for every backtest.
