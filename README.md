# Residual mean reversion in semiconductor stocks

**Sole author — Ayman ([@Aymanbouzian](https://github.com/Aymanbouzian))** · Python · QuantConnect LEAN

When a chip stock falls more than the market and its industry can explain, does it bounce back by the time a trader can act?

**All three hedged strategies finished the nine-year test with a loss.** The market and industry factor model lost **20.93%** of its initial $100,000. Its positions lost $15,700 before costs. Commissions, slippage and borrowing added about $5,229 to the loss. A replay in QuantConnect LEAN using the same signals returned **−20.89%**.

![Cumulative net returns from January 2016 through December 2024. The ETF pair lost 6.86%, the factor strategy lost 20.93% and PCA lost 31.15%.](docs/results/net-returns.png)

[Historical report](docs/historical-run.md) · [Strategy and execution rules](docs/methodology.md) · [Five-stock notebook](research/04_reversal_evidence.ipynb) · [Reproduce the study](#run-the-project)

## What went wrong with the signal?

I compared each stock’s next tradable residual return after unusually weak and unusually strong moves. A rebound would give a **positive** difference. AMD had the largest gap in the opposite direction. After weak moves its average residual return was −0.216%. After strong moves it was +0.415%.

![Low minus high forward residual returns with 95% monthly bootstrap intervals. The five-stock gap is −17.2 basis points and falls in magnitude to −5.7 when AMD is excluded.](docs/results/factor-reversal.png)

The five-stock average was **−17.2 basis points**. Removing AMD reduced the gap to **−5.7 basis points**, with an interval spanning zero. The full basket’s interval also reached zero when I resampled whole quarters instead of months. I found little support for a consistent rebound. The evidence for continuation depends on the sample and the choice of time blocks.

This comparison measures one session per signal. Portfolio returns also reflect position sizes, hedges, holding periods and trading costs. [See the uncertainty estimates and sensitivity checks](docs/historical-run.md#did-the-residual-reverse).

## Research design

I used daily adjusted closes from 2015 through 2024. Each model trains on 253 consecutive closes (252 returns) and keeps its coefficients fixed for up to 63 trading days. A signal computed at today’s close can first trade at the next close. I evaluated 36 out-of-sample periods from January 2016 through December 2024.

| Model | Signal | Hedge | Net return | Annualized Sharpe | Max drawdown |
| --- | --- | --- | ---: | ---: | ---: |
| ETF pair | SMH price relative to SOXX | Fitted SOXX position | −6.86% | −0.41 | −8.29% |
| Factor | Ten-day stock return unexplained by SPY and SOXX | Market and industry ETFs | −20.93% | −0.70 | −23.73% |
| PCA | Ten-day residual after removing the first principal component | Five-stock replicating portfolio | −31.15% | −0.89 | −32.90% |

The basket contains AMD, INTC, NVDA, QCOM and TXN. Selecting five surviving companies with hindsight limits how far these results generalize. Borrow availability and costs are assumptions. The [historical report](docs/historical-run.md) also covers drawdowns, exposure, execution differences and a separate cash-only experiment.

## Run the project

### Offline example

From the repository root in Windows PowerShell, create a Python 3.11 environment and run a synthetic example with a planted mean-reverting signal.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py demo
```

On macOS or Linux, use `python3 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. To reproduce the **historical five-stock analysis offline**, go straight to [Notebooks and tests](#notebooks-and-tests).

### Historical backtest

The download command saves the daily prices and optionally exports the same data for LEAN. Skip the download if you already have the snapshot. The verification command compares the CSV’s SHA-256 with the [published run manifest](docs/results/manifest.json).

```powershell
.\.venv\Scripts\python.exe run.py download --start 2015-01-01 --end 2024-12-31 --out data/semiconductors_2015_2024.csv --lean-data data/lean-us
.\.venv\Scripts\python.exe run.py verify
```

A match confirms the exact price file. A mismatch exits with status 2 and prints both hashes. Vendor revisions or changes to CSV formatting can alter the fingerprint. To check another location, use `python run.py verify --prices path/to/prices.csv`.

```powershell
.\.venv\Scripts\python.exe run.py backtest --prices data/semiconductors_2015_2024.csv --out backtests/reference
```

Open `backtests/reference/summary.csv` and `performance.png`. Each run needs a new output directory. Omit `--out` to create a dated directory automatically. [Original code revision and data fingerprint](docs/historical-run.md#reproduce-this-snapshot)

### Notebooks and tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m jupyterlab research
```

1. [ETF pair](research/01_pair_control.ipynb) — rebuild a hedge and trace its spread score.
2. [Factor model](research/02_residual_experiment.ipynb) — follow one stock from a daily return to a tradable signal.
3. [Validation and costs](research/03_validation_and_costs.ipynb) — compare drawdowns, exposures and stability over time.
4. [Five-stock evidence](research/04_reversal_evidence.ipynb) — reproduce the historical intervals from monthly summaries and check the influence of AMD.

The first three notebooks default to synthetic data. Set `source = "csv"` to use downloaded prices. The fourth runs offline from the archived [monthly aggregates](docs/results/factor-monthly.csv). Set `run_dir = root / "backtests/reference"` to rebuild both charts and verify the monthly aggregates against the daily backtest.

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

### Python and LEAN parity

The `lean-parity` CI job runs the three hedged strategies on identical seeded US daily bars.
It checks submission and execution dates, tickers, signed quantities, fill prices including
slippage, commissions, every closing NAV and final equity. LEAN's equity chart reports
four decimal places, so the daily comparison allows $0.0001 of absolute error.

For this check only, Python truncates share targets at the signal close and both engines
use four-decimal prices. The published fractional-share backtests are unchanged.
Cash-only runs have different settlement and order rejection rules and are excluded.

To run with Docker locally after installing the test dependencies, use PowerShell.

```powershell
$env:LEAN_PARITY = "1"
.\.venv\Scripts\python.exe -m pytest -q tests/test_lean_parity.py
```

Without `LEAN_PARITY=1`, pytest skips the three integration cases. CI sets it and uses
`LEAN_HOME` to run the pinned image's launcher directly with .NET 10 and Python 3.11.
The [CI setup script](.github/lean-runtime.sh) verifies the required image layers by
SHA-256. The tests use synthetic prices and require no market-data account.

## Reference

I adapted the ETF and principal component approaches from Avellaneda and Lee, [*Statistical Arbitrage in the U.S. Equities Market*](https://math.nyu.edu/inmemoriam/avellaneda/AvellanedaLeeStatArb20090616.pdf). The [methodology](docs/methodology.md) describes the ten-session signal, small universe, walk-forward training and execution assumptions used here.
