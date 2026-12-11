# Strategy and research protocol

## Hypothesis

After the market and the semiconductor industry explain their part of today’s move, an unusually weak stock may gain on its hedges over the next tradable session. For example, if a stock gains 1% while its model predicts 3%, the unexplained move is about −2 percentage points. A long residual trade buys the stock and sells the quantities of its hedges estimated earlier. It earns money if the stock subsequently gains on that combination by enough to cover both sides’ costs.

The control uses two ETFs with similar holdings. The factor and PCA experiments use one fixed five-stock basket chosen by industry. This is an adaptation of Avellaneda and Lee. The paper builds contrarian signals from idiosyncratic returns using ETF and PCA models. Our finite ten-session state, lagged z-score, small universe and next-close execution define a distinct test. [Avellaneda and Lee, *Statistical Arbitrage in the U.S. Equities Market*](https://math.nyu.edu/inmemoriam/avellaneda/AvellanedaLeeStatArb20090616.pdf)

## Signals

Write `p` for the log of the adjusted close and `r` for its daily change. Every fit uses the 253 closes strictly before a test block, giving 252 daily returns. The fit stays fixed through at most 63 new decisions. Each new fit resets the entry/exit state and recalculates past features with the new coefficients. Portfolio holdings continue across the boundary and changes incur the ordinary trading costs.

| Model | Fit | State at close t | Hedge for a long signal |
| --- | --- | --- | --- |
| Pair | OLS of SMH log price on an intercept and SOXX log price | `p_SMH − a − b × p_SOXX` | +1 SMH, −b SOXX |
| Factor | Per-stock OLS of daily log returns on an intercept, SPY and SOXX | Sum of the past 10 daily residuals, including t | +1 stock, minus each fitted beta in its ETF |
| PCA | Center and scale stock returns on training data, fit the top k directions by SVD | Sum of the past 10 reconstructed residual log returns in original return units | Column of the residual projection converted to raw asset weights |

For PCA let `D` be the diagonal matrix of training standard deviations, `V` the retained eigenvectors as columns, and `μ` the row vector of training means. For a row of returns `r`, the residual is `(r − μ) H` with `H = D⁻¹ (I − VVᵀ) D`. Column `j` gives tradable hedge weights for residual `j`. The default retains one component. A zero-volatility feature, rank-deficient fit or nonpositive pair hedge disables the affected model for that fold.

For each sleeve, today’s score is `(state − historical mean) / historical sample standard deviation`. The reference sample contains the preceding 60 states and excludes today. A flat sleeve goes long at or below −1.5 and short at or above +1.5. A long exits at or above −0.35 and a short exits at or below +0.35. A move across both thresholds closes the current position first. A flat or undefined reference distribution leaves the sleeve in cash.

## From close to cash

| Time | Event |
| --- | --- |
| Close t | Mark existing holdings, execute orders sized at the preceding close, charge costs, then score t. Fix tomorrow’s desired shares using the current NAV and closes. |
| Close t+1 | Existing holdings earn the intervening price move. Execute the orders made at t at this close. Charge fees and slippage on the actual traded value. |
| Close t+2 | The holdings first established at t+1 earn their first close-to-close return. |
| Final close | Liquidate all positions and include the exit costs. |

Each sleeve gets an equal gross budget. An inactive sleeve keeps its share in cash. Each active hedge portfolio is normalized to unit gross before aggregation. A common scale factor enforces the configured target limits while preserving hedge ratios. Defaults are 100% gross and 45% per name. Realized weights can drift between sizing and the next fill. Fitted neutrality depends on the model. Inspect actual net exposure and realized beta to SPY alongside gross exposure.

The hedged case assumes borrow is available at a flat rate. `--block-short SOXX` removes any entire sleeve that would require a short in SOXX. Repeat the flag for additional unavailable symbols. `--long-only` runs a separate cash strategy that buys only the primary asset on an oversold signal and sells on exit. It gives up the hedges and directional short trades. The Python ledger scales purchases to available cash at execution. LEAN sizes whole-share purchases against settled cash at the signal close. If an auction price gap exhausts the available cash, LEAN records a skipped purchase and re-evaluates the actual holdings at the next signal. Historical locates, recalls, variation in borrow rates and market impact by order size are outside this dataset.

| Cost or convention | Default |
| --- | --- |
| Commissions | 1 basis point per one-way traded dollar |
| Slippage | 2 basis points per one-way traded dollar |
| Stock borrow | 100 basis points per year on previous-close short market value, actual calendar days / 365 |
| Debit financing | 300 basis points per year on previous-close negative cash, actual calendar days / 365 |
| Positive cash yield and short rebate | Zero |
| Turnover | Sum of every leg’s absolute traded value divided by prior NAV |
| Comparison | SPY buy-and-hold from the first out-of-sample close and a zero-yield cash reference |
| Performance | Net P&L includes terminal exit. CAGR uses actual elapsed days / 365.25. Sharpe uses the mean daily net return, zero risk-free rate, sample standard deviation and √252. Drawdown includes starting cash. |

## Data and reproduction

The downloader requests Yahoo Finance’s daily adjusted closes and records the inclusive date range, retrieval time and CSV SHA-256. The optional LEAN export multiplies each session’s open, high and low by adjusted close / provider close, retains reported volume, and stores adjusted prices to LEAN’s four-decimal precision. Identity factor files avoid a second adjustment. Static ticker maps suit this fixed US universe. A universe with ticker changes or delistings needs corresponding histories. Vendor revisions can change a later download. Keep the original CSV and its `.source.json` sidecar together to reproduce an exact snapshot.

For your own file provide a first column `Date` formatted `YYYY-MM-DD` and one positive split/dividend-adjusted close per ticker. The loader sorts unique dates, trims unmatched leading or trailing coverage, rejects interior missing quotes and reports the largest calendar gap. A date omitted from every series requires an independent trading calendar to detect. The report records this panel’s common coverage. The long and short sides both use the adjusted-price convention.

Override settings with a partial JSON object. For example, save the following as `costs.json` and append `--config costs.json` to `backtest`, `demo` or either LEAN command. Every run records the complete resolved configuration.

```json
{"fee_bps": 2, "slippage_bps": 4, "borrow_bps": 200}
```

## Reading a result

| Output | Question it answers |
| --- | --- |
| `manifest.json`, `summary.csv`, `performance.png` | Which code, input, settings and costs produced the full out-of-sample result? |
| `fits.csv`, `fold_performance.csv` | When did hedge estimates move, and how did net returns vary across blocks? Block P&L is assigned by the calendar date when it was earned. |
| `signals.csv`, `reversal.csv` | Do lower scores precede higher residual returns from t+1 close to t+2 close? The saved labels are calculated after the simulation with the hedge estimated at t. The final two scores lack a forward label. |
| `daily.csv`, `trades.csv`, `weights.csv` | Do the shares, prior NAV, gross trading P&L, commissions, slippage, carry and cash reconcile? Held and next-order target weights are shown separately. |

The pair’s training Engle–Granger p-value tests the null of no cointegration. The ADF p-value tests for a unit root in each fitted state. The AR(1) half-life is reported in sessions only when the estimated lag coefficient lies strictly between zero and one. Overlapping ten-day residual sums can look persistent or stationary by construction. These diagnostics describe stability. The low-score minus high-score forward return and net out-of-sample portfolio P&L evaluate the tradable hypothesis. [Engle–Granger documentation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.coint.html) · [ADF documentation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html)

A weak forward relationship, unstable hedges or negative net performance are reasons to reject the tested specification. The score thresholds and the number of PCA components stay fixed in this experiment. The universe is small, selected with hindsight and omits failed companies. Suggested changes belong in separately dated experiments with a fresh holdout.
