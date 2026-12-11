# Historical test of semiconductor residual mean reversion

**The three hedged strategies lost money over the out-of-sample period.** The market-and-industry residual model lost $20,928 on $100,000. Its actual holdings lost $15,700 before commissions, slippage and borrow. In this universe the primary hypothesis failed both the return and the cost checks.

## Out-of-sample results

The input contains 2,516 common US sessions for eight securities from January 2, 2015 through December 31, 2024. All eight columns were complete. The first out-of-sample score was dated January 5, 2016. There were 2,262 subsequent close-to-close return intervals across 36 test blocks. Each model started with $100,000.

| Hedged strategy | Net cumulative return | CAGR | Annualized Sharpe | Maximum drawdown | Positive blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| SMH / SOXX pair | −6.86% | −0.79% | −0.41 | −8.29% | 13 / 36 |
| Market and industry residuals | −20.93% | −2.58% | −0.70 | −23.73% | 9 / 36 |
| PCA residuals | −31.15% | −4.07% | −0.89 | −32.90% | 11 / 36 |

| Strategy | Gross trading P&L | Commissions | Slippage | Borrow | Mean gross exposure | Realized beta to SPY |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pair | −$777 | $1,254 | $2,508 | $2,319 | 54.18% | 0.018 |
| Factor | −$15,700 | $1,401 | $2,802 | $1,026 | 25.98% | 0.026 |
| PCA | −$26,361 | $1,305 | $2,610 | $870 | 23.02% | 0.029 |

Debit financing was zero in these three runs. The assumed cost schedule was 1 bp commission and 2 bp slippage per one-way traded dollar, plus 1% annualized on borrowed shares. SPY returned +239.43% over the comparison interval. Its long-only market exposure differs substantially from that of the hedged models. The Sharpe ratios use daily net returns, a zero risk-free rate and 252 sessions per year. [Full numeric comparison](results/summary.csv) · [Run settings and data fingerprint](results/manifest.json)

![Net growth of one dollar, drawdowns and average gross exposures of the three hedged models compared over the out-of-sample period](results/performance.png)

## Did the residual reverse?

For AMD, the average next tradable residual return following the lowest entry region was −0.216%. Following the highest entry region it was +0.415%. That difference of about −63 basis points goes against the proposed buy-low, sell-high trade. Across all five stocks the factor model’s score-to-forward-return rank correlations ranged from +0.011 to +0.036. The forecast labels use the close after entry through the next close. [Per-stock forward-return evidence](results/factor-reversal.csv)

The preselected ETF pair had training hedge estimates between 0.83 and 1.30. None of its 36 training windows rejected the Engle–Granger null of no cointegration at the 5% level. These windows overlap. The pair’s small price loss and repeated two-leg trading costs explain most of the final $6,858 loss. [Pair fit history](results/pair-fits.csv)

## Independent LEAN replay and cash-only case

The official LEAN engine from `quantconnect/lean:18324` ran the same shared signals against the adjusted daily OHLCV export. It used whole-share market-on-close orders. All six runs reported `Completed` with zero ending holdings. The Python research ledger uses fractional adjusted-price units. LEAN also rounds imported equity quotes to four decimals and applies its own order and fee mechanics. The table reports total returns since training began with uninvested cash. [LEAN replay figures](results/lean-replay.csv)

| Strategy | LEAN hedged return | LEAN hedged orders | Python cash-only return | LEAN cash-only return |
| --- | ---: | ---: | ---: | ---: |
| Pair | −6.75% | 2,832 | +17.96% | +17.94% |
| Factor | −20.89% | 6,035 | +41.99% | +41.94% |
| PCA | −30.84% | 6,807 | +41.12% | +41.11% |

The cash-only variant buys oversold stocks or the first ETF leg and carries no hedge. Its average gross exposure ranged from 10.39% to 17.15%, and its realized beta to SPY ranged from 0.140 to 0.298. Its positive returns in a rising equity market address a different, directional hypothesis. [Cash-only research figures](results/cash-only-summary.csv)

## Reproduce this snapshot

Use the download and backtest commands in the [run guide](../README.md#run-the-project). The Yahoo Finance snapshot was retrieved on December 10, 2026. The adjusted-close CSV SHA-256 was `8cce2746f16fd6fafa7977af77bb656aeb9360ee49684b8df12d1a008e4469ba`. The LEAN replay used the same download. Code revision `be7df468c003850c095b70fb9d7e998bf70038bb` produced these results. The reference execution ran the official LEAN binaries directly on .NET 10 with local data. The repository also provides the Docker command for the same pinned engine.

This study uses a fixed set of surviving semiconductor companies. Short availability and borrow fees are assumptions. Changes in universe, execution timing or thresholds define new experiments. [Strategy and evaluation protocol](methodology.md)
