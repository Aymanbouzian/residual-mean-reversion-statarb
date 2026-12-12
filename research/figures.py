"""Figures for the historical research notebook and project overview."""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

INK = "#142e46"
MUTED = "#476076"
GRID = "#dce5ea"
TEAL = "#00766c"


def figure(title, subtitle, height, bounds):
    fig = plt.figure(figsize=(12, height), facecolor="white")
    fig.text(0.04, 1 - 0.40 / height, title, fontsize=19, weight="bold", color=INK)
    fig.text(0.04, 1 - 0.72 / height, subtitle, fontsize=12, color=MUTED)
    ax = fig.add_axes(bounds, facecolor="white")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9, labelsize=11, colors=MUTED)
    ax.set_axisbelow(True)
    return fig, ax


def plot_returns(returns):
    fig, ax = figure(
        "Cumulative net return",
        "Hedged strategies  ·  5 Jan 2016 to 31 Dec 2024  ·  After commissions, slippage and borrow",
        4.65, [0.086, 0.13, 0.74, 0.65],
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_yticks([0, -0.1, -0.2, -0.3])
    ax.set_xticks(returns.groupby(returns.index.year).head(1).index)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.margins(x=0, y=0.07)
    ax.grid(axis="y", color=GRID)
    ax.axhline(0, color=MUTED, lw=0.9)
    for key, label, color in [
        ("pair", "Pair", "#235ca6"), ("factor", "Factor", TEAL), ("pca", "PCA", "#b34b24")
    ]:
        series = returns[key]
        end = series.iloc[-1]
        ax.plot(series, color=color, lw=1.45)
        ax.plot(series.index[-1], end, "o", color=color, ms=6, clip_on=False)
        ax.text(1.025, end, f"{label}   {end:.2%}".replace("-", "−"),
                transform=ax.get_yaxis_transform(), va="center", weight="bold", fontsize=12, color=color)
    return fig


def plot_spreads(estimates):
    fig, ax = figure(
        "Did unusually weak stocks rebound?",
        "Mean forward residual after low scores minus high scores, in basis points  ·  Positive favors reversal",
        5.65, [0.19, 0.125, 0.49, 0.62],
    )
    ax.set_xlim(-125, 55)
    ax.set_xticks([-120, -90, -60, -30, 0, 30])
    ax.set_ylim(-0.55, 6.55)
    ax.grid(axis="x", color=GRID)
    ax.axvline(0, color=MUTED, lw=1.1)
    ax.axhline(1.5, color=GRID)
    ax.set_yticks([])
    for x, label in [(-0.30, "Stock or basket"), (1.13, "Gap"), (1.43, "95% interval")]:
        ax.text(x, 1.045, label, transform=ax.transAxes, fontsize=11, color=MUTED,
                ha="left" if x < 0 else "center", weight="bold")
    for y, row in zip(reversed(range(len(estimates))), estimates.itertuples()):
        basket = row.Index in ("All five", "Excluding AMD")
        color = TEAL if basket else INK
        ax.hlines(y, row.lower_bp, row.upper_bp, color=color, lw=2.3)
        ax.plot(row.spread_bp, y, "D" if basket else "o", color=color, ms=8, mec="white")
        style = dict(transform=ax.get_yaxis_transform(), va="center", color=color, fontsize=12)
        ax.text(-0.30, y, row.Index, weight="bold", **style)
        ax.text(1.13, y, f"{row.spread_bp:+.1f}".replace("-", "−"), ha="center", weight="bold", **style)
        interval = f"[{row.lower_bp:+.1f}, {row.upper_bp:+.1f}]"
        ax.text(1.43, y, interval.replace("-", "−"), ha="center", **style)
    fig.text(0.04, 0.028, "50,000 calendar-month bootstrap draws  ·  Equal stock weights in each basket",
             fontsize=10.5, color=MUTED)
    return fig
