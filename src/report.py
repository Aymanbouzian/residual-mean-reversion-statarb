"""Persist each walk-forward run, its inputs and its out-of-sample evidence."""
import hashlib
import json
import os
import platform
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .analysis import diagnostics, performance
from .engine import backtest

ROOT = Path(__file__).resolve().parents[1]


def revision():
    env_commit = os.environ.get("STATARB_COMMIT")
    try:
        def git(*args):
            return subprocess.check_output(["git", "-C", str(ROOT), *args],
                                           text=True, stderr=subprocess.DEVNULL).strip()
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = env_commit or None, None
    code = hashlib.sha256()
    files = [ROOT / "run.py", *ROOT.glob("src/*.py"), *ROOT.glob("algorithms/**/*.py"),
             *ROOT.glob("algorithms/**/*.json"), ROOT / "requirements.txt"]
    for file in sorted(files):
        code.update(file.relative_to(ROOT).as_posix().encode() + b"\0" + file.read_bytes())
    return dict(commit=commit, working_tree_dirty=dirty, source_sha256=code.hexdigest())


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def chart(runs, out, source):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.5), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": [1.45, 1, 1]})
    colors = {"pair": "#1864ab", "factor": "#007f65", "pca": "#a34729"}
    for run in runs:
        daily = run.daily
        args = dict(color=colors[run.mode], lw=1.1, label=run.mode.upper())
        axes[0].plot(daily.index, daily.nav / daily.nav.iloc[0], **args)
        axes[1].plot(daily.index, daily.drawdown, **args)
        axes[2].plot(daily.index, daily.gross_exposure.rolling(21, min_periods=1).mean(), **args)
    bench = runs[0].daily.benchmark_nav
    axes[0].plot(bench.index, bench / bench.iloc[0], color="#495057", ls="--", lw=1.1,
                 label="Benchmark")
    axes[0].set(title="Walk-forward results  |  " + source, ylabel="Growth of $1 (log scale)",
                yscale="log")
    axes[0].legend(ncol=4, loc="upper left")
    axes[1].set_ylabel("Net drawdown")
    axes[2].set_ylabel("Gross exposure\n21-session average")
    for ax in axes:
        ax.grid(alpha=0.18)
        ax.spines[["right", "top"]].set_visible(False)
    for ax in axes[1:]:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[2].set_xlabel("Out-of-sample date")
    fig.savefig(out, dpi=145)
    plt.close(fig)


def run_report(prices, cfg, modes, source, quality, destination):
    dest = Path(destination)
    if dest.exists():
        raise ValueError(f"output directory already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    code = revision()
    summary = []
    runs = []
    with TemporaryDirectory(dir=dest.parent) as temp:
        staged = Path(temp) / "run"
        staged.mkdir()
        for mode in modes:
            run = backtest(prices, mode, cfg)
            runs.append(run)
            folder = staged / mode
            folder.mkdir()
            folds, signals, evidence = diagnostics(run, prices, cfg)
            run.daily.to_csv(folder / "daily.csv")
            run.weights.to_csv(folder / "weights.csv")
            run.trades.to_csv(folder / "trades.csv", index=False)
            signals.to_csv(folder / "signals.csv", index=False)
            folds.to_csv(folder / "fits.csv", index=False)
            evidence.to_csv(folder / "reversal.csv", index=False)
            fold_stats = [dict(fold=fold, **performance(group))
                          for fold, group in run.daily.groupby("fold")]
            pd.DataFrame(fold_stats).to_csv(folder / "fold_performance.csv", index=False)
            summary.append(dict(strategy=mode, **performance(run.daily)))
        comparison = pd.DataFrame(summary).set_index("strategy")
        comparison.to_csv(staged / "summary.csv")
        title = source["kind"] + (" | long only" if cfg.long_only else " | hedged")
        chart(runs, staged / "performance.png", title)
        write_json(staged / "manifest.json", dict(
            created_utc=datetime.now(timezone.utc).isoformat(), **code, settings=asdict(cfg),
            modes=list(modes), source=source, data_quality=quality, output=str(dest),
            python=platform.python_version(),
            packages={name: version(name) for name in ("numpy", "pandas", "scipy", "statsmodels", "matplotlib")},
            environment=os.environ.get("STATARB_IMAGE", "native Python"),
            oos_start=str(runs[0].daily.index[0].date()), oos_end=str(prices.index[-1].date()),
            financing="ACT/365 on beginning short notional and cash debit; zero cash yield/rebate",
            execution="signal at close t, share order fixed at t, fill at close t+1, terminal liquidation",
            sharpe="daily net returns; risk-free rate 0; sample std; 252 sessions"))
        staged.rename(dest)
    return comparison
