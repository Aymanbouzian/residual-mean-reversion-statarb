import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .data import download_prices, file_hash, read_prices, synthetic_prices, validate_panel
from .lean import lean_backtest, stage_lean
from .report import ROOT, run_report
from .strategy import Config, MODES

DEFAULT_PRICES = Path("data/semiconductors_2015_2024.csv")


def parser():
    app = argparse.ArgumentParser(description="Residual mean reversion research")
    commands = app.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="exercise the research pipeline with synthetic prices")
    demo.add_argument("--rows", type=int, default=1000)
    demo.add_argument("--seed", type=int, default=7)
    real = commands.add_parser("backtest", help="test a CSV of daily adjusted closes")
    real.add_argument("--prices", type=Path, required=True)
    verify = commands.add_parser("verify", help="compare a price CSV with the published backtest fingerprint")
    verify.add_argument("--prices", type=Path, default=DEFAULT_PRICES, help="price CSV (default: %(default)s)")
    acquire = commands.add_parser("download", help="save adjusted closes and a dated source manifest")
    lean = commands.add_parser("lean-project", help="assemble a self-contained QuantConnect project")
    lean.add_argument("--out", type=Path, required=True)
    engine = commands.add_parser("lean-backtest", help="run the official LEAN Docker engine on local equity data")
    engine.add_argument("--data", type=Path, required=True, help="LEAN data root containing equity/usa")
    engine.add_argument("--out", type=Path, help="new results directory")
    for sub in (lean, engine):
        sub.add_argument("--strategy", choices=MODES, default="factor")
    for sub in (acquire, lean, engine):
        sub.add_argument("--start", default="2015-01-01")
        sub.add_argument("--end", default="2024-12-31")
    acquire.add_argument("--lean-data", type=Path,
                         help="also export adjusted daily OHLCV to a new LEAN data directory")
    acquire.add_argument("--out", type=Path, default=DEFAULT_PRICES)
    for sub in (demo, real):
        sub.add_argument("--out", type=Path, help="new directory (default: dated directory under backtests)")
        sub.add_argument("--strategy", choices=(*MODES, "all"), default="all")
    for sub in (demo, real, lean, engine):
        sub.add_argument("--long-only", action="store_true", help="buy discounted names without hedging")
        sub.add_argument("--block-short", action="append", metavar="TICKER",
                         help="block sleeves that require shorting this ticker; repeatable")
    for sub in (demo, real, acquire, lean, engine):
        sub.add_argument("--config", type=Path, help="JSON object overriding Config defaults")
    return app


def main(argv=None):
    app = parser()
    args = app.parse_args(argv)
    try:
        if args.command == "verify":
            manifest = ROOT / "docs/results/manifest.json"
            expected = json.loads(manifest.read_text(encoding="utf-8"))["source"]["sha256"]
            actual = file_hash(args.prices)
            if actual != expected:
                raise ValueError(
                    f"{args.prices} differs from the published price CSV.\n"
                    f"Expected SHA-256 {expected}\nReceived SHA-256 {actual}"
                )
            print(f"{args.prices} matches the published price CSV. SHA-256 {actual}")
            return
        settings = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
        if getattr(args, "long_only", False):
            settings["long_only"] = True
        if getattr(args, "block_short", None):
            settings["blocked_shorts"] = args.block_short
        cfg = Config.from_dict(settings)
        if args.command == "download":
            info = download_prices(cfg, args.start, args.end, args.out, args.lean_data)
            print(f"{info['aligned_rows']} aligned sessions saved to {args.out}")
            return
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        if args.command == "lean-backtest":
            dest = args.out or Path("backtests") / ("lean-" + args.strategy + "-" + stamp)
            metrics = lean_backtest(args.data, dest, cfg, args.strategy, args.start, args.end)
            print(f"LEAN completed at {dest} | return {metrics['Net Profit']} | orders {metrics['Total Orders']}")
            return
        if args.command == "lean-project":
            stage_lean(args.out, cfg, args.strategy, args.start, args.end)
            print(f"LEAN project ready at {args.out}")
            return
        modes = MODES if args.strategy == "all" else (args.strategy,)
        universe = cfg.symbols(modes)
        if args.command == "demo":
            raw = synthetic_prices(cfg, args.rows, args.seed)
            prices, quality = validate_panel(raw, universe)
            source = dict(kind="SYNTHETIC", generator="src.data.synthetic_prices", seed=args.seed,
                          rows=args.rows, calendar="weekdays, including exchange holidays")
        else:
            prices, quality, source = read_prices(args.prices, universe)
        dest = args.out or Path("backtests") / (args.command + "-" + stamp)
        summary = run_report(prices, cfg, modes, source, quality, dest)
        print(f"Source: {source['kind']} | Results: {dest}")
        print(summary[["total_return", "cagr", "sharpe", "max_drawdown", "turnover"]].round(4))
    except (OSError, TypeError, ValueError) as error:
        app.exit(2, f"error: {error}\n")
