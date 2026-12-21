"""Run the actual LEAN adapter against the same deterministic panel as the Python ledger."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

import numpy as np
import pandas as pd
import pytest

from src.data import export_lean_equities, synthetic_prices
from src.engine import backtest
from src.lean import lean_backtest, prepare_run
from src.strategy import Config, MODES


def run_local_lean(home, data, dest, cfg, mode, start, end):
    """Use the official launcher directly when only its .NET runtime files are installed."""
    for folder in ("market-hours", "symbol-properties"):
        shutil.copytree(home / "Data" / folder, data / folder)
    prepare_run(data, dest, cfg, mode, start, end)
    config = dest / "launcher.json"
    settings = json.loads(config.read_text())
    settings.update({
        "algorithm-location": str(dest / "project/main.py"),
        "python-additional-paths": [str(dest / "project")],
        "data-folder": str(data) + os.sep,
        "results-destination-folder": str(dest),
    })
    config.write_text(json.dumps(settings))
    if sys.platform == "win32":
        dll = Path(sys.base_prefix) / "python311.dll"
    else:
        dll = Path(sysconfig.get_config_var("LIBDIR")) / sysconfig.get_config_var("LDLIBRARY")
    env = dict(os.environ, PYTHONNET_PYDLL=str(dll), PYTHONHOME=sys.base_prefix,
               PYTHONPATH=os.pathsep.join([sysconfig.get_path("purelib"), str(dest / "project")]))
    subprocess.run(["dotnet", "QuantConnect.Lean.Launcher.dll", "--config", str(config)],
                   cwd=home / "Launcher/bin/Debug", env=env, timeout=120, check=True)


def assert_parity(run, dest):
    result = json.loads((dest / "ResidualStatArb.json").read_text(encoding="utf-8-sig"))
    assert result["state"]["Status"] == "Completed" and not result["state"]["RuntimeError"]
    events = json.loads((dest / "ResidualStatArb-order-events.json").read_text(encoding="utf-8-sig"))
    assert {e["status"] for e in events} == {"submitted", "filled"}
    fills = pd.DataFrame(e for e in events if e["status"] == "filled")
    assert len(fills) == len(result["orders"]) == len(run.trades) > 0
    assert fills.orderId.is_unique and fills.orderType.eq("marketOnClose").all()
    # US closes fall on the same UTC date, including across the March DST change.
    fills["date"] = pd.to_datetime(fills.time, unit="s").dt.normalize()
    fills["symbol"] = fills.symbolValue
    keys = ["date", "symbol"]
    actual = fills.set_index(keys, verify_integrity=True).sort_index()
    expected = run.trades.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(actual.index, expected.index)
    submitted = [result["orders"][str(i)]["createdTime"] for i in actual.orderId]
    np.testing.assert_array_equal(pd.to_datetime(submitted, utc=True).date, expected.signal_date.dt.date)
    np.testing.assert_array_equal(actual.fillQuantity, expected.shares)
    # LEAN embeds slippage in execution prices. Python debits it separately.
    price = expected.adjusted_close + expected.slippage / expected.shares
    np.testing.assert_allclose(actual.fillPrice, price, atol=1e-8, rtol=0)
    np.testing.assert_allclose(actual.orderFeeAmount, expected.fees, atol=1e-8, rtol=0)

    # Compare every close, including non-trading days for the strategy and final liquidation.
    points = result["charts"]["Strategy Equity"]["series"]["Equity"]["values"]
    equity = pd.Series({pd.Timestamp(row[0], unit="s"): row[-1] for row in points})
    closes = (run.daily.index + pd.Timedelta(hours=16)).tz_localize("America/New_York")
    nav = equity.loc[closes.tz_convert("UTC").tz_localize(None)]
    np.testing.assert_allclose(nav, run.daily.nav, atol=0.0001, rtol=0)
    assert float(result["statistics"]["End Equity"]) == pytest.approx(run.daily.nav.iloc[-1], abs=0.005)


@pytest.mark.skipif(os.getenv("LEAN_PARITY") != "1", reason="set LEAN_PARITY=1 to run LEAN")
@pytest.mark.parametrize("mode", MODES)
def test_lean_parity(tmp_path, mode):
    cfg = Config(train=30, refit=12, z_window=14, state_window=4)
    # Complete US sessions without early closes. Round once to LEAN's equity precision.
    start, end = "2024-01-02", "2024-04-25"
    dates = pd.bdate_range(start, end, freq="C", holidays=["2024-01-15", "2024-02-19", "2024-03-29"])
    prices = synthetic_prices(cfg, len(dates), seed=7).round(4)
    prices.index = dates
    run = backtest(prices, mode, cfg, whole_share_targets=True)
    assert run.daily.borrow.sum() > 0 and run.daily.gross_exposure.iloc[-1] == 0
    bars = {s: pd.DataFrame(dict(open=p, high=p, low=p, close=p, volume=1_000_000))
            for s, p in prices.items()}
    data, dest = tmp_path / "data", tmp_path / "result"
    export_lean_equities(data, bars, dates)
    if os.getenv("LEAN_HOME"):
        run_local_lean(Path(os.environ["LEAN_HOME"]).resolve(), data, dest, cfg, mode, start, end)
    else:
        lean_backtest(data, dest, cfg, mode, start, end)
    assert_parity(run, dest)
