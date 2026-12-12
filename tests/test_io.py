import io
import json
from datetime import date
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest

from src.cli import main
from src.lean import stage_lean
from src.data import file_hash, read_prices, validate_panel, yahoo_bars
from src.strategy import Config


def test_aligns_only_common_history_without_filling_missing_prices():
    dates = pd.date_range("2020-01-01", periods=5)
    frame = pd.DataFrame({"A": [np.nan, 2, 3, 4, 5], "B": [1, 2, 3, 4, np.nan]}, index=dates)
    aligned, quality = validate_panel(frame.iloc[::-1], ["A", "B"])
    assert list(aligned.index) == list(dates[1:-1])
    assert quality["trimmed_rows"] == 2 and not quality["input_was_sorted"]
    frame.loc[dates[2], "A"] = np.nan
    with pytest.raises(ValueError, match="missing interior close"):
        validate_panel(frame, ["A", "B"])


@pytest.mark.parametrize("content,match", [
    ("Date,A,A\n2020-01-01,1,2\n", "unique ticker"),
    ("Date,A\n2020-01-01,1\n2020-01-01,2\n", "duplicate session"),
    ("Date,A\n2020-01-01,0\n", "invalid adjusted"),
    ("Date,B\n2020-01-01,1\n", "missing price columns"),
])
def test_bad_inputs_fail_clearly(tmp_path, content, match):
    path = tmp_path / "prices.csv"
    path.write_text(content)
    with pytest.raises(ValueError, match=match):
        read_prices(path, ["A"])


def test_verify_checks_published_hash_even_if_local_metadata_matches(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("src.cli.ROOT", tmp_path)
    prices = tmp_path / "prices.csv"
    prices.write_bytes(b"Date,A\n2020-01-01,1\n")
    manifest = tmp_path / "docs/results/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"source": {"sha256": file_hash(prices)}}))
    command = ["verify", "--prices", str(prices)]
    main(command)
    assert file_hash(prices) in capsys.readouterr().out

    prices.write_bytes(b"Date,A\n2020-01-01,2\n")
    prices.with_suffix(".source.json").write_text(json.dumps({"sha256": file_hash(prices)}))
    with pytest.raises(SystemExit) as error:
        main(command)
    assert error.value.code == 2
    assert "differs from the published price CSV" in capsys.readouterr().err


def test_vendor_adapter_selects_adjusted_closes_and_includes_end(monkeypatch):
    timestamp = 1577889000  # 2020-01-01 UTC
    payload = {"chart": {"result": [{"timestamp": [timestamp],
               "indicators": {"quote": [{"close": [100]}], "adjclose": [{"adjclose": [92]}]}}]}}
    def get(request, timeout):
        query = parse_qs(urlparse(request.full_url).query)
        assert int(query["period2"][0]) - int(query["period1"][0]) == 86400
        return io.BytesIO(json.dumps(payload).encode())
    monkeypatch.setattr("src.data.urlopen", get)
    assert yahoo_bars("ABC", date(2020, 1, 1), date(2020, 1, 1)).close.iloc[0] == 92


def test_cli_outputs_complete_runs_and_preserves_existing_output(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps(dict(train=48, refit=20, z_window=15, state_window=4)))
    output = tmp_path / "result"
    command = ["demo", "--rows", "100", "--config", str(settings), "--out", str(output)]
    main(command)
    metadata = json.loads((output / "manifest.json").read_text())
    assert metadata["source"]["kind"] == "SYNTHETIC"
    assert metadata["data_quality"]["aligned_rows"] == 100
    assert (output / "performance.png").stat().st_size > 1000
    summary = pd.read_csv(output / "summary.csv")
    assert set(summary.strategy) == {"pair", "factor", "pca"}
    for mode in summary.strategy:
        assert {p.name for p in (output / mode).iterdir()} == {
            "daily.csv", "weights.csv", "trades.csv", "signals.csv", "fits.csv",
            "reversal.csv", "fold_performance.csv"}
    with pytest.raises(SystemExit):
        main(command)


def test_prepare_lean_copies_exact_core_and_settings(tmp_path):
    from src.report import ROOT
    out = tmp_path / "Research"
    stage_lean(out, Config(), "pca", "2017-01-01", "2020-01-01")
    assert (out / "strategy.py").read_bytes() == (ROOT / "src/strategy.py").read_bytes()
    compile((out / "main.py").read_text(), "main.py", "exec")
    params = json.loads((out / "config.json").read_text())["parameters"]
    assert params["strategy"] == "pca" and Config.from_dict(json.loads(params["settings"])) == Config()


def test_lean_export_keeps_adjusted_ohlcv_and_replay_provenance(tmp_path, monkeypatch):
    import zipfile
    from src.data import download_prices
    from src.lean import LEAN_IMAGE, prepare_run

    cfg = Config()
    times = [1577975400, 1578061800]  # January 2 and 3, 2020
    payload = {"chart": {"result": [{"timestamp": times, "indicators": {
        "quote": [{"open": [98, 51], "high": [103, 53], "low": [96, 50],
                   "close": [100, 52], "volume": [1200, 2400]}],
        "adjclose": [{"adjclose": [50, 52]}]}}]}}
    monkeypatch.setattr("src.data.urlopen", lambda req, timeout: io.BytesIO(json.dumps(payload).encode()))
    snapshot = tmp_path / "market.csv"
    lean_data = tmp_path / "lean"
    download_prices(cfg, "2020-01-02", "2020-01-03", snapshot, lean_data)
    panel, _, meta = read_prices(snapshot, cfg.symbols(("factor",)))
    assert panel["SPY"].tolist() == [50, 52]
    with zipfile.ZipFile(lean_data / "equity/usa/daily/spy.zip") as archive:
        first = archive.read("spy.csv").decode().splitlines()[0]
    assert first == "20200102 00:00,490000,515000,480000,500000,1200"
    assert (lean_data / "equity/usa/factor_files/spy.csv").read_text().splitlines()[0] == "20200102,1,1,1"
    dest = tmp_path / "engine"
    equity = prepare_run(lean_data, dest, cfg, "factor", "2020-01-02", "2020-01-03")
    assert equity == lean_data / "equity/usa"
    manifest = json.loads((dest / "manifest.json").read_text())
    launch = json.loads((dest / "launcher.json").read_text())
    assert manifest["image"] == LEAN_IMAGE and manifest["source"]["sha256"] == meta["sha256"]
    assert len(manifest["input_hashes"]) == 3 * len(cfg.symbols(("factor",)))
    assert launch["environment"] == "backtesting" and launch["parameters"]["strategy"] == "factor"
    with pytest.raises(ValueError, match="new output"):
        download_prices(cfg, "2020-01-02", "2020-01-03", snapshot)
