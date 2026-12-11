"""Read aligned daily adjusted closes or acquire them explicitly from Yahoo Finance."""
import csv
import hashlib
import json
import re
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from .strategy import MODES


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_panel(raw, symbols):
    if raw.index.has_duplicates:
        raise ValueError("duplicate session date in price data")
    if raw.empty:
        raise ValueError("empty price panel")
    missing = set(symbols) - set(raw.columns)
    if missing:
        raise ValueError(f"missing price columns: {sorted(missing)}")
    panel = raw.loc[:, list(symbols)].apply(pd.to_numeric, errors="raise").astype(float)
    sorted_input = panel.index.is_monotonic_increasing
    panel = panel.sort_index()
    bad = (panel <= 0) | np.isinf(panel)
    if bad.any().any():
        r, c = np.argwhere(bad.to_numpy())[0]
        raise ValueError(f"invalid adjusted close for {panel.columns[c]} on {panel.index[r].date()}")
    if panel.isna().all().any():
        raise ValueError(f"no prices for {panel.columns[panel.isna().all()].tolist()}")
    first = max(panel[c].first_valid_index() for c in panel)
    last = min(panel[c].last_valid_index() for c in panel)
    aligned = panel.loc[first:last].copy()
    if aligned.empty:
        raise ValueError("symbols have no common history")
    gaps = aligned.isna()
    if gaps.any().any():
        r, c = np.argwhere(gaps.to_numpy())[0]
        raise ValueError(f"missing interior close for {aligned.columns[c]} on "
                         f"{aligned.index[r].date()}; repair the source or choose a complete date range")
    quality = dict(input_rows=len(raw), aligned_rows=len(aligned),
                   trimmed_rows=len(raw) - len(aligned), input_was_sorted=sorted_input,
                   start=str(first.date()), end=str(last.date()),
                   missing_before_alignment=panel.isna().sum().astype(int).to_dict(),
                   max_calendar_gap_days=int(aligned.index.to_series().diff().dt.days.max())
                   if len(aligned) > 1 else 0)
    aligned.index.name = "Date"
    return aligned, quality


def read_prices(path, symbols):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), [])
    if not header or header[0].lower() != "date" or len(set(header)) != len(header):
        raise ValueError("CSV needs a first column named Date and unique ticker columns")
    frame = pd.read_csv(path, index_col=0, encoding="utf-8-sig")
    frame.index = pd.to_datetime(frame.index.astype(str), format="%Y-%m-%d", errors="raise")
    if frame.index.hasnans:
        raise ValueError("missing session date")
    panel, quality = validate_panel(frame, symbols)
    fingerprint = file_hash(path)
    source = dict(kind="user CSV", filename=path.name, sha256=fingerprint,
                  adjustment="split/dividend-adjusted closes supplied by user")
    sidecar = path.with_suffix(".source.json")
    if sidecar.exists():
        details = json.loads(sidecar.read_text(encoding="utf-8"))
        if details.get("sha256") != fingerprint:
            raise ValueError("price CSV and source metadata hashes differ")
        source.update(details)
    return panel, quality, source


def yahoo_bars(ticker, start, end, include_ohlcv=False):
    def midnight(day):
        return int(datetime.combine(day, datetime.min.time(), timezone.utc).timestamp())

    params = urlencode(dict(period1=midnight(start), period2=midnight(end + timedelta(days=1)),
                            interval="1d", events="history", includeAdjustedClose="true"))
    endpoint = "https://query1.finance.yahoo.com/v8/finance/chart/"
    url = endpoint + quote(ticker, safe="") + "?" + params
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; statarb-research/1.0)"})
    try:
        with urlopen(request, timeout=40) as response:
            chart = json.load(response)["chart"]
        if chart.get("error"):
            raise ValueError(str(chart["error"]))
        result = chart["result"][0]
        closes = result["indicators"]["adjclose"][0]["adjclose"]
        dates = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_localize(None).normalize()
        bars = pd.DataFrame({"close": closes}, index=dates, dtype=float)
        if include_ohlcv:
            quote_data = result["indicators"]["quote"][0]
            ratio = bars.close / np.asarray(quote_data["close"], dtype=float)
            for field in ("open", "high", "low"):
                bars[field] = np.asarray(quote_data[field], dtype=float) * ratio
            bars["volume"] = quote_data["volume"]
    except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
        raise ValueError(f"Yahoo Finance could not supply adjusted closes for {ticker}: {error}") from error
    if bars.index.has_duplicates:
        raise ValueError(f"Yahoo Finance returned duplicate dates for {ticker}")
    return bars.loc[str(start):str(end)]


def export_lean_equities(folder, bars, dates):
    """Write dividend/split-adjusted daily OHLCV directly with identity factor files."""
    equity = folder / "equity" / "usa"
    for section in ("daily", "map_files", "factor_files"):
        (equity / section).mkdir(parents=True)
    start = dates[0].strftime("%Y%m%d")
    for ticker, frame in bars.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", ticker):
            raise ValueError(f"LEAN US equity export requires a simple equity ticker: {ticker}")
        symbol = ticker.lower()
        series = frame.loc[dates, ["open", "high", "low", "close", "volume"]]
        numeric = series.to_numpy(dtype=float)
        if (not np.isfinite(numeric).all() or (numeric[:, :4] <= 0).any() or
                (numeric[:, 4] < 0).any()):
            raise ValueError(f"missing or invalid OHLCV for {ticker}")
        scaled = np.rint(numeric[:, :4] * 10_000).astype(np.int64)
        if (scaled < 1).any():
            raise ValueError(f"{ticker} falls below LEAN daily data price precision")
        lines = []
        for day, (o, h, low, close), volume in zip(dates, scaled, numeric[:, 4]):
            lines.append(f"{day:%Y%m%d} 00:00,{o},{h},{low},{close},{int(volume)}")
        with zipfile.ZipFile(equity / "daily" / f"{symbol}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(f"{symbol}.csv", "\n".join(lines) + "\n")
        (equity / "map_files" / f"{symbol}.csv").write_text(
            f"{start},{symbol}\n20501231,{symbol}\n", encoding="ascii")
        (equity / "factor_files" / f"{symbol}.csv").write_text(
            f"{start},1,1,1\n20501231,1,1,1\n", encoding="ascii")


def download_prices(cfg, start, end, destination, lean_data=None):
    start, end = date.fromisoformat(start), date.fromisoformat(end)
    if start > end:
        raise ValueError("start must be on or before end")
    destination = Path(destination)
    sidecar = destination.with_suffix(".source.json")
    if destination.exists() or sidecar.exists():
        raise ValueError("choose a new output filename to preserve the existing snapshot")
    lean_data = Path(lean_data) if lean_data is not None else None
    if lean_data is not None and lean_data.exists():
        raise ValueError("choose a new LEAN data directory")
    symbols = cfg.symbols(MODES)
    bars = {s: yahoo_bars(s, start, end, include_ohlcv=lean_data is not None) for s in symbols}
    panel, quality = validate_panel(pd.DataFrame({s: b.close for s, b in bars.items()}), symbols)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "prices.csv"
        panel.to_csv(staged, float_format="%.12g")
        info = dict(kind="Yahoo Finance chart API", field="indicators.adjclose", interval="1d",
                    retrieved_utc=datetime.now(timezone.utc).isoformat(), requested_start=str(start),
                    requested_end=str(end), sha256=file_hash(staged), quality_at_download=quality,
                    symbols=symbols)
        meta = Path(temp) / "source.json"
        meta.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        if lean_data is not None:
            lean_data.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=lean_data.parent) as lean_tmp:
                root = Path(lean_tmp) / "snapshot"
                export_lean_equities(root, bars, panel.index)
                lean_info = dict(info, normalization="adjusted OHLC, identity adjustment factors",
                                 volume="vendor-reported daily volume")
                (root / "source.json").write_text(json.dumps(lean_info, indent=2) + "\n", encoding="utf-8")
                root.rename(lean_data)
        meta.replace(sidecar)
        staged.replace(destination)
    return quality


def synthetic_prices(cfg, n=1000, seed=7):
    """A deterministic process with planted stationary deviations, for software checks."""
    if n < 2:
        raise ValueError("demo needs at least two rows")
    rng = np.random.default_rng(seed)
    symbols = cfg.symbols(MODES)
    market = rng.normal(0.00015, 0.009, n)
    sector = 0.85 * market + rng.normal(0, 0.006, n)

    def deviation():
        innovations = rng.normal(0, 0.012, n)
        level = np.zeros(n)
        for i in range(1, n):
            level[i] = 0.84 * level[i - 1] + innovations[i]
        return level

    logs = {s: 4.5 + np.cumsum(sector + rng.normal(0, 0.004, n)) for s in symbols}
    logs[cfg.benchmark] = 4.6 + np.cumsum(market)
    for i, s in enumerate(cfg.factors):
        factor = market if i == 0 else sector + rng.normal(0, 0.001, n) * (i - 1)
        logs[s] = 4.5 + np.cumsum(factor)
    for i, s in enumerate(cfg.stocks):
        logs[s] = 4.2 + np.cumsum((0.2 + 0.04 * i) * market + 0.8 * sector) + deviation()
    a, b = cfg.pair
    logs[a] = 0.3 + 0.97 * logs[b] + 0.20 * deviation()
    dates = pd.bdate_range("2015-01-02", periods=n, name="Date")
    return pd.DataFrame({s: np.exp(logs[s]) for s in symbols}, index=dates)
