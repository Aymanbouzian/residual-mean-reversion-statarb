"""Stage and run the official QuantConnect LEAN backtest image on local equity data."""
import json
import shutil
import subprocess
from dataclasses import asdict
from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import file_hash
from .report import ROOT, revision, write_json

LEAN_IMAGE = "quantconnect/lean:18324"


def stage_lean(dest, cfg, mode, start, end):
    if date.fromisoformat(start) > date.fromisoformat(end):
        raise ValueError("start must be on or before end")
    dest = Path(dest)
    if dest.exists():
        raise ValueError("choose a new LEAN project directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        project = Path(tmp) / "project"
        project.mkdir()
        shutil.copy2(ROOT / "algorithms" / "ResidualStatArb" / "main.py", project / "main.py")
        shutil.copy2(ROOT / "src" / "strategy.py", project / "strategy.py")
        code = revision()
        write_json(project / "config.json", {
            "algorithm-language": "Python",
            "description": "Walk-forward residual mean reversion research backtest",
            "parameters": {"strategy": mode, "settings": json.dumps(asdict(cfg)),
                           "start": start, "end": end, "source-revision": code["commit"] or code["source_sha256"]}})
        project.rename(dest)


def prepare_run(data_root, dest, cfg, mode, start, end):
    data_root, dest = Path(data_root), Path(dest)
    equity = data_root / "equity" / "usa"
    if not equity.is_dir():
        raise ValueError("LEAN data root must contain equity/usa; use download --lean-data")
    files = {}
    for symbol in cfg.symbols((mode,)):
        ticker = symbol.lower()
        for section, extension in (("daily", "zip"), ("map_files", "csv"), ("factor_files", "csv")):
            file = equity / section / f"{ticker}.{extension}"
            if not file.is_file():
                raise ValueError(f"missing LEAN input: {file}")
            files[file.relative_to(equity).as_posix()] = file_hash(file)
    if dest.exists():
        raise ValueError(f"output directory already exists: {dest}")
    meta = data_root / "source.json"
    source = json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {"kind": "user LEAN data"}
    coverage = source.get("quality_at_download", {})
    if coverage and (date.fromisoformat(start) > date.fromisoformat(coverage["end"]) or
                     date.fromisoformat(end) < date.fromisoformat(coverage["start"])):
        raise ValueError("requested dates do not intersect the downloaded snapshot")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        staged = Path(temp) / "run"
        stage_lean(staged / "project", cfg, mode, start, end)
        params = json.loads((staged / "project/config.json").read_text(encoding="utf-8"))["parameters"]
        base = json.loads((ROOT / "algorithms/ResidualStatArb/launcher.json").read_text(encoding="utf-8"))
        base["parameters"] = params
        write_json(staged / "launcher.json", base)
        write_json(staged / "manifest.json", dict(
            created_utc=datetime.now(timezone.utc).isoformat(), **revision(), image=LEAN_IMAGE,
            source=source, input_hashes=files, start=start, end=end, strategy=mode, settings=asdict(cfg),
            output=str(dest), execution="next-session market-on-close orders in LEAN"))
        staged.rename(dest)
    return equity


def lean_backtest(data_root, dest, cfg, mode, start, end):
    if not shutil.which("docker"):
        raise ValueError("Docker is required for lean-backtest")
    dest = Path(dest)
    equity = prepare_run(data_root, dest, cfg, mode, start, end)
    command = ["docker", "run", "--rm", "-v", f"{dest.resolve()}:/results",
               "-v", f"{equity.resolve()}:/Lean/Data/equity/usa:ro", LEAN_IMAGE,
               "--config", "/results/launcher.json"]
    result = subprocess.run(command, check=False)
    summary = dest / "ResidualStatArb-summary.json"
    if result.returncode or not summary.is_file():
        raise ValueError(f"LEAN did not produce a successful backtest; outputs: {dest}")
    report = json.loads(summary.read_text(encoding="utf-8-sig"))
    state = report["state"]
    if state.get("Status") != "Completed" or state.get("RuntimeError"):
        raise ValueError(f"LEAN ended with {state.get('Status')}: {state.get('RuntimeError')}")
    return report["statistics"]
