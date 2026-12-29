import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import pytest
from parquet_reorg.cli import main
from parquet_reorg.config import build_config, save_raw, CONFIG_NAME
from test_model import make_ds


def test_config_overrides(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save_raw({"min_roi": 3.0, "scan_mbps": 100.0, "bucket_days": 2.0, "age_from": "mtime"})
    cfg, _ = build_config(15, 60)
    assert cfg.ttl_days == 15 and cfg.budget_seconds == 60 and cfg.bucket_days == 2
    assert cfg.cost.min_roi == 3.0 and cfg.cost.scan_bps == 100e6


def test_unknown_key_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save_raw({"nope": 1})
    with pytest.raises(ValueError):
        build_config(30, None)


def test_only_three_flags(capsys):
    with pytest.raises(SystemExit):
        main(["plan", "x", "--min-roi", "2"])


def test_cli_calibrate_then_plan(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    root = str(tmp_path / "ds"); make_ds(root, days=3, rows=20000)
    log = tmp_path / "q.csv"
    log.write_text('ts,sql\n,"SELECT 1 FROM read_parquet(\'x\') WHERE customer_id = 5 AND ts >= now() - INTERVAL 30 DAY"\n')
    assert main(["calibrate", root]) == 0
    assert os.path.exists(CONFIG_NAME)
    assert main(["plan", root, "--log-csv", str(log), "--ttl-days", "30"]) == 0
    assert "группа" in capsys.readouterr().out
