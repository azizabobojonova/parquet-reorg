from __future__ import annotations

import argparse
import os
import sys

import duckdb

from . import (build_workload, calibrate, dataset_schema, format_plan, plan,
               read_csv_log, reorganize)
from .config import CONFIG_NAME, build_config, load_raw, save_raw
from .footers import scan_dataset_files


def _calibrate(path: str) -> int:
    """Замеряет скорости и записывает их в parquet_reorg.toml (остальные ключи сохраняются)."""
    files = scan_dataset_files(path)[:30]
    if not files:
        print("нет parquet-файлов", file=sys.stderr)
        return 1
    p = calibrate(files)
    raw = load_raw()
    raw.update(scan_mbps=max(round(p.scan_bps / 1e6, 1), 0.1),
               rewrite_mbps=max(round(p.rewrite_bps / 1e6, 1), 0.1),
               rewrite_fixed_s=round(p.rewrite_fixed_s, 3))
    save_raw(raw)
    print(f"записано в {CONFIG_NAME}: scan_mbps={raw['scan_mbps']}, rewrite_mbps={raw['rewrite_mbps']}, "
          f"rewrite_fixed_s={raw['rewrite_fixed_s']}")
    if sum(os.path.getsize(f) for f in files) < 100e6:
        print("внимание: образец меньше 100 МБ, замер скоростей будет неточным", file=sys.stderr)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="parquet_reorg", description="TTL-aware cost-benefit реорганизация Parquet для DuckDB")
    ap.add_argument("command", choices=["plan", "run", "calibrate"])
    ap.add_argument("path", help="папка датасета (или файл для calibrate)")
    ap.add_argument("--log-csv", help="CSV с колонками ts,sql (лог запросов)")
    ap.add_argument("--ttl-days", type=float, default=30, help="срок жизни данных, сутки")
    ap.add_argument("--budget-seconds", type=float, help="потолок стоимости перезаписей за прогон")
    a = ap.parse_args(argv)

    if a.command == "calibrate":
        return _calibrate(a.path)
    if not a.log_csv:
        ap.error("нужен --log-csv")
    cfg, log_days = build_config(a.ttl_days, a.budget_seconds)
    files = scan_dataset_files(a.path)
    if not files:
        print("нет parquet-файлов", file=sys.stderr); return 1
    con = duckdb.connect()
    w = build_workload(read_csv_log(a.log_csv), dataset_schema(files[0]), con, window_days=log_days)
    decisions = plan(a.path, w, cfg)
    print(f"запросов в логе: {w.n_queries}, форм с предикатами: {w.n_shapes}, период {w.span_days:.1f} дн\n")
    print(format_plan(decisions))
    if a.command == "run":
        for d in decisions:
            if d.action == "reorganize":
                print("->", reorganize(d, row_group_rows=cfg.cost.row_group_rows))
    return 0
