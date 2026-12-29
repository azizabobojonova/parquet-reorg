"""Калибровка скоростей сканирования и перезаписи на реальном железе."""
from __future__ import annotations

import os
import tempfile
import time

import duckdb
import numpy as np

from .model import CostParams


def calibrate(sample_files: str | list[str], base: CostParams | None = None, repeats: int = 2) -> CostParams:
    """Меряет scan_bps, rewrite_bps и фиксированные накладные расходы перезаписи.

    sample_files - файл или список файлов суммарно хотя бы на сотни МБ (иначе замер съедят накладные расходы).
    """
    p = base or CostParams()
    files = [sample_files] if isinstance(sample_files, str) else list(sample_files)
    size = sum(os.path.getsize(f) for f in files)
    con = duckdb.connect()
    src = "[" + ", ".join("'" + f.replace("'", "''") + "'" for f in files) + "]"
    scan = []
    for _ in range(repeats):
        t = time.perf_counter()
        con.execute(f"SELECT sum(hash(t)) FROM read_parquet({src}) t").fetchall()
        scan.append(time.perf_counter() - t)
    first = con.execute(f"SELECT column_name FROM (DESCRIBE SELECT * FROM read_parquet({src})) LIMIT 1").fetchone()[0]
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "x.parquet")
        t = time.perf_counter()
        con.execute(f"COPY (SELECT * FROM read_parquet({src}) ORDER BY \"{first}\") TO '{out}' (FORMAT PARQUET, COMPRESSION zstd)")
        rw = time.perf_counter() - t
        t = time.perf_counter()   # фикс. накладные: перезапись крошечной выборки
        con.execute(f"COPY (SELECT * FROM read_parquet({src}) LIMIT 1) TO '{out}' (FORMAT PARQUET)")
        fixed = time.perf_counter() - t
    p.scan_bps = size / max(min(scan), 1e-6)
    p.rewrite_bps = size / max(rw, 1e-6)
    p.rewrite_fixed_s = fixed
    return p


def calibrate_scan_from_queries(root: str, sqls: list[str], base: CostParams | None = None, con=None) -> CostParams:
    """Подгоняет scan_bps под РЕАЛЬНЫЕ запросы.

    Запрос с фильтром читает не все колонки row group'а, поэтому «скорость скана по всем байтам файла»
    завышает стоимость. Здесь бежим по образцу запросов, замеряем время и делим на байты row group'ов,
    которые модель считает непропущенными: scan_bps = sum(байты) / sum(время - накладные на файлы).
    """
    from .footers import dataset_schema, scan_dataset_files
    from .model import current_read, make_group
    from .planner import PlannerConfig, build_groups
    from .workload import build_workload
    from .querylog import QueryRecord

    p = base or CostParams()
    con = con or duckdb.connect()
    paths = scan_dataset_files(root)
    cols = dataset_schema(paths[0])
    groups = build_groups(root, PlannerConfig(ttl_days=1e9), cols)
    lst = "[" + ", ".join("'" + f.replace("'", "''") + "'" for f in paths) + "]"

    num = [c for c, k in cols.items() if k == "numeric"]
    if num:
        c = num[0]
        lo = min(float(np.nanmin(g.mins[c])) for g in groups if np.isfinite(g.mins[c]).any())
        q = f'SELECT count(*) FROM read_parquet({lst}) WHERE "{c}" < {lo - 1.0}'
        con.execute(q).fetchall()
        t = time.perf_counter()
        for _ in range(3):
            con.execute(q).fetchall()
        p.file_open_s = (time.perf_counter() - t) / 3 / len(paths)
    
    tot_bytes = tot_time = 0.0
    for sql in sqls:
        w = build_workload([QueryRecord(None, sql)], cols, con, window_days=1)
        if w.n_shapes == 0:
            continue
        b = files = 0.0
        for g in groups:
            _, cb, _, fc, _ = current_read(g, w, 0.0)
            b += float(cb[0]); files += float(fc[0])
        t = time.perf_counter()
        con.execute(sql).fetchall()
        dt_ = time.perf_counter() - t
        tot_bytes += b
        tot_time += max(dt_ - files * p.file_open_s, dt_ * 0.1)
    if tot_bytes > 0:
        p.scan_bps = tot_bytes / tot_time
    return p
