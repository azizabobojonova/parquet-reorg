"""Чтение метаданных Parquet-файлов (футеров): min/max по row group'ам.

Данные не читаются - только футер, поэтому анализ дешёвый.
"""
from __future__ import annotations

import datetime as dt
import decimal
import glob
import os
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_EPOCH = dt.datetime(1970, 1, 1)


def column_kind(arrow_type: pa.DataType) -> str | None:
    """numeric / temporal / string - то, для чего у Parquet есть осмысленные min/max."""
    t = pa.types
    if t.is_boolean(arrow_type) or t.is_integer(arrow_type) or t.is_floating(arrow_type) or t.is_decimal(arrow_type):
        return "numeric"
    if t.is_temporal(arrow_type):
        return "temporal"
    if t.is_string(arrow_type) or t.is_large_string(arrow_type) or t.is_binary(arrow_type):
        return "string"
    return None


def to_num(v, kind: str | None = None) -> float | None:
    """Монотонное отображение значения в float (для сравнения диапазонов).

    Строки отображаются по первым 8 байтам - порядок сохраняется нестрого,
    для оценки перекрытий диапазонов этого достаточно.
    """
    if v is None:
        return None
    if isinstance(v, str) and kind in ("numeric", "temporal"):
        try:
            v = float(v) if kind == "numeric" else dt.datetime.fromisoformat(v)
        except ValueError:
            return None
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float, decimal.Decimal)):
        return float(v)
    if isinstance(v, dt.datetime):
        return v.timestamp() if v.tzinfo else (v - _EPOCH).total_seconds()
    if isinstance(v, dt.date):
        return float((v - _EPOCH.date()).days * 86400)
    if isinstance(v, dt.time):
        return float(v.hour * 3600 + v.minute * 60 + v.second)
    if isinstance(v, str):
        v = v.encode("utf-8", "ignore")
    if isinstance(v, (bytes, bytearray)):
        return float(int.from_bytes(bytes(v[:8]).ljust(8, b"\0"), "big")) / 2.0**64
    return None


@dataclass
class FileInfo:
    path: str
    size: int
    mtime: float
    num_rows: int
    rg_rows: np.ndarray            # [R] строк в row group
    rg_bytes: np.ndarray           # [R] сжатых байт в row group
    mins: dict[str, np.ndarray]    # колонка -> [R] min (nan, если статистики нет)
    maxs: dict[str, np.ndarray]


def scan_dataset_files(root: str, pattern: str = "**/*.parquet") -> list[str]:
    if os.path.isfile(root):
        return [root]
    return sorted(glob.glob(os.path.join(root, pattern), recursive=True))


def dataset_schema(path: str) -> dict[str, str]:
    """Плоские колонки датасета с их 'видом' (numeric/temporal/string)."""
    schema = pq.ParquetFile(path).schema_arrow
    out = {}
    for f in schema:
        k = column_kind(f.type)
        if k:
            out[f.name] = k
    return out


def read_file_info(path: str, columns: dict[str, str]) -> FileInfo:
    pf = pq.ParquetFile(path)
    md = pf.metadata
    st = os.stat(path)
    n_rg = md.num_row_groups
    rows = np.zeros(n_rg)
    byts = np.zeros(n_rg)
    mins = {c: np.full(n_rg, np.nan) for c in columns}
    maxs = {c: np.full(n_rg, np.nan) for c in columns}
    for r in range(n_rg):
        rg = md.row_group(r)
        rows[r] = rg.num_rows
        b = 0
        for j in range(rg.num_columns):
            col = rg.column(j)
            b += col.total_compressed_size
            name = col.path_in_schema
            if name in columns and col.statistics is not None and col.statistics.has_min_max:
                s = col.statistics
                lo, hi = to_num(s.min, columns[name]), to_num(s.max, columns[name])
                if lo is not None and hi is not None:
                    mins[name][r], maxs[name][r] = lo, hi
        byts[r] = b
    return FileInfo(path, st.st_size, st.st_mtime, md.num_rows, rows, byts, mins, maxs)
