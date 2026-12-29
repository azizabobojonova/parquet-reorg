"""Профиль нагрузки: набор «форм запросов» в виде массивов границ по колонкам."""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from .footers import to_num
from .querylog import PredicateExtractor, QueryRecord

INF = float("inf")


@dataclass
class ColumnPreds:
    lo: np.ndarray       # [S] нижняя граница (-inf, если нет)
    hi: np.ndarray       # [S]
    lo_rel: np.ndarray   # [S] bool: граница сдвигается со временем (now()-...)
    hi_rel: np.ndarray
    has: np.ndarray      # [S] bool: в запросе есть предикат по этой колонке


@dataclass
class Workload:
    n_shapes: int
    qps_per_shape: float                 # запросов/сутки, которые «представляет» одна форма
    cols: dict[str, ColumnPreds] = field(default_factory=dict)
    n_queries: int = 0
    span_days: float = 1.0
    unparsed: int = 0                    # запросов, из которых не удалось достать ни одного предиката

    @property
    def total_qpd(self) -> float:
        return self.n_shapes * self.qps_per_shape


def build_workload(records: list[QueryRecord], columns: dict[str, str], con, *,
                   window_days: float | None = None, max_shapes: int = 2000, seed: int = 0,
                   sql_filter=None) -> Workload:
    """records - записи лога; columns - колонки датасета {имя: вид}.

    window_days - за какой период собран лог (если в записях нет времени).
    sql_filter  - необязательная функция sql -> bool, чтобы оставить запросы к нужной таблице.
    """
    ex = PredicateExtractor(con)
    recs = [r for r in records if r.sql and r.sql.lstrip().lower().startswith(("select", "with", "from"))]
    if sql_filter:
        recs = [r for r in recs if sql_filter(r.sql)]
    times = [r.ts for r in recs if r.ts is not None]
    if window_days is None:
        window_days = max((max(times) - min(times)) / 86400.0, 1.0) if len(times) > 1 else 1.0

    rng = random.Random(seed)
    sample = recs if len(recs) <= max_shapes * 3 else rng.sample(recs, max_shapes * 3)
    shapes, unparsed = [], 0
    for r in sample:
        preds = ex.extract(r.sql, columns)
        merged: dict[str, list] = {}
        for p in preds:
            lo = to_num(p.lo, columns[p.column]) if p.lo is not None else None
            hi = to_num(p.hi, columns[p.column]) if p.hi is not None else None
            if (p.lo is not None and lo is None) or (p.hi is not None and hi is None):
                continue
            m = merged.setdefault(p.column, [-INF, INF, False, False])
            if lo is not None and lo > m[0]:
                m[0], m[2] = lo, p.lo_rel
            if hi is not None and hi < m[1]:
                m[1], m[3] = hi, p.hi_rel
        if merged:
            shapes.append(merged)
        else:
            unparsed += 1
    if len(shapes) > max_shapes:
        shapes = rng.sample(shapes, max_shapes)

    S = len(shapes)
    used = sorted({c for s in shapes for c in s})
    cols = {}
    for c in used:
        lo = np.full(S, -INF); hi = np.full(S, INF)
        lr = np.zeros(S, bool); hr = np.zeros(S, bool); has = np.zeros(S, bool)
        for i, s in enumerate(shapes):
            if c in s:
                lo[i], hi[i], lr[i], hr[i], has[i] = *s[c], True
        cols[c] = ColumnPreds(lo, hi, lr, hr, has)
    n_with_preds = len(recs) - unparsed * (len(recs) / max(len(sample), 1))
    qps = n_with_preds / max(S, 1) / window_days if S else 0.0
    return Workload(S, qps, cols, len(recs), window_days, unparsed)
