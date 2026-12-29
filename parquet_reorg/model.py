"""Модель принятия решений: окупится ли пересортировка группы файлов до их удаления по TTL.

Идея в одной формуле для группы файлов g и ключа сортировки c:

    h(q, g)    = сколько ещё суток (не больше L) запрос q будет читать группу g
    Gain(g, c) = Σ_q  f_q · Δ(q, g, c) · h(q, g)     (секунд сэкономленного времени запросов)
    Cost(g, c) = B_g / v_rewrite(c) + t_fixed         (секунд на перезапись)
    делаем, если  Gain >= min_roi · Cost

L = TTL - возраст группы = оставшаяся жизнь данных (вот тут «TTL-aware»).
f_q - запросов в сутки, Δ - секунд на один запрос экономит сортировка по c.
Для «скользящего» окна (now() - w) h = min(L, max(0, w - возраст данных)); без окна или с
абсолютными датами h = L.

Экономия на запрос считается ТОЛЬКО по футерам: сколько байт row group'ов не удаётся пропустить
сейчас (min/max перекрываются) и сколько не удастся пропустить после идеальной сортировки.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .footers import FileInfo
from .workload import Workload


@dataclass
class CostParams:
    scan_bps: float = 400e6            # скорость сканирования сжатых байт (байт/с)
    rewrite_bps: float = 40e6          # скорость read+sort+write (байт/с входа)
    nosort_speedup: float = 2.0        # во сколько раз перезапись без сортировки быстрее
    file_open_s: float = 0.003         # накладные расходы на открытие файла в запросе
    rewrite_fixed_s: float = 0.5       # фикс. накладные на одну перезапись
    row_group_rows: int = 122880       # размер row group после перезаписи
    min_roi: float = 1.5               # требуем Gain >= min_roi * Cost (запас на ошибку модели)
    consider_compaction_only: bool = True
    min_scan_reduction: float = 0.25   # гистерезис: пересортировка нужна, только если чтение падает хотя бы на 25%


@dataclass
class Group:
    key: int
    files: list[FileInfo]
    age_days: float                   
    life_days: float                 
    # склеенные по row group'ам массивы
    rg_rows: np.ndarray = None
    rg_bytes: np.ndarray = None
    rg_file: np.ndarray = None
    mins: dict = field(default_factory=dict)
    maxs: dict = field(default_factory=dict)

    @property
    def bytes(self) -> float:
        return float(self.rg_bytes.sum())

    @property
    def rows(self) -> float:
        return float(self.rg_rows.sum())


def make_group(key: int, files: list[FileInfo], age_days: float, life_days: float, columns) -> Group:
    g = Group(key, files, age_days, life_days)
    g.rg_rows = np.concatenate([f.rg_rows for f in files])
    g.rg_bytes = np.concatenate([f.rg_bytes for f in files])
    g.rg_file = np.concatenate([np.full(len(f.rg_rows), i) for i, f in enumerate(files)])
    for c in columns:
        g.mins[c] = np.concatenate([f.mins[c] for f in files])
        g.maxs[c] = np.concatenate([f.maxs[c] for f in files])
    return g


@dataclass
class Candidate:
    column: str | None                
    gain_s: float
    cost_s: float
    saved_per_day_now_s: float       
    scan_reduction: float = 0.0       
    @property
    def net_s(self): return self.gain_s - self.cost_s
    @property
    def roi(self): return self.gain_s / self.cost_s if self.cost_s > 0 else math.inf
    @property
    def payback_days(self):
        return self.cost_s / self.saved_per_day_now_s if self.saved_per_day_now_s > 0 else math.inf


def _cdf(x: np.ndarray, mn: np.ndarray, mx: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Доля строк со значением <= x (внутри row group значения считаем равномерными по [min,max])."""
    xx = x[:, None]
    width = mx - mn
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(width > 0, (xx - mn) / width, (xx >= mn).astype(float))
    return (np.clip(f, 0.0, 1.0) * rows).sum(1) / rows.sum()


def _shifted(cp, d_days):
    s = 86400.0 * d_days
    lo = np.where(cp.lo_rel, cp.lo + s, cp.lo)
    hi = np.where(cp.hi_rel, cp.hi + s, cp.hi)
    return lo, hi


def current_read(g: Group, w: Workload, t_days: float | np.ndarray, F: np.ndarray | None = None):
    """Как запросы профиля читают группу СЕЙЧАС (по min/max row group'ов), через t_days суток.

    Возвращает (mask[S,R], байт на запрос [S], попали ли в группу [S], файлов на запрос [S], границы со сдвигом).
    """
    R = len(g.rg_bytes)
    if F is None:
        F = np.zeros((R, len(g.files))); F[np.arange(R), g.rg_file] = 1.0
    mask = np.ones((w.n_shapes, R), bool)
    shifted = {}
    for c, cp in w.cols.items():
        if c not in g.mins:
            continue
        lo, hi = _shifted(cp, t_days)
        shifted[c] = (lo, hi)
        mn, mx = g.mins[c], g.maxs[c]
        nostat = np.isnan(mn) | np.isnan(mx)
        ov = ((mx[None, :] >= lo[:, None]) & (mn[None, :] <= hi[:, None])) | nostat[None, :]
        mask &= ov | ~cp.has[:, None]
    cur_bytes = mask @ g.rg_bytes
    files_cur = ((mask.astype(float) @ F) > 0).sum(1)
    return mask, cur_bytes, cur_bytes > 0, files_cur, shifted


def active_window(g: Group, w: Workload) -> tuple[np.ndarray, np.ndarray]:
    """Для каждого запроса: через сколько суток он начнёт читать группу и сколько суток будет читать (до TTL).

    Нижняя граница now() - w: данные выпадают из окна, когда она обгоняет max группы.
    Верхняя граница now() - w: данные входят в окно, когда она доходит до min группы.
    """
    start = np.zeros(w.n_shapes)
    end = np.full(w.n_shapes, g.life_days)
    for c, cp in w.cols.items():
        if c not in g.mins:
            continue
        mn, mx = g.mins[c], g.maxs[c]
        if np.isnan(mn).any() or np.isnan(mx).any():
            continue                      # без статистики отсечь нечего: считаем, что читают до конца
        end = np.where(cp.lo_rel, np.minimum(end, (mx.max() - cp.lo) / 86400.0), end)
        start = np.where(cp.hi_rel, np.maximum(start, (mn.min() - cp.hi) / 86400.0), start)
    return start, np.maximum(end - start, 0.0)


def _cost_rewrite(g: Group, p: CostParams, sort: bool) -> float:
    bps = p.rewrite_bps if sort else p.rewrite_bps * p.nosort_speedup
    return g.bytes / bps + p.rewrite_fixed_s


def evaluate_group(g: Group, w: Workload, p: CostParams) -> list[Candidate]:
    """Оценка всех кандидатов (колонки из профиля нагрузки + «только слияние») для группы."""
    if w.n_shapes == 0 or g.life_days <= 0 or len(g.rg_bytes) == 0:
        return []
    n_files = len(g.files)
    F = np.zeros((len(g.rg_bytes), n_files)); F[np.arange(len(g.rg_bytes)), g.rg_file] = 1.0
    B = g.bytes
    n_after_rg = max(1.0, math.ceil(g.rows / p.row_group_rows))
    cand_cols = [c for c in w.cols if c in g.mins and np.isfinite(g.mins[c]).any()]
    # для CDF: row group'ы без статистики считаем равномерно размазанными по всему диапазону колонки
    fill = {}
    for c in cand_cols:
        mn, mx = g.mins[c].copy(), g.maxs[c].copy()
        ok = np.isfinite(mn)
        mn[~ok], mx[~ok] = mn[ok].min(), mx[ok].max()
        fill[c] = (mn, mx)

    # Δ считаем один раз: в середине того отрезка, пока запрос читает группу
    start, h = active_window(g, w)
    mask, cur_bytes, hit, files_cur, shifted = current_read(g, w, start + h / 2, F)
    hit &= h > 0
    cur_bytes = np.where(hit, cur_bytes, 0.0)
    files_cur = np.where(hit, files_cur, 0)
    files_after = hit.astype(float)                 # группа переписывается в один файл
    now = start <= 0                                # запросы, читающие группу уже сейчас

    def candidate(column, delta, reduction=0.0):
        gain = float((delta * h).sum() * w.qps_per_shape)
        per_day_now = float(delta[now].sum() * w.qps_per_shape)
        return Candidate(column, gain, _cost_rewrite(g, p, sort=column is not None), per_day_now, reduction)

    out = []
    for c in cand_cols:
        cp = w.cols[c]
        lo, hi = shifted[c]
        sigma = _cdf(hi, *fill[c], g.rg_rows) - _cdf(lo, *fill[c], g.rg_rows)
        frac_after = np.where(cp.has, np.minimum(1.0, np.maximum(sigma, 0) + 1.0 / n_after_rg), 1.0)
        after_bytes = np.where(hit, frac_after * B, 0.0)
        delta = (cur_bytes - after_bytes) / p.scan_bps + (files_cur - files_after) * p.file_open_s
        out.append(candidate(c, delta, float((cur_bytes - after_bytes).sum() / max(cur_bytes.sum(), 1e-9))))
    if p.consider_compaction_only:
        out.append(candidate(None, (files_cur - files_after) * p.file_open_s))
    return out
