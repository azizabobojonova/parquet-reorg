"""Планировщик: группирует файлы по возрасту, оценивает каждую группу моделью, выбирает что делать."""
from __future__ import annotations

import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .footers import FileInfo, dataset_schema, read_file_info, scan_dataset_files
from .model import Candidate, CostParams, Group, evaluate_group, make_group
from .workload import Workload


@dataclass
class PlannerConfig:
    ttl_days: float = 30.0
    bucket_days: float = 1.0           # файлы одного «дня рождения» сливаются вместе (и умирают вместе)
    settle_days: float = 1.0           # группы моложе этого ещё пополняются - не трогаем
    age_from: str = "mtime"            # "mtime" или "column:<имя временной колонки>"
    budget_seconds: float | None = None  # потолок суммарной стоимости перезаписей за один прогон
    cost: CostParams = field(default_factory=CostParams)


@dataclass
class Decision:
    group: Group
    action: str                        # reorganize | skip
    reason: str
    best: Candidate | None = None
    candidates: list[Candidate] = field(default_factory=list)

    @property
    def sort_column(self):
        return self.best.column if self.best else None


def _birth(f: FileInfo, age_from: str, columns) -> float:
    if age_from == "mtime":
        return f.mtime
    col = age_from.split(":", 1)[1]
    mn, mx = f.mins[col], f.maxs[col]
    ok = np.isfinite(mn) & np.isfinite(mx)
    if not ok.any():
        return f.mtime
    return float(((mn[ok] + mx[ok]) / 2 * f.rg_rows[ok]).sum() / f.rg_rows[ok].sum())


def build_groups(root: str, cfg: PlannerConfig, columns: dict[str, str], now: float | None = None) -> list[Group]:
    now = now or time.time()
    paths = scan_dataset_files(root)
    cols_needed = dict(columns)
    infos = [read_file_info(p, cols_needed) for p in paths]
    buckets: dict[tuple[str, int], list[tuple[FileInfo, float]]] = defaultdict(list)
    for f in infos:
        b = _birth(f, cfg.age_from, columns)
        # файлы разных папок не смешиваем: в hive-разметке значение партиции задано путём
        buckets[os.path.dirname(f.path), int(b // (cfg.bucket_days * 86400))].append((f, b))
    groups = []
    for (_, key), items in sorted(buckets.items()):
        files = [f for f, _ in items]
        wts = np.array([max(f.size, 1) for f in files], float)
        births = np.array([b for _, b in items])
        age = (now - float((births * wts).sum() / wts.sum())) / 86400
        groups.append(make_group(key, files, age, cfg.ttl_days - age, columns))
    return groups


def decide(g: Group, w: Workload, cfg: PlannerConfig) -> Decision:
    if g.age_days < cfg.settle_days:
        return Decision(g, "skip", f"группа ещё пополняется (возраст {g.age_days:.1f} дн < {cfg.settle_days})")
    if g.life_days <= 0:
        return Decision(g, "skip", "срок жизни истёк - файлы удалит TTL")
    cands = evaluate_group(g, w, cfg.cost)
    if not cands:
        return Decision(g, "skip", "нет запросов с предикатами на эти данные")
    # гистерезис: пересортировку по колонке рассматриваем, только если она заметно сокращает чтение
    # (иначе уже отсортированные группы будут без конца «улучшаться» на уровне шума)
    elig = [c for c in cands if c.column is None or c.scan_reduction >= cfg.cost.min_scan_reduction]
    if not elig:
        top = max(cands, key=lambda c: c.scan_reduction)
        return Decision(g, "skip", f"порядок уже близок к идеальному (чтение сократится лишь на {top.scan_reduction:.0%})", top, cands)
    best = max(elig, key=lambda c: c.net_s)
    if best.gain_s <= 1e-9:
        return Decision(g, "skip", "нет эффекта: порядок уже хороший или запросы эту группу не читают", best, cands)
    if best.gain_s < cfg.cost.min_roi * best.cost_s:
        why = (f"не окупится: окупаемость {best.payback_days:.1f} дн при оставшейся жизни {g.life_days:.1f} дн"
               if math.isfinite(best.payback_days) else "не окупится")
        return Decision(g, "skip", why, best, cands)
    return Decision(g, "reorganize", f"выигрыш {best.gain_s:.2f} с vs стоимость {best.cost_s:.2f} с", best, cands)


def plan(root: str, workload: Workload, cfg: PlannerConfig | None = None, now: float | None = None) -> list[Decision]:
    cfg = cfg or PlannerConfig()
    files = scan_dataset_files(root)
    if not files:
        return []
    columns = dataset_schema(files[0])
    if cfg.age_from.startswith("column:") and cfg.age_from.split(":", 1)[1] not in columns:
        raise ValueError(f"колонка возраста {cfg.age_from!r} не найдена среди {sorted(columns)}")
    groups = build_groups(root, cfg, columns, now)
    decisions = [decide(g, workload, cfg) for g in groups]
    # бюджет: берём самые выгодные (по отдаче на секунду затрат)
    todo = sorted([d for d in decisions if d.action == "reorganize"], key=lambda d: -d.best.roi)
    spent = 0.0
    for d in todo:
        if cfg.budget_seconds is not None and spent + d.best.cost_s > cfg.budget_seconds:
            d.action, d.reason = "skip", f"не влезло в бюджет {cfg.budget_seconds:.0f} с (ROI {d.best.roi:.1f})"
        else:
            spent += d.best.cost_s
    return decisions


def format_plan(decisions: list[Decision]) -> str:
    rows = [f"{'группа':>8} {'файлов':>6} {'МБ':>8} {'возраст':>8} {'жизнь':>7} {'ключ':>12} {'выигрыш,с':>10} {'цена,с':>8} {'ROI':>6}  решение"]
    dirs = [os.path.dirname(d.group.files[0].path) for d in decisions]
    base = os.path.commonpath(dirs) if dirs else ""
    for d, folder in zip(decisions, dirs):
        g, b = d.group, d.best
        key = (b.column or "(слияние)") if b else "-"
        rows.append(f"{g.key:>8} {len(g.files):>6} {g.bytes/1e6:>8.1f} {g.age_days:>7.1f}д {g.life_days:>6.1f}д {key:>12} "
                    f"{(b.gain_s if b else 0):>10.1f} {(b.cost_s if b else 0):>8.1f} {(b.roi if b else 0):>6.1f}  "
                    f"{'ПЕРЕСОБРАТЬ' if d.action == 'reorganize' else 'пропуск'}: {d.reason}"
                    + (f"  [{os.path.relpath(folder, base)}]" if len(set(dirs)) > 1 else ""))
    return "\n".join(rows)
