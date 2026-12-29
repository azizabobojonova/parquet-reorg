"""Конфиг parquet_reorg.toml: всё, что не меняется между запусками (в CLI остаются только три флага)."""
from __future__ import annotations

import os
import tomllib

from .model import CostParams
from .planner import PlannerConfig

CONFIG_NAME = "parquet_reorg.toml"

# ключ конфига -> (куда относится, имя поля, множитель при чтении)
_PLANNER = {"bucket_days": float, "settle_days": float, "age_from": str}
_COST = {"min_roi": float, "min_scan_reduction": float, "row_group_rows": int,
         "file_open_s": float, "rewrite_fixed_s": float, "nosort_speedup": float}
_OTHER = {"log_days": float, "scan_mbps": float, "rewrite_mbps": float}


def load_raw(path: str = CONFIG_NAME) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    unknown = set(raw) - set(_PLANNER) - set(_COST) - set(_OTHER)
    if unknown:
        raise ValueError(f"{path}: неизвестные ключи {sorted(unknown)}")
    return raw


def save_raw(raw: dict, path: str = CONFIG_NAME) -> None:
    def fmt(v):
        return f'"{v}"' if isinstance(v, str) else repr(v)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# parquet_reorg: настройки, не меняющиеся между запусками\n")
        for k, v in raw.items():
            f.write(f"{k} = {fmt(v)}\n")


def build_config(ttl_days: float, budget_seconds: float | None, path: str = CONFIG_NAME) -> tuple[PlannerConfig, float | None]:
    """Собирает PlannerConfig из трёх CLI-параметров и конфига. Возвращает (cfg, log_days)."""
    raw = load_raw(path)
    cost = CostParams()
    for k, t in _COST.items():
        if k in raw:
            setattr(cost, k, t(raw[k]))
    if "scan_mbps" in raw:
        cost.scan_bps = float(raw["scan_mbps"]) * 1e6
    if "rewrite_mbps" in raw:
        cost.rewrite_bps = float(raw["rewrite_mbps"]) * 1e6
    cfg = PlannerConfig(ttl_days=ttl_days, budget_seconds=budget_seconds, cost=cost)
    for k, t in _PLANNER.items():
        if k in raw:
            setattr(cfg, k, t(raw[k]))
    return cfg, (float(raw["log_days"]) if "log_days" in raw else None)
