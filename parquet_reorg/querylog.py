"""Разбор лога запросов DuckDB: из SQL достаём предикаты вида col <op> const.

Используем сам DuckDB (json_serialize_sql) - получаем AST без самописного парсера.
Константные выражения (DATE '2026-01-01', now() - INTERVAL 7 DAY, ...) вычисляются
тем же DuckDB. Выражения с now()/current_date помечаются как *относительные*:
в будущем такое окно «сползает» вместе со временем (это важно для TTL, см. model.py).

Поддержано: AND-конъюнкты вида col {=,<,<=,>,>=} expr, col BETWEEN a AND b, col IN (...).
Не поддержано (молча пропускается): OR, NOT, LIKE, функции над колонкой, JOIN-условия.
"""
from __future__ import annotations

import copy
import csv
import json
from dataclasses import dataclass

NOW_FUNCS = {"now", "current_timestamp", "current_date", "today", "get_current_timestamp",
             "current_localtimestamp", "localtimestamp", "get_current_time", "current_time", "transaction_timestamp"}

_CMP = {
    "COMPARE_EQUAL": "eq", "COMPARE_GREATERTHAN": "gt", "COMPARE_GREATERTHANOREQUALTO": "ge",
    "COMPARE_LESSTHAN": "lt", "COMPARE_LESSTHANOREQUALTO": "le",
}
_FLIP = {"eq": "eq", "gt": "lt", "ge": "le", "lt": "gt", "le": "ge"}
_EMPTY_FROM = {"type": "EMPTY", "alias": "", "sample": None, "query_location": 18446744073709551615}


@dataclass
class QueryRecord:
    ts: float | None   # unix seconds; None, если времени нет
    sql: str


@dataclass
class RawPred:
    column: str
    lo: object | None      # python-значение или None (нет границы)
    hi: object | None
    lo_rel: bool = False   # граница зависит от now() -> сдвигается со временем
    hi_rel: bool = False


# ---------- источники лога ----------

def read_duckdb_logs(con) -> list[QueryRecord]:
    """Запросы из встроенного лога DuckDB (CALL enable_logging('QueryLog'))."""
    rows = con.execute("SELECT epoch(timestamp), message FROM duckdb_logs WHERE type = 'QueryLog' ORDER BY timestamp").fetchall()
    return [QueryRecord(float(t) if t is not None else None, m) for t, m in rows]


def read_csv_log(path: str) -> list[QueryRecord]:
    """CSV с колонками ts (unix seconds или ISO) и sql."""
    import datetime as dt
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ts = row.get("ts")
            if ts in (None, ""):
                t = None
            else:
                try:
                    t = float(ts)
                except ValueError:
                    t = dt.datetime.fromisoformat(ts).timestamp()
            out.append(QueryRecord(t, row["sql"]))
    return out


def _walk(o):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


def _column_free(expr) -> bool:
    return not any(n.get("class") in ("COLUMN_REF", "SUBQUERY") or n.get("type") == "COLUMN_REF" for n in _walk(expr))


def _is_relative(expr) -> bool:
    return any(n.get("function_name") in NOW_FUNCS for n in _walk(expr))


def _conjuncts(expr):
    if expr and expr.get("class") == "CONJUNCTION" and expr.get("type") == "CONJUNCTION_AND":
        for c in expr["children"]:
            yield from _conjuncts(c)
    elif expr:
        yield expr


def _col_name(expr) -> str | None:
    if expr.get("class") == "COLUMN_REF":
        return expr["column_names"][-1]
    return None


class PredicateExtractor:
    def __init__(self, con):
        self.con = con
        self._cache: dict[str, tuple[object, bool]] = {}

    def _eval(self, stmt, node, expr):
        key = json.dumps(expr, sort_keys=True)
        if key in self._cache:
            return self._cache[key]
        st = copy.deepcopy(stmt)
        n = copy.deepcopy(node)
        n.update(select_list=[expr], where_clause=None, from_table=_EMPTY_FROM, modifiers=[],
                 group_expressions=[], group_sets=[], having=None, qualify=None, cte_map={"map": []})
        st["statements"] = [{"node": n, **{k: v for k, v in stmt["statements"][0].items() if k != "node"}}]
        sql = self.con.execute("SELECT json_deserialize_sql($1::JSON)", [json.dumps(st)]).fetchone()[0]
        val = self.con.execute(sql).fetchone()[0]
        res = (val, _is_relative(expr))
        self._cache[key] = res
        return res

    def extract(self, sql: str, known_cols: dict[str, str]) -> list[RawPred]:
        lower = {c.lower(): c for c in known_cols}
        try:
            js = self.con.execute("SELECT json_serialize_sql($1)", [sql]).fetchone()[0]
            stmt = json.loads(js)
        except Exception:
            return []
        if stmt.get("error"):
            return []
        out: list[RawPred] = []
        nodes = [n for n in _walk(stmt) if n.get("type") == "SELECT_NODE" and n.get("where_clause")]
        for node in nodes:
            for c in _conjuncts(node["where_clause"]):
                try:
                    out.extend(self._parse_conjunct(stmt, node, c, lower))
                except Exception:
                    continue
        return out

    def _parse_conjunct(self, stmt, node, c, lower):
        cls, typ = c.get("class"), c.get("type")
        if cls == "COMPARISON" and typ in _CMP:
            op = _CMP[typ]
            l, r = c["left"], c["right"]
            if _col_name(l) and _column_free(r):
                col, other = _col_name(l), r
            elif _col_name(r) and _column_free(l):
                col, other, op = _col_name(r), l, _FLIP[op]
            else:
                return []
            col = lower.get(col.lower())
            if not col:
                return []
            v, rel = self._eval(stmt, node, other)
            if op == "eq":
                return [RawPred(col, v, v, rel, rel)]
            if op in ("gt", "ge"):
                return [RawPred(col, v, None, rel, False)]
            return [RawPred(col, None, v, False, rel)]
        if cls == "BETWEEN" and _col_name(c["input"]) and _column_free(c["lower"]) and _column_free(c["upper"]):
            col = lower.get(_col_name(c["input"]).lower())
            if not col:
                return []
            lo, lrel = self._eval(stmt, node, c["lower"])
            hi, hrel = self._eval(stmt, node, c["upper"])
            return [RawPred(col, lo, hi, lrel, hrel)]
        if cls == "OPERATOR" and typ == "COMPARE_IN":
            ch = c["children"]
            col = _col_name(ch[0]) and lower.get(_col_name(ch[0]).lower())
            if not col or not all(_column_free(x) for x in ch[1:]):
                return []
            vals = [self._eval(stmt, node, x) for x in ch[1:]]
            vs = [v for v, _ in vals if v is not None]
            if not vs:
                return []
            return [RawPred(col, min(vs), max(vs), any(r for _, r in vals), any(r for _, r in vals))]
        return []
