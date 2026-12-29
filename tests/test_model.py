import os, time
import duckdb, pytest
from parquet_reorg import (CostParams, PlannerConfig, QueryRecord, build_workload, dataset_schema, plan, reorganize)
from parquet_reorg.footers import scan_dataset_files, to_num
from parquet_reorg.model import active_window
from parquet_reorg.planner import build_groups
from parquet_reorg.querylog import PredicateExtractor

DAY = 86400


def make_ds(root, days=10, rows=20000, rg=2000, files=2, sort_by=None):
    os.makedirs(root, exist_ok=True)
    con = duckdb.connect(); now = time.time()
    for d in range(1, days + 1):
        for k in range(files):
            p = f"{root}/d{d:02d}_{k}.parquet"
            order = f"ORDER BY {sort_by}" if sort_by else ""
            con.execute(f"""COPY (SELECT * FROM (SELECT to_timestamp({now - d*DAY} + i) ts, (random()*10000)::INT customer_id, random() v
                                  FROM range({rows}) t(i)) {order}) TO '{p}' (FORMAT PARQUET, ROW_GROUP_SIZE {rg})""")
            os.utime(p, (now - d * DAY, now - d * DAY))
    return now


def workload(root, sqls, qpd):
    con = duckdb.connect()
    w = build_workload([QueryRecord(None, s) for s in sqls], dataset_schema(scan_dataset_files(root)[0]), con, window_days=1)
    w.qps_per_shape = qpd / max(w.n_shapes, 1)
    return w


Q = "SELECT * FROM t WHERE customer_id = {} AND ts >= now() - INTERVAL 30 DAY"


def test_predicate_extraction():
    ex = PredicateExtractor(duckdb.connect())
    cols = {"a": "numeric", "ts": "temporal"}
    p = ex.extract("SELECT 1 FROM t WHERE a BETWEEN 3 AND 5 AND 10 > a AND ts >= now() - INTERVAL 7 DAY AND x = 1 OR a = 2", cols)
    assert p == []                     # корневой OR не разбираем
    p = ex.extract("SELECT 1 FROM t WHERE a BETWEEN 3 AND 5 AND 10 > a AND ts >= now() - INTERVAL 7 DAY AND x = 1", cols)
    by = {(x.column, x.lo, x.hi, x.lo_rel, x.hi_rel) for x in p}
    assert ("a", 3, 5, False, False) in by and ("a", None, 10, False, False) in by
    assert any(x.column == "ts" and x.lo_rel and x.hi is None for x in p)
    assert not any(x.column == "x" for x in p)


def test_to_num_monotone_strings():
    assert to_num("abc") < to_num("abd") < to_num("b")


def test_unsorted_recent_groups_reorganized_dying_skipped(tmp_path):
    root = str(tmp_path / "ds"); now = make_ds(root, days=10)
    # TTL 10 дней: у самой старой группы осталось ~0 жизни
    w = workload(root, [Q.format(i) for i in range(50)], qpd=10)
    cost = CostParams(scan_bps=50e6, rewrite_bps=20e6, rewrite_fixed_s=0.2, row_group_rows=2000, min_roi=1.5)
    cfg = PlannerConfig(ttl_days=10, cost=cost)
    dec = plan(root, w, cfg, now=now)
    by_age = {round(d.group.age_days): d for d in dec}
    assert by_age[2].action == "reorganize" and by_age[2].sort_column == "customer_id"
    assert by_age[8].action == "skip" and "не окупится" in by_age[8].reason   # осталось 2 дня, окупаемость ~1.6 дня (<1.5*)
    assert by_age[9].action == "skip"                                        # остался 1 день
    assert by_age[10].action == "skip"                                       # срок жизни вышел
    assert by_age[7].action == "reorganize"
    gains = [by_age[a].best.gain_s for a in range(2, 8)]
    assert gains == sorted(gains, reverse=True)              # чем дольше жить, тем выгоднее (группы одинаковые)


def test_already_sorted_not_touched(tmp_path):
    root = str(tmp_path / "ds"); now = make_ds(root, sort_by="customer_id", files=1)
    w = workload(root, [Q.format(i) for i in range(50)], qpd=5000)
    dec = plan(root, w, PlannerConfig(ttl_days=30, cost=CostParams(scan_bps=50e6, rewrite_bps=20e6, row_group_rows=2000)), now=now)
    assert all(d.action == "skip" for d in dec)


def test_low_load_no_action(tmp_path):
    root = str(tmp_path / "ds"); now = make_ds(root)
    w = workload(root, [Q.format(i) for i in range(50)], qpd=0.001)
    dec = plan(root, w, PlannerConfig(ttl_days=30, cost=CostParams(row_group_rows=2000)), now=now)
    assert all(d.action == "skip" for d in dec)


def test_budget_limits_work_and_prefers_best_roi(tmp_path):
    root = str(tmp_path / "ds"); now = make_ds(root, days=8)
    w = workload(root, [Q.format(i) for i in range(50)], qpd=500)
    cost = CostParams(scan_bps=50e6, rewrite_bps=20e6, rewrite_fixed_s=0.2, row_group_rows=2000)
    free = plan(root, w, PlannerConfig(ttl_days=30, cost=cost), now=now)
    n_all = sum(d.action == "reorganize" for d in free)
    one = min(d.best.cost_s for d in free if d.best) * 1.1
    capped = plan(root, w, PlannerConfig(ttl_days=30, budget_seconds=one, cost=cost), now=now)
    assert n_all > 1 and sum(d.action == "reorganize" for d in capped) == 1


def test_reorganize_preserves_rows_and_improves_pruning(tmp_path):
    root = str(tmp_path / "ds"); now = make_ds(root, days=4)
    con = duckdb.connect()
    cnt = lambda: con.execute(f"SELECT count(*), sum(customer_id) FROM read_parquet('{root}/*.parquet')").fetchone()
    before = cnt()
    w = workload(root, [Q.format(i) for i in range(50)], qpd=1000)
    cost = CostParams(scan_bps=50e6, rewrite_bps=20e6, rewrite_fixed_s=0.1, row_group_rows=2000)
    dec = plan(root, w, PlannerConfig(ttl_days=30, cost=cost), now=now)
    todo = [d for d in dec if d.action == "reorganize"]
    assert todo
    for d in todo:
        reorganize(d, row_group_rows=2000)
    assert cnt() == before
    # после перезаписи модель видит, что сортировка уже не нужна
    dec2 = plan(root, w, PlannerConfig(ttl_days=30, cost=cost), now=now)
    assert all(d.action == "skip" for d in dec2)


@pytest.mark.parametrize("where, expected", [
    ("customer_id = 1", lambda age, L: L),                                              # без окна
    ("customer_id = 1 AND ts >= now() - INTERVAL 7 DAY", lambda age, L: max(0, min(L, 7 - age))),
    ("customer_id = 1 AND ts >= TIMESTAMPTZ '2000-01-01'", lambda age, L: L),           # абсолютная дата
    ("customer_id = 1 AND ts < now() - INTERVAL 8 DAY", lambda age, L: L - max(0, 8 - age)),
])
def test_active_days(tmp_path, where, expected):
    root = str(tmp_path / "ds"); now = make_ds(root, days=10, rows=2000)
    w = workload(root, [f"SELECT * FROM t WHERE {where}"], qpd=1)
    for g in build_groups(root, PlannerConfig(ttl_days=15), dataset_schema(scan_dataset_files(root)[0]), now):
        _, h = active_window(g, w)
        assert h[0] == pytest.approx(expected(g.age_days, g.life_days), abs=0.05)


def test_partitions_are_not_mixed(tmp_path):
    root = str(tmp_path / "ds")
    for region in ("ru", "kz"):
        now = make_ds(f"{root}/region={region}", days=3)
    con = duckdb.connect()
    count = lambda: con.execute(f"SELECT region, count(*), sum(customer_id) FROM read_parquet('{root}/*/*.parquet', "
                                "hive_partitioning=true) GROUP BY 1 ORDER BY 1").fetchall()
    before = count()
    w = workload(root, [Q.format(i) for i in range(50)], qpd=1000)
    cost = CostParams(scan_bps=50e6, rewrite_bps=20e6, rewrite_fixed_s=0.1, row_group_rows=2000)
    todo = [d for d in plan(root, w, PlannerConfig(ttl_days=30, cost=cost), now=now) if d.action == "reorganize"]
    assert todo
    for d in todo:
        reorganize(d, row_group_rows=2000)
    assert count() == before
