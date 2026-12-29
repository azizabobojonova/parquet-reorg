"""Синтетический эксперимент: данные за 30 дней, TTL 30 дней, запросы по customer_id за последние 7 дней.

Проверяем две вещи:
  1) какие группы (по возрасту) модель решает пересобирать;
  2) совпадает ли предсказанная экономия с реально измеренной в DuckDB.
Запуск: python examples/demo.py [rows_per_file] [files_per_day]
"""
import csv, os, random, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import duckdb
from parquet_reorg import (CostParams, PlannerConfig, QueryRecord, build_workload, calibrate, calibrate_scan_from_queries, dataset_schema,
                           format_plan, plan, reorganize)
from parquet_reorg.footers import scan_dataset_files

ROWS = int(sys.argv[1]) if len(sys.argv) > 1 else 300_000
FPD = int(sys.argv[2]) if len(sys.argv) > 2 else 3
QPD = float(sys.argv[3]) if len(sys.argv) > 3 else 200     # запросов в сутки (общая нагрузка)
DAYS, TTL, RG = 30, 30.0, 10_000
root = "/tmp/demo_ds"
shutil.rmtree(root, ignore_errors=True); shutil.rmtree("/tmp/.reorg_tmp", ignore_errors=True)
os.makedirs(root)
now = time.time()
con = duckdb.connect()
con.execute("SET threads=2")

# ---- данные: файлы за день d, внутри файла отсортированы по ts, customer_id случаен ----
for d in range(1, DAYS + 1):
    base = now - d * 86400
    for k in range(FPD):
        p = f"{root}/d{d:02d}_{k}.parquet"
        t0 = base + k * 86400 / FPD
        con.execute(f"""COPY (SELECT to_timestamp({t0} + i * {86400 / FPD / ROWS}) AS ts,
                                     (random()*100000)::INT AS customer_id,
                                     (random()*1000)::DOUBLE AS amount
                              FROM range({ROWS}) t(i))
                        TO '{p}' (FORMAT PARQUET, ROW_GROUP_SIZE {RG}, COMPRESSION zstd)""")
        t_end = t0 + 86400 / FPD
        os.utime(p, (t_end, t_end))      # «время загрузки» = конец интервала
total = sum(os.path.getsize(p) for p in scan_dataset_files(root))
print(f"данные: {DAYS*FPD} файлов, {total/1e6:.0f} МБ, {DAYS*FPD*ROWS/1e6:.1f} М строк")

# ---- лог запросов за последние 3 суток: 85% точечные по customer_id на окне 30 дней, 15% по amount на окне 7 дней ----
rng = random.Random(1)
recs, LOG_DAYS, NQ = [], 3.0, 600
for i in range(NQ):
    t = now - LOG_DAYS * 86400 + i * LOG_DAYS * 86400 / NQ
    if rng.random() < 0.85:
        sql = f"SELECT sum(amount) FROM read_parquet('{root}/*.parquet') WHERE customer_id = {rng.randrange(100000)} AND ts >= now() - INTERVAL 30 DAY"
    else:
        sql = f"SELECT count(*) FROM read_parquet('{root}/*.parquet') WHERE amount BETWEEN 10 AND 12 AND ts >= now() - INTERVAL 7 DAY"
    recs.append(QueryRecord(t, sql))
SCALE = QPD / (NQ / LOG_DAYS)     # в логе NQ запросов за 3 суток; приводим к заданной нагрузке QPD запросов/сутки

cols = dataset_schema(scan_dataset_files(root)[0])
w = build_workload(recs, cols, con, window_days=LOG_DAYS)
w.qps_per_shape *= SCALE

# ---- калибруем скорости на самом большом файле ----
cost = calibrate(scan_dataset_files(root)[:30], CostParams(row_group_rows=RG, min_roi=1.5))
probe_cal = [r.sql for r in recs[1::8]][:40]
cost = calibrate_scan_from_queries(root, probe_cal, cost)
print(f"калибровка: scan {cost.scan_bps/1e6:.0f} МБ/с, rewrite {cost.rewrite_bps/1e6:.0f} МБ/с, фикс. {cost.rewrite_fixed_s:.2f} с; нагрузка {QPD:.0f} запросов/сутки")
cfg = PlannerConfig(ttl_days=TTL, cost=cost)
t0 = time.time()
dec = plan(root, w, cfg, now=now)
print(f"планирование заняло {time.time()-t0:.2f} с\n")
print(format_plan(dec))

# ---- замер до/после на одинаковой выборке запросов (тот же микс, что в логе) ----
probe = [r.sql for r in recs[::4]][:120]
def bench():
    c = duckdb.connect(); c.execute("SET threads=2")
    t = time.perf_counter()
    for s in probe: c.execute(s).fetchall()
    return (time.perf_counter() - t) / len(probe)
bench()  # прогрев кэша ОС
before = bench()
todo = [d for d in dec if d.action == "reorganize"]
pred_saving_per_day = sum(d.best.saved_per_day_now_s for d in todo)
pred_cost = sum(d.best.cost_s for d in todo)
t = time.perf_counter()
for d in todo: reorganize(d, row_group_rows=RG)
spent = time.perf_counter() - t
bench()
after = bench()
print(f"\nпересобрано групп: {len(todo)} из {len(dec)}; потрачено {spent:.1f} с (модель ожидала {pred_cost:.1f} с)")
print(f"среднее время запроса: {before*1e3:.1f} мс -> {after*1e3:.1f} мс  (x{before/max(after,1e-9):.2f})")
print(f"экономия на запрос: измерено {(before-after)*1e3:.1f} мс, модель {pred_saving_per_day / w.total_qpd * 1e3:.1f} мс")
