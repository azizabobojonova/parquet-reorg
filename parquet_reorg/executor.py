"""Исполнитель: перезаписывает группу файлов одним отсортированным файлом."""
from __future__ import annotations

import os
import shutil
import uuid

import duckdb
import pyarrow.parquet as pq

from .planner import Decision


def _q(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def _ident(s: str) -> str:
    return '"' + s.replace('"', '""') + '"'


def reorganize(d: Decision, *, row_group_rows: int = 122880, tmp_dir: str | None = None,
               compression: str = "zstd", con=None) -> str:
    """Читает файлы группы, сортирует по ключу (если он есть), пишет один файл, подменяет старые.

    Порядок: писать во временную папку -> проверить число строк -> положить рядом -> удалить старые.
    mtime нового файла = самый свежий из исходных (чтобы TTL-удаление по mtime не продлило жизнь данным
    сильнее чем на bucket_days).
    Ограничение: между появлением нового файла и удалением старых параллельный чтец по glob
    на мгновение увидит дубли. Для строгой изоляции нужен манифест/каталог (см. README).
    """
    g = d.group
    srcs = [f.path for f in g.files]
    out_dir = os.path.dirname(srcs[0])
    if any(os.path.dirname(p) != out_dir for p in srcs):
        raise ValueError("файлы группы лежат в разных папках; перенос между партициями запрещён")
    tmp_dir = tmp_dir or os.path.join(os.path.dirname(os.path.abspath(out_dir)), ".reorg_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    name = f"reorg_{g.key}_{uuid.uuid4().hex[:8]}.parquet"
    tmp = os.path.join(tmp_dir, name)
    order = f"ORDER BY {_ident(d.sort_column)} NULLS LAST" if d.sort_column else ""
    lst = "[" + ", ".join(_q(p) for p in srcs) + "]"
    own = con is None
    con = con or duckdb.connect()
    try:
        con.execute(f"COPY (SELECT * FROM read_parquet({lst}, union_by_name=true, hive_partitioning=false) {order}) "
                    f"TO {_q(tmp)} (FORMAT PARQUET, COMPRESSION {compression}, ROW_GROUP_SIZE {int(row_group_rows)})")
    finally:
        if own:
            con.close()
    expected = sum(f.num_rows for f in g.files)
    got = pq.ParquetFile(tmp).metadata.num_rows
    if got != expected:
        os.remove(tmp)
        raise RuntimeError(f"число строк не сошлось: было {expected}, стало {got}; исходные файлы не тронуты")
    final = os.path.join(out_dir, name)
    shutil.move(tmp, final)
    mt = max(f.mtime for f in g.files)
    os.utime(final, (mt, mt))
    for p in srcs:
        os.remove(p)
    return final
