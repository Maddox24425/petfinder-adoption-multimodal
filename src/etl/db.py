from contextlib import contextmanager
import time

import pymysql

from src.config import load_mysql_settings


@contextmanager
def mysql_connection(settings=None, dict_cursor=False):
    cfg = settings or load_mysql_settings()
    cursor_cls = pymysql.cursors.DictCursor if dict_cursor else pymysql.cursors.Cursor
    conn = pymysql.connect(
        host=cfg["host"],
        port=cfg["port"],
        user=cfg["user"],
        password=cfg["password"],
        database=cfg["database"],
        charset="utf8mb4",
        cursorclass=cursor_cls,
        autocommit=False,
    )
    try:
        yield conn
    finally:
        conn.close()


def wait_for_mysql(settings=None, timeout_s=60.0, interval_s=2.0):
    cfg = settings or load_mysql_settings()
    deadline = time.monotonic() + timeout_s
    last_err = None
    while time.monotonic() < deadline:
        try:
            with mysql_connection(cfg) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
            return
        except Exception as exc:
            last_err = exc
            time.sleep(interval_s)
    raise RuntimeError(f"MySQL not reachable after {timeout_s:.0f}s: {last_err}")
