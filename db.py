"""
db.py — SQLite schema + database access layer
"""

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from typing import Optional


SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    date             TEXT NOT NULL,
    entry_time       TEXT NOT NULL,
    exit_time        TEXT,
    symbol           TEXT NOT NULL,
    side             TEXT NOT NULL,
    option_type      TEXT NOT NULL,
    strike           INTEGER NOT NULL,
    entry_price      REAL NOT NULL,
    exit_price       REAL,
    spot_entry_price REAL NOT NULL,
    spot_exit_price  REAL,
    vwap_at_entry    REAL,
    vwap_at_exit     REAL,
    vwap_slope       REAL,
    distance_from_vwap REAL,
    range_width      REAL,
    volatility_atr   REAL,
    rsi_at_entry     REAL,
    dist_from_ema    REAL,
    minutes_from_open INTEGER,
    ema_slope        REAL,
    vwap_slope_pre   REAL,
    vol_ratio        REAL,
    exit_reason      TEXT,
    pnl              REAL,
    ai_score         REAL,
    status           TEXT DEFAULT 'OPEN',
    created_at       TEXT DEFAULT (datetime('now','localtime'))
);

CREATE TABLE IF NOT EXISTS positions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_id         INTEGER REFERENCES trades(id),
    option_type      TEXT NOT NULL,
    strike           INTEGER NOT NULL,
    side             TEXT NOT NULL,
    entry_price      REAL NOT NULL,
    current_price    REAL,
    live_pnl         REAL DEFAULT 0,
    sl_price         REAL,
    entry_time       TEXT NOT NULL,
    last_updated     TEXT
);

CREATE TABLE IF NOT EXISTS daily_pnl (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    date         TEXT NOT NULL,
    timestamp    TEXT NOT NULL,
    cumulative   REAL NOT NULL,
    trade_count  INTEGER DEFAULT 0
);
"""


class DB:
    _local = threading.local()

    def __init__(self, path: str):
        self.path = path
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        if not getattr(self._local, "conn", None):
            self._local.conn = sqlite3.connect(self.path, check_same_thread=False)
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.execute("PRAGMA journal_mode=WAL")
        return self._local.conn

    @contextmanager
    def tx(self):
        conn = self._conn()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _init_schema(self):
        with self.tx() as conn:
            conn.executescript(SCHEMA)

    # ── Trades ───────────────────────────────────────────────────────────────

    def insert_trade(self, t: dict) -> int:
        cols = ", ".join(t.keys())
        vals = ", ".join(["?"] * len(t))
        with self.tx() as conn:
            cur = conn.execute(f"INSERT INTO trades ({cols}) VALUES ({vals})", list(t.values()))
            return cur.lastrowid

    def close_trade(self, trade_id: int, exit_data: dict):
        sets = ", ".join(f"{k}=?" for k in exit_data)
        with self.tx() as conn:
            conn.execute(
                f"UPDATE trades SET {sets}, status='CLOSED' WHERE id=?",
                list(exit_data.values()) + [trade_id],
            )

    def get_open_trades(self) -> list[dict]:
        cur = self._conn().execute("SELECT * FROM trades WHERE status='OPEN' ORDER BY entry_time")
        return [dict(r) for r in cur.fetchall()]

    def get_history(self, n: int = 50) -> list[dict]:
        cur = self._conn().execute(
            "SELECT * FROM trades WHERE status='CLOSED' ORDER BY exit_time DESC LIMIT ?", (n,)
        )
        return [dict(r) for r in cur.fetchall()]

    def today_pnl(self) -> float:
        today = datetime.now().strftime("%Y-%m-%d")
        cur = self._conn().execute(
            "SELECT COALESCE(SUM(pnl),0) FROM trades WHERE date=? AND status='CLOSED'", (today,)
        )
        return cur.fetchone()[0]

    def today_stats(self) -> dict:
        today = datetime.now().strftime("%Y-%m-%d")
        cur = self._conn().execute(
            """SELECT COUNT(*) total, 
                      SUM(CASE WHEN pnl>0 THEN 1 ELSE 0 END) wins,
                      SUM(CASE WHEN pnl<0 THEN 1 ELSE 0 END) losses,
                      COALESCE(SUM(pnl),0) total_pnl,
                      COALESCE(MAX(pnl),0) best_trade,
                      COALESCE(AVG(pnl),0) avg_pnl
               FROM trades WHERE date=? AND status='CLOSED'""",
            (today,),
        )
        r = cur.fetchone()
        return dict(r) if r else {}

    def all_stats(self) -> dict:
        cur = self._conn().execute(
            """SELECT COUNT(*) total_trades,
                      SUM(CASE WHEN pnl>0 THEN 1 ELSE 0 END) wins,
                      COALESCE(SUM(pnl),0) total_pnl,
                      COALESCE(AVG(pnl),0) avg_pnl
               FROM trades WHERE status='CLOSED'"""
        )
        r = cur.fetchone()
        return dict(r) if r else {}

    # ── Daily PnL chart ──────────────────────────────────────────────────────

    def log_pnl_point(self, cumulative: float, trade_count: int):
        today = datetime.now().strftime("%Y-%m-%d")
        ts    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO daily_pnl (date, timestamp, cumulative, trade_count) VALUES (?,?,?,?)",
                (today, ts, cumulative, trade_count),
            )

    def get_pnl_chart(self) -> list[dict]:
        today = datetime.now().strftime("%Y-%m-%d")
        cur = self._conn().execute(
            "SELECT timestamp, cumulative FROM daily_pnl WHERE date=? ORDER BY timestamp",
            (today,),
        )
        return [{"time": r["timestamp"][11:16], "cumulative_pnl": r["cumulative"]} for r in cur.fetchall()]

    # ── Positions (live tracking) ────────────────────────────────────────────

    def upsert_position(self, trade_id: int, current_price: float, live_pnl: float):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.tx() as conn:
            conn.execute(
                """UPDATE positions SET current_price=?, live_pnl=?, last_updated=?
                   WHERE trade_id=?""",
                (current_price, live_pnl, ts, trade_id),
            )

    def insert_position(self, p: dict):
        cols = ", ".join(p.keys())
        vals = ", ".join(["?"] * len(p))
        with self.tx() as conn:
            conn.execute(f"INSERT INTO positions ({cols}) VALUES ({vals})", list(p.values()))

    def delete_position(self, trade_id: int):
        with self.tx() as conn:
            conn.execute("DELETE FROM positions WHERE trade_id=?", (trade_id,))
