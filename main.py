"""
main.py — FastAPI backend
Run with: uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any

import yaml
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from db import DB
from engine import PaperTradingEngine, get_live_state

# ── App init ──────────────────────────────────────────────────────────────────

app = FastAPI(title="BankNifty Mean Reversion Paper Trader")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load config and init shared engine + db
with open("config.yaml") as f:
    _cfg = yaml.safe_load(f)

_db     = DB(_cfg.get("db_path", "paper_trader.db"))
_engine = PaperTradingEngine("config.yaml")


# ── Start engine in background thread ────────────────────────────────────────

def _start_engine():
    try:
        _engine.run()
    except Exception as e:
        import logging
        logging.getLogger("main").error("Engine crashed: %s", e)


_engine_thread = threading.Thread(target=_start_engine, daemon=True)
_engine_thread.start()


# ── Helper ───────────────────────────────────────────────────────────────────

def _market_status() -> str:
    t = datetime.now().time()
    h, m = t.hour, t.minute
    if (h == 9 and m < 15):
        return "PRE-OPEN"
    if (h == 9 and m >= 15) or (9 < h < 15) or (h == 15 and m <= 30):
        return "OPEN"
    return "CLOSED"


# ── API Endpoints ─────────────────────────────────────────────────────────────

@app.get("/api/spot")
def get_spot() -> dict[str, Any]:
    state = get_live_state()
    return {
        "price":      round(state["spot"], 2),
        "change_pct": round(state["change_pct"], 3),
        "vwap":       round(state["vwap"], 2),
        "rsi":        round(state["rsi"], 1),
        "atr":        round(state["atr"], 2),
        "ai_score":   round(state["ai_score"], 1),
        "ws_alive":   state["ws_alive"],
        "last_tick":  state["last_tick"],
        "market_status": _market_status(),
        "time_ist":   datetime.now().strftime("%H:%M:%S"),
    }


@app.get("/api/active")
def get_active() -> list[dict]:
    state  = get_live_state()
    active = state.get("active_trades", [])
    result = []
    for t in active:
        entry_dt = datetime.strptime(
            f"{t['date']} {t['entry_time']}", "%Y-%m-%d %H:%M:%S"
        )
        elapsed = int((datetime.now() - entry_dt).total_seconds())
        sl_atr  = t.get("volatility_atr", 80) * _cfg["strategy"].get("sl_mult", 1.8)
        result.append({
            **t,
            "time_elapsed":  elapsed,
            "elapsed_str":   f"{elapsed // 60}m {elapsed % 60}s",
            "sl_price":      round(
                t["spot_entry_price"] + sl_atr
                if t["option_type"] == "CE"
                else t["spot_entry_price"] - sl_atr, 2
            ),
            "target_price":  round(t["vwap_at_entry"], 2),
        })
    return result


@app.get("/api/history")
def get_history() -> list[dict]:
    return _db.get_history(50)


@app.get("/api/pnl-chart")
def get_pnl_chart() -> list[dict]:
    points = _db.get_pnl_chart()
    # Always include 09:15 origin point
    if not points or points[0]["time"] != "09:15":
        points.insert(0, {"time": "09:15", "cumulative_pnl": 0})
    return points


@app.get("/api/stats")
def get_stats() -> dict[str, Any]:
    today  = _db.today_stats()
    alltime = _db.all_stats()
    state  = get_live_state()

    live_pnl = sum(t.get("live_pnl", 0) for t in state.get("active_trades", []))
    today_closed = today.get("total_pnl", 0)

    return {
        # Today
        "today_pnl":       round(today_closed + live_pnl, 2),
        "today_closed_pnl": round(today_closed, 2),
        "today_live_pnl":   round(live_pnl, 2),
        "today_trades":     today.get("total", 0),
        "today_wins":       today.get("wins", 0),
        "today_losses":     today.get("losses", 0),
        "today_best":       round(today.get("best_trade", 0), 2),
        "today_avg_pnl":    round(today.get("avg_pnl", 0), 2),
        # All-time
        "total_trades":     alltime.get("total_trades", 0),
        "total_wins":       alltime.get("wins", 0),
        "win_rate":         round(
            alltime["wins"] / alltime["total_trades"] * 100
            if alltime.get("total_trades") else 0, 1
        ),
        "total_pnl":        round(alltime.get("total_pnl", 0), 2),
        "avg_pnl":          round(alltime.get("avg_pnl", 0), 2),
        # Engine
        "open_positions":   len(state.get("active_trades", [])),
        "ws_alive":         state["ws_alive"],
        "kill_switch":      _cfg.get("kill_switch", False),
        "max_daily_loss":   _cfg["risk"].get("max_daily_loss", 10000),
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "time": datetime.now().isoformat()}
