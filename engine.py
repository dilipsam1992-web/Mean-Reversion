"""
engine.py — Paper Trading Engine
Connects to KiteTicker WebSocket, runs strategy, manages paper positions.
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Optional

import yaml
from kiteconnect import KiteTicker, KiteConnect

from db import DB
from strategy import Bar, SignalEngine, compute_ai_score

# ── Logging setup ─────────────────────────────────────────────────────────────

def setup_logging(log_path: str):
    fmt = "[%(asctime)s] %(message)s"
    datefmt = "%H:%M:%S"
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_path, encoding="utf-8"),
    ]
    logging.basicConfig(level=logging.INFO, format=fmt, datefmt=datefmt, handlers=handlers)

log = logging.getLogger("engine")

# ── CSV export columns (mirrors backtest exactly) ────────────────────────────
CSV_COLUMNS = [
    "date", "entry_time", "exit_time", "symbol", "side", "option_type",
    "strike", "entry_price", "exit_price", "spot_entry_price", "spot_exit_price",
    "vwap_at_entry", "vwap_at_exit", "vwap_slope", "distance_from_vwap",
    "range_width", "volatility_atr", "rsi_at_entry", "dist_from_ema",
    "minutes_from_open", "ema_slope", "vwap_slope_pre", "vol_ratio",
    "exit_reason", "pnl", "ai_score",
]

# ── Shared live state (read by FastAPI) ──────────────────────────────────────

live_state = {
    "spot":        0.0,
    "change_pct":  0.0,
    "vwap":        0.0,
    "rsi":         50.0,
    "atr":         80.0,
    "ai_score":    0.0,
    "ws_alive":    False,
    "last_tick":   None,
    "active_trades": [],   # list of dicts with live_pnl
}
_state_lock = threading.Lock()


def update_live_state(**kwargs):
    with _state_lock:
        live_state.update(kwargs)


def get_live_state() -> dict:
    with _state_lock:
        return dict(live_state)


# ── Engine ────────────────────────────────────────────────────────────────────

class PaperTradingEngine:

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)

        setup_logging(self.cfg.get("log_path", "paper_trader.log"))

        self.db       = DB(self.cfg.get("db_path", "paper_trader.db"))
        self.strategy = SignalEngine(self.cfg["strategy"])
        self.kite     = KiteConnect(api_key=self.cfg["kite"]["api_key"])
        self.kite.set_access_token(self.cfg["kite"]["access_token"])

        # 1-min OHLCV bar builder
        self._tick_bar:   Optional[dict] = None
        self._bar_minute: Optional[int]  = None

        # Cooldown tracker: option_type → last entry datetime
        self._last_entry: dict[str, datetime] = {}

        # Open trade PnL tracking
        self._open_trades: dict[int, dict] = {}   # id → trade dict

        # Daily loss guard
        self._today_pnl = 0.0

        # Prev close for change_pct
        self._prev_close: Optional[float] = None

        # Token for NIFTY BANK spot
        self._spot_token: Optional[int] = None

        self._shutdown = threading.Event()
        signal.signal(signal.SIGINT,  self._handle_shutdown)
        signal.signal(signal.SIGTERM, self._handle_shutdown)

    # ── Instrument lookup ─────────────────────────────────────────────────────

    def _get_spot_token(self) -> int:
        instruments = self.kite.instruments("NSE")
        for i in instruments:
            if i["tradingsymbol"] == "NIFTY BANK":
                return i["instrument_token"]
        raise ValueError("NIFTY BANK spot token not found")

    def _get_option_token(self, strike: int, opt_type: str) -> Optional[int]:
        from datetime import date
        def next_thursday(d: date) -> date:
            days = (3 - d.weekday()) % 7
            return d + timedelta(days=days)

        expiry = next_thursday(datetime.now().date())
        instruments = self.kite.instruments("NFO")
        for i in instruments:
            if (i.get("name") == "BANKNIFTY"
                    and i.get("instrument_type") == opt_type
                    and i.get("strike") == strike
                    and i.get("expiry") == expiry):
                return i["instrument_token"]
        return None

    # ── Tick processing ───────────────────────────────────────────────────────

    def _on_ticks(self, ws, ticks):
        for tick in ticks:
            if tick["instrument_token"] != self._spot_token:
                continue

            price  = tick.get("last_price", 0)
            ts_raw = tick.get("timestamp") or datetime.now()
            ts     = ts_raw if isinstance(ts_raw, datetime) else datetime.now()

            update_live_state(
                spot      = price,
                ws_alive  = True,
                last_tick = ts.strftime("%H:%M:%S"),
                change_pct = ((price - self._prev_close) / self._prev_close * 100)
                              if self._prev_close else 0.0,
            )

            # Build 1-min OHLCV bar
            minute = ts.minute
            if self._bar_minute != minute:
                # Close previous bar and feed to strategy
                if self._tick_bar and self._bar_minute is not None:
                    bar = Bar(
                        ts     = datetime(ts.year, ts.month, ts.day,
                                          ts.hour, self._bar_minute, 0),
                        open   = self._tick_bar["open"],
                        high   = self._tick_bar["high"],
                        low    = self._tick_bar["low"],
                        close  = self._tick_bar["close"],
                        volume = self._tick_bar["volume"],
                    )
                    self._process_bar(bar)

                self._tick_bar   = {"open": price, "high": price, "low": price,
                                    "close": price, "volume": 0}
                self._bar_minute = minute
            else:
                if self._tick_bar:
                    self._tick_bar["high"]   = max(self._tick_bar["high"], price)
                    self._tick_bar["low"]    = min(self._tick_bar["low"],  price)
                    self._tick_bar["close"]  = price
                    vol = tick.get("volume_traded", 0)
                    self._tick_bar["volume"] += vol if vol else 0

            # Live PnL update for open trades
            self._update_live_pnl(price)

    def _process_bar(self, bar: Bar):
        """Called on each completed 1-min bar."""
        # Check exits first
        for trade_id, trade in list(self._open_trades.items()):
            reason = self.strategy.check_exit(trade, bar)
            if reason:
                self._close_trade(trade_id, bar.close, reason, bar.ts)

        # Check for new entry signals
        if self.cfg.get("kill_switch", False):
            return

        risk = self.cfg["risk"]
        if len(self._open_trades) >= risk.get("max_concurrent_positions", 3):
            return

        today_loss = self.db.today_pnl()
        if today_loss < -abs(risk.get("max_daily_loss", 10000)):
            log.warning("MAX DAILY LOSS BREACHED — kill switch activated")
            return

        signal = self.strategy.on_bar(bar)
        if signal:
            # Cooldown check
            cd = self.cfg["strategy"].get("cooldown_mins", 15)
            last = self._last_entry.get(signal.option_type)
            if last and (bar.ts - last).total_seconds() < cd * 60:
                return

            self._open_trade(signal)

    def _open_trade(self, sig):
        """Simulate fill and persist trade."""
        from math import floor

        slip     = self.cfg["risk"].get("slippage_pct", 0.0005)
        spread   = self.cfg["risk"].get("option_spread_pts", 2.5)
        sg       = self.cfg["strategy"].get("strike_gap", 100)
        sl_mult  = self.cfg["strategy"].get("sl_mult", 1.8)

        # Simulate option price (ATM approximation: ~0.3% of spot for weekly)
        opt_price = sig.spot * 0.003 + sig.atr * 0.5
        opt_price = max(50.0, opt_price)
        fill      = opt_price * (1 + slip) + spread

        today = datetime.now().strftime("%Y-%m-%d")
        ts_str = sig.ts.strftime("%H:%M:%S")
        mins   = int((sig.ts.hour * 60 + sig.ts.minute) - (9 * 60 + 15))
        exp    = self._weekly_expiry_str()

        trade = {
            "date":              today,
            "entry_time":        ts_str,
            "symbol":            f"BANKNIFTY{exp}{sig.strike}{sig.option_type}",
            "side":              sig.side,
            "option_type":       sig.option_type,
            "strike":            sig.strike,
            "entry_price":       round(fill, 2),
            "spot_entry_price":  round(sig.spot, 2),
            "vwap_at_entry":     round(sig.vwap, 2),
            "vwap_slope":        round(sig.vwap_slope, 6),
            "distance_from_vwap": round(sig.spot - sig.vwap, 2),
            "range_width":       round(sig.bb_upper - sig.bb_lower, 2),
            "volatility_atr":    round(sig.atr, 2),
            "rsi_at_entry":      round(sig.rsi, 2),
            "dist_from_ema":     round(sig.spot - sig.ema20, 2),
            "minutes_from_open": mins,
            "ema_slope":         round(sig.ema_slope, 6),
            "vwap_slope_pre":    round(sig.vwap_slope, 6),
            "vol_ratio":         round(sig.vol_ratio, 3),
            "ai_score":          sig.ai_score,
        }
        trade_id = self.db.insert_trade(trade)
        trade["id"] = trade_id
        trade["live_pnl"] = 0.0
        trade["current_price"] = fill

        # SL level
        sl_price = (
            sig.spot + sig.atr * sl_mult if sig.option_type == "CE"
            else sig.spot - sig.atr * sl_mult
        )

        self._open_trades[trade_id] = trade
        self._last_entry[sig.option_type] = sig.ts

        # Insert position record
        self.db.insert_position({
            "trade_id":    trade_id,
            "option_type": sig.option_type,
            "strike":      sig.strike,
            "side":        sig.side,
            "entry_price": fill,
            "current_price": fill,
            "sl_price":    sl_price,
            "entry_time":  ts_str,
        })

        log.info(
            "MEAN_REV ENTRY | %s %s | Score: %.0f | Spot: %.0f | Fill: %.2f",
            sig.option_type, sig.strike, sig.ai_score, sig.spot, fill,
        )

        # Update shared state
        self._refresh_active_state()

    def _export_csv(self, trade: dict):
        """
        Append one closed trade to trades.csv in the backend folder.
        Pure add-on — called only after DB write succeeds.
        Never raises; logs a warning on failure.
        """
        import csv, pathlib
        csv_path = pathlib.Path(__file__).parent / "trades.csv"
        write_header = not csv_path.exists()
        try:
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
                if write_header:
                    writer.writeheader()
                writer.writerow({col: trade.get(col, "") for col in CSV_COLUMNS})
            log.info("CSV updated → %s", csv_path.name)
        except Exception as e:
            log.warning("CSV export failed (non-critical): %s", e)

    def _close_trade(self, trade_id: int, spot: float, reason: str, ts: datetime):
        trade = self._open_trades.pop(trade_id, None)
        if not trade:
            return

        slip   = self.cfg["risk"].get("slippage_pct", 0.0005)
        spread = self.cfg["risk"].get("option_spread_pts", 2.5)
        lot    = self.cfg["risk"].get("lot_size", 15)

        # ── Realistic exit price via delta model ────────────────────────────────
        # Use last known spot vs spot at entry to compute option move via delta.
        # Delta ~0.45 for near-ATM weekly options.
        entry_px  = trade["entry_price"]
        spot_e    = trade["spot_entry_price"]
        spot_move = spot - spot_e          # +ve = spot went up
        delta     = 0.45
        opt       = trade["option_type"]

        if reason == "SL_HIT":
            # SL: adverse spot move — option price rises 25-35% against us
            exit_price = entry_px * 1.30
        elif opt == "CE":
            # CE price moves WITH spot (delta positive)
            # spot fell (VWAP revert) → spot_move negative → exit_price lower → profit
            exit_price = max(entry_px + delta * spot_move, entry_px * 0.10)
        elif opt == "PE":
            # PE price moves AGAINST spot (delta negative)
            # spot rose (VWAP revert) → spot_move positive → exit_price lower → profit
            exit_price = max(entry_px - delta * spot_move, entry_px * 0.10)
        else:
            # Long straddle: profits from large move either direction
            exit_price = entry_px + 0.30 * abs(spot_move)

        # Apply slippage and spread on exit
        exit_price = exit_price * (1 - slip) - spread
        exit_price = max(exit_price, 0.5)

        if opt == "STRADDLE":
            pnl = (exit_price - entry_px) * lot
        else:
            pnl = (entry_px - exit_price) * lot

        exit_data = {
            "exit_time":      ts.strftime("%H:%M:%S"),
            "exit_price":     round(exit_price, 2),
            "spot_exit_price": round(spot, 2),
            "vwap_at_exit":   round(self.strategy._last_vwaps[-1]
                                    if self.strategy._last_vwaps else 0, 2),
            "exit_reason":    reason,
            "pnl":            round(pnl, 2),
        }
        self.db.close_trade(trade_id, exit_data)
        self.db.delete_position(trade_id)
        self.strategy.clear_signal(trade["option_type"])

        # Log PnL chart point
        today_pnl = self.db.today_pnl()
        self.db.log_pnl_point(today_pnl, len(self._open_trades))

        # ── CSV export (add-on, does not affect any existing flow) ───────────
        full_trade = {**trade, **exit_data}
        self._export_csv(full_trade)

        log.info(
            "MEAN_REV EXIT  | %s %s | %s | PnL: ₹%.0f | Spot: %.0f",
            trade["option_type"], trade["strike"], reason, pnl, spot,
        )
        self._refresh_active_state()

    def _update_live_pnl(self, spot: float):
        lot   = self.cfg["risk"].get("lot_size", 15)
        for trade_id, trade in self._open_trades.items():
            # Approximate live option price via delta
            entry    = trade["entry_price"]
            spot_e   = trade["spot_entry_price"]
            delta    = 0.45
            opt      = trade["option_type"]
            move     = spot - spot_e

            if opt == "CE":
                curr_px = max(entry - delta * move, 0.5)
                live_pnl = (entry - curr_px) * lot
            elif opt == "PE":
                curr_px = max(entry + delta * move, 0.5)
                live_pnl = (entry - curr_px) * lot
            else:
                curr_px  = entry + 0.3 * abs(move)
                live_pnl = (curr_px - entry) * lot

            trade["live_pnl"]      = round(live_pnl, 2)
            trade["current_price"] = round(curr_px, 2)
            self.db.upsert_position(trade_id, curr_px, live_pnl)

        self._refresh_active_state()

    def _refresh_active_state(self):
        active = []
        for trade_id, t in self._open_trades.items():
            entry_dt = datetime.strptime(
                f"{t['date']} {t['entry_time']}", "%Y-%m-%d %H:%M:%S"
            )
            elapsed = int((datetime.now() - entry_dt).total_seconds())
            active.append({**t, "time_elapsed": elapsed})
        update_live_state(active_trades=active)

    # ── Graceful shutdown ─────────────────────────────────────────────────────

    def _handle_shutdown(self, *_):
        log.info("Shutdown signal received — flattening all paper positions …")
        spot = live_state.get("spot", 0)
        for tid in list(self._open_trades.keys()):
            self._close_trade(tid, spot, "SHUTDOWN", datetime.now())
        self._shutdown.set()
        sys.exit(0)

    # ── WebSocket lifecycle ───────────────────────────────────────────────────

    def _on_connect(self, ws, response):
        log.info("WebSocket connected — subscribing to NIFTY BANK spot")
        ws.subscribe([self._spot_token])
        ws.set_mode(ws.MODE_FULL, [self._spot_token])
        update_live_state(ws_alive=True)
        self.strategy.reset_day()

    def _on_close(self, ws, code, reason):
        log.warning("WebSocket closed: %s %s", code, reason)
        update_live_state(ws_alive=False)

    def _on_error(self, ws, code, reason):
        log.error("WebSocket error: %s %s", code, reason)

    def _on_reconnect(self, ws, attempts):
        log.info("WebSocket reconnecting (attempt %d) …", attempts)

    # ── Main entry ────────────────────────────────────────────────────────────

    @staticmethod
    def _weekly_expiry_str() -> str:
        from datetime import date, timedelta
        d = date.today()
        days = (3 - d.weekday()) % 7
        exp  = d + timedelta(days=days)
        return exp.strftime("%y%b").upper()

    def run(self):
        log.info("=" * 60)
        log.info("  BankNifty Mean Reversion — Paper Trading Engine")
        log.info("=" * 60)

        self._spot_token = self._get_spot_token()
        log.info("NIFTY BANK spot token: %d", self._spot_token)

        # Fetch prev close for change_pct
        try:
            from datetime import date, timedelta
            prev = date.today() - timedelta(days=1)
            hist = self.kite.historical_data(
                self._spot_token, prev, prev, "day"
            )
            if hist:
                self._prev_close = hist[-1]["close"]
        except Exception as e:
            log.warning("Could not fetch prev close: %s", e)

        ticker = KiteTicker(
            self.cfg["kite"]["api_key"],
            self.cfg["kite"]["access_token"],
        )
        ticker.on_ticks     = self._on_ticks
        ticker.on_connect   = self._on_connect
        ticker.on_close     = self._on_close
        ticker.on_error     = self._on_error
        ticker.on_reconnect = self._on_reconnect

        ticker.connect(threaded=True)
        log.info("Ticker started. Waiting for market data …")

        while not self._shutdown.is_set():
            time.sleep(1)