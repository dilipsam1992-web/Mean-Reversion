"""
strategy.py — Real-time Mean Reversion signal engine
Runs on every 1-min bar close; mirrors the backtest logic exactly.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, time
from typing import Optional

import numpy as np

log = logging.getLogger("strategy")


# ── Bar dataclass ─────────────────────────────────────────────────────────────

@dataclass
class Bar:
    ts:     datetime
    open:   float
    high:   float
    low:    float
    close:  float
    volume: float


# ── Signal output ─────────────────────────────────────────────────────────────

@dataclass
class Signal:
    option_type:  str       # CE / PE / STRADDLE
    side:         str       # SHORT / LONG
    strike:       int
    spot:         float
    vwap:         float
    rsi:          float
    atr:          float
    ema20:        float
    ema_slope:    float
    vwap_slope:   float
    vol_ratio:    float
    bb_upper:     float
    bb_lower:     float
    ai_score:     float
    ts:           datetime


# ── Indicator state ───────────────────────────────────────────────────────────

class IndicatorState:
    """Maintains rolling indicator state for real-time computation."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        bb_p  = cfg.get("bb_period", 20)
        atr_p = cfg.get("atr_period", 14)
        avg_p = cfg.get("atr_avg_period", 20)
        rsi_p = 14

        self.closes  : deque = deque(maxlen=max(bb_p, 50) + 5)
        self.highs   : deque = deque(maxlen=atr_p + 5)
        self.lows    : deque = deque(maxlen=atr_p + 5)
        self.volumes : deque = deque(maxlen=25)
        self.atrs    : deque = deque(maxlen=avg_p + 5)
        self.emas    : deque = deque(maxlen=10)

        self._ema20    : Optional[float] = None
        self._atr      : Optional[float] = None
        self._prev_close: Optional[float] = None

        # VWAP intraday accumulators
        self._cum_tp_vol = 0.0
        self._cum_vol    = 0.0

        # RSI
        self._rsi_period  = rsi_p
        self._avg_gain    : Optional[float] = None
        self._avg_loss    : Optional[float] = None
        self._rsi_closes  : deque = deque(maxlen=rsi_p + 2)

        self.bar_count = 0

    def reset_day(self):
        """Call at market open each day to reset VWAP accumulators."""
        self._cum_tp_vol = 0.0
        self._cum_vol    = 0.0
        self.bar_count   = 0
        self._ema20      = None
        self._atr        = None
        self._prev_close = None
        self._avg_gain   = None
        self._avg_loss   = None
        self.closes.clear()
        self.highs.clear()
        self.lows.clear()
        self.volumes.clear()
        self.atrs.clear()
        self.emas.clear()
        self._rsi_closes.clear()

    def update(self, bar: Bar) -> dict:
        """Feed one completed 1-min bar; returns computed indicator snapshot."""
        c, h, l, v = bar.close, bar.high, bar.low, bar.volume
        self.bar_count += 1

        self.closes.append(c)
        self.highs.append(h)
        self.lows.append(l)
        self.volumes.append(v)

        # ── VWAP ─────────────────────────────────────────────────────────────
        # Capture VWAP BEFORE adding current bar so distance_from_vwap is real.
        # (If we add current bar first, VWAP ≈ close → distance always ≈ 0)
        vwap_prev = self._cum_tp_vol / self._cum_vol if self._cum_vol > 0 else None
        tp = (h + l + c) / 3
        self._cum_tp_vol += tp * v
        self._cum_vol    += v
        vwap_curr = self._cum_tp_vol / self._cum_vol if self._cum_vol > 0 else c
        # Use prior VWAP for distance calc (non-zero), fall back to current on bar 1
        vwap = vwap_prev if vwap_prev is not None else vwap_curr

        # ── EMA-20 ───────────────────────────────────────────────────────────
        alpha = 2.0 / (20 + 1)
        if self._ema20 is None:
            self._ema20 = c
        else:
            self._ema20 = alpha * c + (1 - alpha) * self._ema20
        self.emas.append(self._ema20)

        ema_slope = 0.0
        if len(self.emas) >= 6:
            ema_slope = (self.emas[-1] - self.emas[-6]) / (self.emas[-6] if self.emas[-6] != 0 else 1)

        # ── ATR-14 ───────────────────────────────────────────────────────────
        atr_p = self.cfg.get("atr_period", 14)
        if self._prev_close is not None:
            tr = max(h - l, abs(h - self._prev_close), abs(l - self._prev_close))
            if self._atr is None:
                self._atr = tr
            else:
                self._atr = (self._atr * (atr_p - 1) + tr) / atr_p
            self.atrs.append(self._atr)
        self._prev_close = c

        atr_avg = float(np.mean(list(self.atrs))) if self.atrs else (self._atr or 80.0)

        # ── Bollinger Bands (20, 2) ───────────────────────────────────────────
        bb_p = self.cfg.get("bb_period", 20)
        bb_upper = bb_lower = bb_mid = c
        if len(self.closes) >= bb_p:
            arr   = np.array(list(self.closes)[-bb_p:])
            bb_mid   = arr.mean()
            bb_std   = arr.std(ddof=0)
            bb_upper = bb_mid + 2 * bb_std
            bb_lower = bb_mid - 2 * bb_std

        # ── RSI-14 ───────────────────────────────────────────────────────────
        self._rsi_closes.append(c)
        rsi = 50.0
        if len(self._rsi_closes) >= self._rsi_period + 1:
            arr    = list(self._rsi_closes)
            deltas = np.diff(arr)
            gains  = np.where(deltas > 0, deltas, 0)
            losses = np.where(deltas < 0, -deltas, 0)
            if self._avg_gain is None:
                self._avg_gain = gains[-self._rsi_period:].mean()
                self._avg_loss = losses[-self._rsi_period:].mean()
            else:
                self._avg_gain = (self._avg_gain * (self._rsi_period - 1) + gains[-1]) / self._rsi_period
                self._avg_loss = (self._avg_loss * (self._rsi_period - 1) + losses[-1]) / self._rsi_period
            rs  = self._avg_gain / self._avg_loss if self._avg_loss > 0 else 100
            rsi = 100 - 100 / (1 + rs)

        # ── Volume ratio ──────────────────────────────────────────────────────
        vol_avg   = float(np.mean(list(self.volumes)[:-1])) if len(self.volumes) > 1 else v
        vol_ratio = v / vol_avg if vol_avg > 0 else 1.0

        # ── VWAP slope ───────────────────────────────────────────────────────
        vwap_slope = 0.0  # computed externally across bars

        return {
            "close": c, "vwap": vwap_curr, "vwap_prev": vwap_prev or vwap_curr, "ema20": self._ema20 or c,
            "ema_slope": ema_slope, "atr": self._atr or 80,
            "atr_avg": atr_avg, "bb_upper": bb_upper,
            "bb_lower": bb_lower, "bb_mid": bb_mid,
            "rsi": rsi, "vol_ratio": vol_ratio,
            "bar_count": self.bar_count,
        }


# ── AI Score ──────────────────────────────────────────────────────────────────

def compute_ai_score(
    rsi: float, distance_from_vwap: float, range_width: float,
    volatility_atr: float, vol_ratio: float, option_type: str,
    vwap_mult: float,
) -> float:
    RSI_SELL_CE = 72; RSI_BUY_PE = 28
    if option_type == "CE":
        rsi_score = min((rsi - RSI_SELL_CE) / (100 - RSI_SELL_CE), 1.0) * 30 if rsi >= RSI_SELL_CE else 0
    elif option_type == "PE":
        rsi_score = min((RSI_BUY_PE - rsi) / RSI_BUY_PE, 1.0) * 30 if rsi <= RSI_BUY_PE else 0
    else:
        rsi_score = min(abs(rsi - 50) / 50, 1.0) * 15

    rw        = range_width if range_width > 0 else 1
    bb_score  = min(abs(distance_from_vwap) / rw, 1.0) * 25
    atr       = volatility_atr if volatility_atr > 0 else 1
    vwap_score = min(abs(distance_from_vwap) / (vwap_mult * atr), 1.0) * 25
    vol_score  = min((vol_ratio - 1.0) / 2.0, 1.0) * 20 if vol_ratio > 1 else 0

    return round(min(rsi_score + bb_score + vwap_score + vol_score, 100.0), 1)


# ── Range day detector ────────────────────────────────────────────────────────

def is_range_bound(indic: dict, cfg: dict) -> bool:
    ema_ok = abs(indic["ema_slope"]) < cfg.get("ema_slope_thresh", 0.05)
    atr_ok = indic["atr"] < indic["atr_avg"] * 1.15
    return ema_ok and atr_ok


# ── Signal generator ──────────────────────────────────────────────────────────

class SignalEngine:
    """
    Wraps IndicatorState; emits Signal objects when entry/exit conditions fire.
    """

    def __init__(self, cfg: dict):
        self.cfg   = cfg
        self.indic = IndicatorState(cfg)
        self._last_vwaps: deque = deque(maxlen=6)
        self._open_signals: dict[str, Signal] = {}   # option_type → open signal

    def reset_day(self):
        self.indic.reset_day()
        self._last_vwaps.clear()
        self._open_signals.clear()

    def on_bar(self, bar: Bar) -> Optional[Signal]:
        """Call on each completed 1-min bar. Returns a Signal or None."""
        snap = self.indic.update(bar)

        # Need at least 30 bars before emitting signals
        if snap["bar_count"] < 30:
            return None

        # Skip last 30 mins before close
        t = bar.ts.time()
        if t >= time(15, 0):
            return None

        self._last_vwaps.append(snap["vwap"])
        vwap_slope = 0.0
        if len(self._last_vwaps) >= 6:
            vwap_slope = (self._last_vwaps[-1] - self._last_vwaps[-6]) / (self._last_vwaps[-6] or 1)

        rsi   = snap["rsi"]
        close = snap["close"]
        vwap  = snap["vwap_prev"]   # use prior-bar VWAP → non-zero distance
        atr   = snap["atr"]
        bb_u  = snap["bb_upper"]
        bb_l  = snap["bb_lower"]
        ema20 = snap["ema20"]
        vr    = snap["vol_ratio"]

        if not is_range_bound(snap, self.cfg):
            return None

        rsi_ce  = self.cfg.get("rsi_sell_ce", 72)
        rsi_pe  = self.cfg.get("rsi_buy_pe", 28)
        vm      = self.cfg.get("vwap_mult", 1.5)
        sg      = self.cfg.get("strike_gap", 100)

        signal = None

        bb_width = (bb_u - bb_l) if (bb_u - bb_l) > 0 else 1

        # ── Entry thresholds ────────────────────────────────────────────────
        # Stats on real range-bound days:
        #   strict (close >= bb_upper): fires ~0.56x/day → too rare, misses most days
        #   relaxed 15% zone:           fires ~1.0x/day  → right frequency
        # Use 15% proximity: price within top/bottom 15% of the BB band width
        bb_upper_zone = bb_u - 0.15 * bb_width   # top 15% of band
        bb_lower_zone = bb_l + 0.15 * bb_width   # bottom 15% of band

        # Signal 1: RSI overbought + price in upper BB zone → Sell CE
        if rsi > rsi_ce and close >= bb_upper_zone and "CE" not in self._open_signals:
            strike = round(close / sg) * sg
            dist   = close - vwap
            score  = compute_ai_score(rsi, dist, bb_width, atr, vr, "CE", vm)
            signal = Signal("CE", "SHORT", strike, close, vwap, rsi, atr,
                            ema20, snap["ema_slope"], vwap_slope, vr, bb_u, bb_l, score, bar.ts)
            log.debug("CE signal | RSI=%.1f BB_zone=%.0f close=%.0f score=%.1f",
                      rsi, bb_upper_zone, close, score)

        # Signal 2: RSI oversold + price in lower BB zone → Sell PE
        elif rsi < rsi_pe and close <= bb_lower_zone and "PE" not in self._open_signals:
            strike = round(close / sg) * sg
            dist   = close - vwap
            score  = compute_ai_score(rsi, dist, bb_width, atr, vr, "PE", vm)
            signal = Signal("PE", "SHORT", strike, close, vwap, rsi, atr,
                            ema20, snap["ema_slope"], vwap_slope, vr, bb_u, bb_l, score, bar.ts)
            log.debug("PE signal | RSI=%.1f BB_zone=%.0f close=%.0f score=%.1f",
                      rsi, bb_lower_zone, close, score)

        # Signal 3: VWAP ±1.5×ATR deviation → Buy Straddle
        elif abs(close - vwap) >= vm * atr and "STRADDLE" not in self._open_signals:
            strike = round(close / sg) * sg
            dist   = close - vwap
            score  = compute_ai_score(rsi, dist, bb_width, atr, vr, "STRADDLE", vm)
            signal = Signal("STRADDLE", "LONG", strike, close, vwap, rsi, atr,
                            ema20, snap["ema_slope"], vwap_slope, vr, bb_u, bb_l, score, bar.ts)

        if signal:
            self._open_signals[signal.option_type] = signal

        return signal

    def check_exit(self, trade: dict, current_bar: Bar) -> Optional[str]:
        """
        Returns exit_reason string if trade should be closed, else None.
        trade: dict with keys matching DB schema.
        """
        snap = self.indic.update.__self__ if hasattr(self.indic.update, "__self__") else self.indic
        # Use last known indicators
        close = current_bar.close
        vwap  = self._last_vwaps[-1] if self._last_vwaps else trade["vwap_at_entry"]

        rsi_exit  = self.cfg.get("rsi_exit", 50)
        sl_mult   = self.cfg.get("sl_mult", 1.8)
        time_exit = self.cfg.get("time_exit_mins", 60)
        atr       = trade.get("volatility_atr", 80)

        opt  = trade["option_type"]
        side = trade["side"]

        # 1. VWAP reversion
        if opt in ("CE", "STRADDLE") and close <= vwap:
            return "VWAP_REVERT"
        if opt == "PE" and close >= vwap:
            return "VWAP_REVERT"

        # 2. RSI cross 50
        last_rsi = list(self.indic._rsi_closes)
        if len(last_rsi) >= 2:
            curr_rsi_approx = self.indic._avg_gain and (
                100 - 100 / (1 + self.indic._avg_gain / max(self.indic._avg_loss, 0.0001))
            ) or 50
            if opt == "CE" and curr_rsi_approx < rsi_exit:
                return "RSI_CROSS"
            if opt == "PE" and curr_rsi_approx > rsi_exit:
                return "RSI_CROSS"

        # 3. Time exit
        entry_dt = datetime.strptime(f"{trade['date']} {trade['entry_time']}", "%Y-%m-%d %H:%M:%S")
        elapsed  = (current_bar.ts - entry_dt).total_seconds() / 60
        if elapsed >= time_exit:
            return "TIME_EXIT"

        # 4. SL breach (spot-based)
        sl_atr = atr * sl_mult
        spot_e = trade["spot_entry_price"]
        if opt == "CE" and close > spot_e + sl_atr:
            return "SL_HIT"
        if opt == "PE" and close < spot_e - sl_atr:
            return "SL_HIT"

        return None

    def clear_signal(self, option_type: str):
        self._open_signals.pop(option_type, None)