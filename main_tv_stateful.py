# main_tv_stateful.py
"""
============================================================================
EMA 4/44 DIFF + TSI + BB WIDTH STRATEGY - TRADING RULES
============================================================================

ENTRY RULES (BUY):
------------------
ALL of the following conditions must be satisfied:

1. CONFIRMED CANDLE ONLY:
   - Entry signals are checked only on confirmed (closed) 3-minute candles
   - The currently forming candle is excluded from entry signal detection
   - This ensures we enter only after a candle has fully closed

2. EMA_4_44 diff > 10
   - Current bar's EMA 4/44 difference must be above 10%
   - Calculated as: ((EMA4 - EMA44) / EMA4) * 100.0

3. TSI > -10
   - Current bar's 3-minute TSI must be above -10
   - TSI calculation: Long=50, Short=25, Signal Length=10 (from config)

4. BB_width > 20
   - Current bar's Bollinger Band width must be above 20%
   - BB_width = ((BB_upper - BB_lower) / BB_basis) * 100.0
   - BB parameters: Length=20, StdDev=2.0

BUY_RULE = (Condition 2) AND (Condition 3) AND (Condition 4)
BUY_EDGE = BUY_RULE AND (previous bar did NOT have BUY_RULE) - Fresh up-cross only


EXIT RULES (SELL):
------------------
ANY ONE of the following conditions triggers exit IMMEDIATELY (no candle confirmation needed):

1. 10% Profit Target
   - Exit IMMEDIATELY when current PnL >= 10.0% (real-time check)
   - Calculated as: (current_price / entry_price - 1.0) * 100.0
   - Uses live LTP, exits as soon as profit target is hit

2. BB_width Stop (based on previous candle)
   - Exit threshold is calculated from previous confirmed candle's closing BB_width
   - Threshold = floor(previous_candle_BB_width / 10) * 10
   - Example: If previous candle BB_width was 65, exit when current BB_width < 60
   - Example: If previous candle BB_width was 76, exit when current BB_width < 70
   - Minimum threshold is 20 (if calculated threshold < 20, use 20)
   - Uses live BB_width calculation with current LTP
   - This acts as a dynamic trailing stop based on recent volatility

NOTE: All exits happen in REAL-TIME using current LTP and live indicator calculations.
      No candle confirmation is required for exits - we want to lock in profits/losses immediately.


TRADING WINDOW:
---------------
- Trading Hours: 9:20 AM onwards
- No new entries before 9:20 AM
- Positions can be carried overnight (no auto square-off)


INDEX SELECTION:
----------------
- Monday, Tuesday → Trade NIFTY options (price range: 70-170)
- Wednesday, Thursday, Friday → Trade SENSEX options (price range: 160-300)
- Weekend (Sat, Sun) → SENSEX (fallback)

PRICE RANGES:
-------------
- NIFTY: Contracts with LTP between 70 and 170
- SENSEX: Contracts with LTP between 160 and 300

POSITION MANAGEMENT:
-------------------
- Only one position at a time (no new entries until current position is exited)
- No timeout - positions held until exit conditions are met
- Positions can be carried overnight


TIMEFRAMES:
-----------
- Primary trading timeframe: 3-minute bars
- Entry signal detection: 3-minute EMA/TSI/BB_width
- Exit decision: Real-time BB_width ratcheting

============================================================================
"""

import argparse, os, toml, pandas as pd, numpy as np, json, time, pathlib, pickle

from core.utils import setup_logger
from core.state import State
from core.position import Position
from brokers.kite import KiteBroker
from strategies.tv_angles_strategy import TvAnglesParams, compute_signals, _ema_pine
from selection.picker import which_index_for_today, build_pool, PickConfig
from core.sizing import affordable_lots
from core.ratelimit import OrderRateLimiter

IST_TZ = "Asia/Kolkata"

# =========================
# Instruments cache (RAM + Disk)
# =========================
_INSTR_CACHE = {"ts": 0.0, "rows": None}
_CACHE_DIR = pathlib.Path(".cache")
_CACHE_DIR.mkdir(exist_ok=True)
_CACHE_FILE = _CACHE_DIR / "instruments.pkl"
_CACHE_META = _CACHE_DIR / "instruments.meta.json"

pd.set_option('future.no_silent_downcasting', True) #Suppress warning logs

def _load_disk_cache():
    if _CACHE_FILE.exists() and _CACHE_META.exists():
        try:
            with open(_CACHE_META, "r", encoding="utf-8") as f:
                meta = json.load(f)
            with open(_CACHE_FILE, "rb") as f:
                rows = pickle.load(f)
            return float(meta.get("ts", 0.0)), rows
        except Exception:
            return 0.0, None
    return 0.0, None

def _save_disk_cache(rows):
    try:
        with open(_CACHE_FILE, "wb") as f:
            pickle.dump(rows, f)
        with open(_CACHE_META, "w", encoding="utf-8") as f:
            json.dump({"ts": time.time()}, f)
    except Exception:
        pass

def _get_instruments_cached(kite, ttl_sec=900, log=None):
    """Return instruments with retries, RAM+disk cache, and graceful fallback."""
    now = time.time()

    # RAM cache fresh?
    if _INSTR_CACHE["rows"] is not None and now - _INSTR_CACHE["ts"] < ttl_sec:
        return _INSTR_CACHE["rows"]

    # Disk cache?
    disk_ts, disk_rows = _load_disk_cache()
    if disk_rows is not None and now - disk_ts < ttl_sec:
        _INSTR_CACHE.update({"ts": disk_ts, "rows": disk_rows})
        return disk_rows

    # Refresh from API with backoff
    last_err = None
    for attempt in range(4):
        try:
            rows = kite.instruments()
            _INSTR_CACHE.update({"ts": now, "rows": rows})
            _save_disk_cache(rows)
            if log: log.info(f"Refreshed instruments (n={len(rows)}).")
            return rows
        except Exception as e:
            last_err = e
            wait = 0.8 * (attempt + 1)
            if log: log.warning(f"instruments() failed (try {attempt+1}/4): {e}. Backing off {wait:.1f}s.")
            time.sleep(wait)

    # Fallback to stale disk copy if any
    if disk_rows is not None:
        if log: log.warning("Using stale instruments from disk cache due to repeated API failures.")
        _INSTR_CACHE.update({"ts": disk_ts, "rows": disk_rows})
        return disk_rows

    if log: log.error(f"Could not obtain instruments and no cache present: {last_err}")
    return []

# =========================
# Providers (DUMMY + LIVE)
# =========================
def get_bars_3m_dummy(symbol: str, n=400, **_):
    idx = pd.date_range(end=pd.Timestamp.now(), periods=n, freq="3min")
    price = 150 + np.cumsum(np.random.randn(n))
    return pd.DataFrame({"close": price, "is_confirmed": True}, index=idx)

def dummy_option_chain(index_name: str, **_):
    from datetime import datetime, timedelta
    now = datetime.now()
    expiries = [now + timedelta(days=i) for i in (1, 2, 7)]
    strikes = [20000 + x * 50 for x in range(-10, 11)]
    syms = []
    for e in expiries:
        for s in strikes:
            for t in ("CE", "PE"):
                ltp = 170 - abs(20000 - s) * (0.7 if t == "CE" else 0.6) / 50
                syms.append({
                    "tradingsymbol": f"{index_name}{e:%d%b}{s}{t}".upper(),
                    "strike": float(s),
                    "expiry": e.date(),
                    "instrument_type": t,
                    "exchange": "NFO",
                    "ltp": max(10, ltp),
                    "lot_size": 50,
                    "instrument_token": 999999
                })
    underlying = 20000.0
    return syms, underlying, expiries

def get_bars_3m_live(token_or_row, n=400, kite=None):
    assert kite is not None, "kite client required for live get_bars_3m_live"
    token = token_or_row["instrument_token"] if isinstance(token_or_row, dict) else int(token_or_row)

    to_dt = pd.Timestamp.now(tz=IST_TZ).to_pydatetime()
    # ~3 days back so EMAs stabilize
    from_dt = (pd.Timestamp.now(tz=IST_TZ) - pd.Timedelta(days=3)).to_pydatetime()

    candles = kite.historical_data(
        instrument_token=token,
        from_date=from_dt,
        to_date=to_dt,
        interval="3minute",
        continuous=False,
        oi=False,
    )
    if not candles:
        idx = pd.date_range(end=pd.Timestamp.now(), periods=1, freq="3min")
        return pd.DataFrame({"close": [np.nan], "is_confirmed": [True]}, index=idx)

    df = pd.DataFrame(candles)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    out = pd.DataFrame(index=df.index)
    out["close"] = df["close"].astype(float)
    out["is_confirmed"] = True
    return out.tail(n)

def get_bars_1m_live(token_or_row, n=1200, kite=None):
    """Fetch 1-minute bars for dual timeframe TSI strategy"""
    assert kite is not None, "kite client required for live get_bars_1m_live"
    token = token_or_row["instrument_token"] if isinstance(token_or_row, dict) else int(token_or_row)

    to_dt = pd.Timestamp.now(tz=IST_TZ).to_pydatetime()
    # ~3 days back so EMAs stabilize
    from_dt = (pd.Timestamp.now(tz=IST_TZ) - pd.Timedelta(days=3)).to_pydatetime()

    candles = kite.historical_data(
        instrument_token=token,
        from_date=from_dt,
        to_date=to_dt,
        interval="minute",
        continuous=False,
        oi=False,
    )
    if not candles:
        idx = pd.date_range(end=pd.Timestamp.now(), periods=1, freq="1min")
        return pd.DataFrame({"close": [np.nan], "is_confirmed": [True]}, index=idx)

    df = pd.DataFrame(candles)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    out = pd.DataFrame(index=df.index)
    out["close"] = df["close"].astype(float)
    out["is_confirmed"] = True
    return out.tail(n)

def live_option_chain_for_today(index_name: str, kite=None, log=None):
    """Fetch near-expiry option chain with cached instruments and rate-limited LTP.
    Returns ALL contracts with LTP (no price filtering - that's done in main function)."""
    assert kite is not None, "kite client required for live option chain"
    import datetime as _dt

    instruments = _get_instruments_cached(kite, ttl_sec=900, log=log)
    if not instruments:
        if log: log.warning("No instruments available (API throttled and no cache). Skipping scan.")
        return [], None, []

    preferred_exch = "NFO" if index_name == "NIFTY" else "BFO"
    
    rows = [
        r for r in instruments
        if r.get("segment") in (f"{preferred_exch}-OPT",) and r.get("name") == index_name
    ]
    if not rows:
        rows = [r for r in instruments if r.get("instrument_type") in ("CE", "PE") and r.get("name") == index_name]
        if not rows:
            return [], None, []

    today = _dt.date.today()
    expiries = sorted({r["expiry"] for r in rows if r.get("expiry")})
    expiries = [e for e in expiries if e >= today]
    if not expiries:
        return [], None, []
    
    # Return contracts for first 3 future expiries (to avoid fetching too many contracts)
    # This allows the main function to try multiple expiries if one has no contracts
    # Limit to first 3 expiries to avoid timeout/rate limit issues
    limited_expiries = expiries[:3] if len(expiries) > 3 else expiries
    if log and len(expiries) > 3:
        log.info(f"Limiting to first 3 expiries: {limited_expiries} (out of {len(expiries)} total)")
    all_rows = [r for r in rows if r.get("expiry") in limited_expiries]

    ts_map = {f'{r["exchange"]}:{r["tradingsymbol"]}': r for r in all_rows}

    # LTP - fetch for all contracts (all expiries) in batches
    ltps = {}
    use_tokens = False
    try:
        keys = list(ts_map.keys())
        if len(keys) > 500:
            keys = keys[:500]
        ltps = kite.ltp(keys)  # {"EXCH:TS": {"last_price": ...}}
    except Exception:
        use_tokens = True
        tokens = [r["instrument_token"] for r in all_rows]
        if len(tokens) > 500:
            tokens = tokens[:500]
        for i in range(0, len(tokens), 50):
            batch = tokens[i:i+50]
            for attempt in range(3):
                try:
                    part = kite.ltp(batch)
                    ltps.update({str(k): v for k, v in part.items()})
                    break
                except Exception:
                    time.sleep(0.6 * (attempt + 1))

    # Return ALL contracts (include those without LTP - main function will handle filtering)
    pool = []
    for k, r in ts_map.items():
        last_price = None
        if not use_tokens:
            if k in ltps:
                last_price = float(ltps[k]["last_price"])
        else:
            tok = str(r["instrument_token"])
            if tok in ltps:
                last_price = float(ltps[tok]["last_price"])
        
        # Return contract even if LTP is None - main function will filter
        pool.append({
            "tradingsymbol": r["tradingsymbol"],
            "strike": float(r["strike"]),
            "expiry": r["expiry"],
            "instrument_type": r["instrument_type"],
            "exchange": r["exchange"],
            "ltp": last_price if last_price is not None else 0.0,
            "lot_size": int(r.get("lot_size", 1)),
            "instrument_token": int(r["instrument_token"]),
        })

    # spot sort
    underlying_last = None
    try:
        idx_symbol = "NSE:NIFTY 50" if index_name == "NIFTY" else "BSE:SENSEX"
        underlying_last = float(kite.ltp([idx_symbol])[idx_symbol]["last_price"])
    except Exception:
        if pool:
            underlying_last = float(np.median([p["strike"] for p in pool]))

    if underlying_last is not None:
        pool.sort(key=lambda s: abs(s["strike"] - underlying_last))

    # Return limited expiries (the ones we actually fetched contracts for)
    return pool, underlying_last, limited_expiries

# =========================
# Reconciliation helpers
# =========================
def _split_symbol(exch_colon_ts: str):
    if ":" in exch_colon_ts:
        a, b = exch_colon_ts.split(":", 1)
        return a, b
    return None, exch_colon_ts

def _live_net_qty_for_symbol(kite, exch_colon_ts: str) -> int:
    try:
        exch, ts = _split_symbol(exch_colon_ts)
        pos = kite.positions()
        for p in pos.get("net", []):
            if p.get("exchange") == exch and p.get("tradingsymbol") == ts:
                return int(p.get("quantity", 0))
    except Exception:
        pass
    return 0

def _reconcile_state_with_broker(state: State, kite, use_live: bool, log):
    data = state.read()
    pos_map = data.get("positions", {})
    to_drop = []
    for sym, _ in pos_map.items():
        if use_live and kite is not None:
            net_qty = _live_net_qty_for_symbol(kite, sym)
            if net_qty == 0:
                to_drop.append(sym)
    for sym in to_drop:
        state.drop_position(sym)
        log.info(f"Reconciler: dropped orphaned position {sym} (not found at broker)")

# =========================
# TZ helpers
# =========================
def _normalize_index_naive_ist(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure index is tz-naive but in IST time."""
    if getattr(df.index, "tz", None) is not None:
        df = df.copy()
        df.index = df.index.tz_convert(IST_TZ).tz_localize(None)
    return df

def _to_naive_ist(ts_str_or_ts) -> pd.Timestamp:
    t = pd.Timestamp(ts_str_or_ts)
    if t.tzinfo is not None:
        return t.tz_convert(IST_TZ).tz_localize(None)
    return t

# =========================
# diff% helpers
# =========================
def _diff_pct_from_row(row) -> float:
    # (ema10 - ema20) / ema10 * 100
    ema10 = float(row["ema10"])
    ema20 = float(row["ema20"])
    if pd.isna(ema10) or ema10 == 0:
        return 0.0
    return (ema10 - ema20) / ema10 * 100.0

def _last_diff_with_ltp(bars: pd.DataFrame, params: TvAnglesParams, ltp: float) -> float:
    bars = _normalize_index_naive_ist(bars)
    live = bars.copy()
    live.iloc[-1, live.columns.get_loc("close")] = float(ltp)
    data_live = compute_signals(live, params)
    last = data_live.iloc[-1]
    return _diff_pct_from_row(last)

def _last_diff_3_10_with_ltp(bars: pd.DataFrame, params: TvAnglesParams, ltp: float) -> float:
    """Calculate live diff_3_10 using current LTP"""
    bars = _normalize_index_naive_ist(bars)
    live = bars.copy()
    live.iloc[-1, live.columns.get_loc("close")] = float(ltp)
    data_live = compute_signals(live, params)
    last = data_live.iloc[-1]
    ema3 = float(last["ema3"])
    ema10 = float(last["ema10"])
    if pd.isna(ema3) or ema3 == 0:
        return 0.0
    return (ema3 - ema10) / ema3 * 100.0

def _last_diff_7_30_with_ltp(bars: pd.DataFrame, params: TvAnglesParams, ltp: float) -> float:
    """Calculate live diff_7_30 using current LTP"""
    bars = _normalize_index_naive_ist(bars)
    live = bars.copy()
    live.iloc[-1, live.columns.get_loc("close")] = float(ltp)
    data_live = compute_signals(live, params)
    last = data_live.iloc[-1]
    ema7 = float(last["ema7"])
    ema30 = float(last["ema30"])
    if pd.isna(ema7) or ema7 == 0:
        return 0.0
    return (ema7 - ema30) / ema7 * 100.0

def _last_diff_5_13_with_ltp(bars: pd.DataFrame, params: TvAnglesParams, ltp: float) -> float:
    """Calculate live diff_5_13 using current LTP"""
    bars = _normalize_index_naive_ist(bars)
    live = bars.copy()
    live.iloc[-1, live.columns.get_loc("close")] = float(ltp)
    data_live = compute_signals(live, params)
    last = data_live.iloc[-1]
    ema5 = float(last["ema5"])
    ema13 = float(last["ema13"])
    if pd.isna(ema5) or ema5 == 0:
        return 0.0
    return (ema5 - ema13) / ema5 * 100.0

def _last_diff_6_30_with_ltp(bars: pd.DataFrame, params: TvAnglesParams, ltp: float) -> float:
    """Calculate live diff_6_30 using current LTP"""
    bars = _normalize_index_naive_ist(bars)
    live = bars.copy()
    live.iloc[-1, live.columns.get_loc("close")] = float(ltp)
    data_live = compute_signals(live, params)
    last = data_live.iloc[-1]
    ema6 = float(last["ema6"])
    ema30 = float(last["ema30"])
    if pd.isna(ema6) or ema6 == 0:
        return 0.0
    return (ema6 - ema30) / ema6 * 100.0

def _last_diff_15_30_with_ltp(bars: pd.DataFrame, params: TvAnglesParams, ltp: float) -> float:
    """Calculate live diff_15_30 using current LTP"""
    bars = _normalize_index_naive_ist(bars)
    live = bars.copy()
    live.iloc[-1, live.columns.get_loc("close")] = float(ltp)
    data_live = compute_signals(live, params)
    last = data_live.iloc[-1]
    ema15 = float(last["ema15"])
    ema30 = float(last["ema30"])
    if pd.isna(ema15) or ema15 == 0:
        return 0.0
    return (ema15 - ema30) / ema15 * 100.0

def _last_diff_4_44_with_ltp(bars: pd.DataFrame, params: TvAnglesParams, ltp: float) -> float:
    """Calculate live diff_4_44 using current LTP"""
    bars = _normalize_index_naive_ist(bars)
    live = bars.copy()
    live.iloc[-1, live.columns.get_loc("close")] = float(ltp)
    data_live = compute_signals(live, params)
    last = data_live.iloc[-1]
    ema4 = float(last["ema4"])
    ema44 = float(last["ema44"])
    if pd.isna(ema4) or ema4 == 0:
        return 0.0
    with np.errstate(divide='ignore', invalid='ignore'):
        return (ema4 - ema44) / ema4 * 100.0

def _last_tsi_signal_with_ltp(bars: pd.DataFrame, params: TvAnglesParams, ltp: float) -> float:
    """Calculate live TSI signal using current LTP"""
    bars = _normalize_index_naive_ist(bars)
    live = bars.copy()
    live.iloc[-1, live.columns.get_loc("close")] = float(ltp)
    data_live = compute_signals(live, params)
    last = data_live.iloc[-1]
    tsi_signal = float(last.get("tsi_signal", np.nan))
    if pd.isna(tsi_signal):
        return 0.0
    return tsi_signal

def calculate_tsi_and_signal(close_values, tsi_long=25, tsi_short=13, tsi_siglen=13):
    """
    Calculate TSI and TSI signal from close prices.
    Returns both TSI (raw) and TSI signal (EMA of TSI).
    """
    # Price change (momentum)
    price_change = np.diff(close_values, prepend=close_values[0])
    
    # Absolute price change
    abs_price_change = np.abs(price_change)
    
    # Double EMA smoothing for price change
    pc1 = _ema_pine(price_change, tsi_short)
    pc2 = _ema_pine(pc1, tsi_long)
    
    # Double EMA smoothing for absolute price change
    abs_pc1 = _ema_pine(abs_price_change, tsi_short)
    abs_pc2 = _ema_pine(abs_pc1, tsi_long)
    
    # TSI = (double-smoothed momentum / double-smoothed absolute momentum) * 100
    with np.errstate(divide='ignore', invalid='ignore'):
        tsi = (pc2 / abs_pc2) * 100.0
        tsi = np.nan_to_num(tsi, nan=0.0, posinf=100.0, neginf=-100.0)
        tsi = np.clip(tsi, -100.0, 100.0)
    
    # TSI signal = EMA of TSI
    tsi_signal = _ema_pine(tsi, tsi_siglen)
    
    return tsi, tsi_signal

def _last_bb_width_3m_with_ltp(bars_3m: pd.DataFrame, ltp: float, params: TvAnglesParams = None) -> float:
    """Calculate live 3-minute BB_width using current LTP"""
    bars_3m = _normalize_index_naive_ist(bars_3m)
    live = bars_3m.copy()
    live.iloc[-1, live.columns.get_loc("close")] = float(ltp)
    
    # Calculate indicators with updated LTP
    sig = compute_signals(live[["close","is_confirmed"]].copy(), params)
    close_series = sig["close"]
    
    # Calculate Bollinger Bands
    bb_length = 20
    bb_stddev = 2.0
    bb_basis = close_series.rolling(window=bb_length).mean()
    bb_std = close_series.rolling(window=bb_length).std()
    bb_upper = bb_basis + (bb_stddev * bb_std)
    bb_lower = bb_basis - (bb_stddev * bb_std)
    
    # Calculate BB_width
    with np.errstate(divide='ignore', invalid='ignore'):
        bb_width = bb_upper - bb_lower
        bb_width_pct = (bb_width / bb_basis) * 100.0
        bb_width_pct = bb_width_pct.fillna(0.0)
    
    bb_width_val = float(bb_width_pct.iloc[-1]) if not np.isnan(bb_width_pct.iloc[-1]) else 0.0
    return bb_width_val

def _last_tsi_signal_1m_with_ltp(bars_1m: pd.DataFrame, ltp: float) -> float:
    """Calculate live 1-minute TSI signal using current LTP"""
    bars_1m = _normalize_index_naive_ist(bars_1m)
    live = bars_1m.copy()
    live.iloc[-1, live.columns.get_loc("close")] = float(ltp)
    close_values = live["close"].values
    _, tsi_signal_1m = calculate_tsi_and_signal(close_values, tsi_long=25, tsi_short=13, tsi_siglen=13)
    tsi_signal_1m_val = float(tsi_signal_1m[-1]) if not np.isnan(tsi_signal_1m[-1]) else 0.0
    return tsi_signal_1m_val

# (no 7/14 helper in 15/30 strategy)


def _max_confirmed_diff_since_entry(bars: pd.DataFrame, params: TvAnglesParams, entry_ts: str | None) -> float:
    bars = _normalize_index_naive_ist(bars)
    data = compute_signals(bars, params)

    if entry_ts:
        ts = _to_naive_ist(entry_ts)
        entry_idx = int(data.index.searchsorted(ts))
    else:
        entry_idx = max(0, len(data) - 2)

    if entry_idx >= len(data):
        entry_idx = max(0, len(data) - 2)

    window = data.iloc[entry_idx:]
    if window.empty:
        return 0.0
    diffs = (window["ema10"] - window["ema20"]) / window["ema10"] * 100.0
    return float(np.nanmax(diffs.values))

# --- ADD: TV BUY_EDGE helper (matches backtest) ---
def _compute_tv_edges(bars: pd.DataFrame, params: TvAnglesParams, min_buy_diff: float) -> pd.DataFrame:
    """
    Runs compute_signals on confirmed bars and adds:
      - BUY_RULE (TSI signal > 1.0 with cumulative check - previous 3 bars had at least one TSI < 1)
      - BUY_EDGE (fresh up-cross into the gate)
    """
    bars = _normalize_index_naive_ist(bars)
    df = compute_signals(bars, params).copy()
    
    # Ensure tsi_signal column exists
    if "tsi_signal" not in df.columns:
        df["tsi_signal"] = np.nan
    
    # ENTRY LOGIC: TSI signal > 1.0 with cumulative check
    # 1. TSI signal > 1.0 (current bar must be above 1)
    cond_tsi_signal_above_1_current = (df["tsi_signal"] > 1.0).fillna(False)
    
    # 3-candle cumulative lookback: previous 3 candles had at least ONE with tsi_signal < 1.0
    # This ensures we enter on a FRESH up-cross, not when already deep in a trend
    prev_tsi_signal_below = (df["tsi_signal"] < 1.0).fillna(False).values
    prev_tsi_signal_cumulative = np.zeros_like(prev_tsi_signal_below, dtype=np.bool)
    
    for i in range(2, len(prev_tsi_signal_below)):
        for j in range(3):
            if i - j >= 0:
                prev_tsi_signal_cumulative[i] |= prev_tsi_signal_below[i-j]
    
    prev_tsi_signal_cumulative = pd.Series(prev_tsi_signal_cumulative, index=df.index)
    
    # Combined: current bar TSI > 1 AND at least one of previous 3 bars had TSI < 1 (fresh signal)
    buy_rule = cond_tsi_signal_above_1_current & prev_tsi_signal_cumulative
    
    prev_buy = buy_rule.shift(1).fillna(False)
    
    df["BUY_RULE"] = buy_rule
    # BUY_EDGE: Fresh up-cross into the gate (wasn't in gate before, now is)
    df["BUY_EDGE"] = buy_rule & (~prev_buy)
    
    return df
# --- /ADD ---

# --- EMA 4/44 DIFF + TSI + BB WIDTH STRATEGY ---
def _compute_ce_pe_edges_ema_bb(bars_3m: pd.DataFrame, params: TvAnglesParams) -> pd.DataFrame:
    """
    ============================================================================
    EMA 4/44 DIFF + TSI + BB WIDTH STRATEGY - BUY RULES
    ============================================================================
    
    ENTRY CONDITIONS (ALL must be satisfied):
    
    1. EMA_4_44 diff > 10
       - Current bar's EMA 4/44 difference must be above 10%
       - Calculated as: ((EMA4 - EMA44) / EMA4) * 100.0
    
    2. TSI > -10
       - Current bar's 3-minute TSI must be above -10
       - TSI calculation: Long=50, Short=25, Signal Length=10 (from config)
    
    3. BB_width > 20
       - Current bar's Bollinger Band width must be above 20%
       - BB_width = ((BB_upper - BB_lower) / BB_basis) * 100.0
       - BB parameters: Length=20, StdDev=2.0
    
    BUY_RULE = (Condition 1) AND (Condition 2) AND (Condition 3)
    BUY_EDGE = BUY_RULE AND (previous bar did NOT have BUY_RULE) - Fresh up-cross
    
    Returns DataFrame with BUY_RULE and BUY_EDGE flags on 3-minute bars.
    ============================================================================
    """
    bars_3m = _normalize_index_naive_ist(bars_3m)
    
    # Calculate all indicators using compute_signals
    sig = compute_signals(bars_3m[["close","is_confirmed"]].copy(), params)
    
    # Join OHLC data (only if columns exist in bars_3m)
    extra_cols = [c for c in ["open","high","low","close"] if c not in sig.columns and c in bars_3m.columns]
    if extra_cols:
        df = sig.join(bars_3m[extra_cols], how="left")
    else:
        df = sig.copy()
        # Ensure we have at least close column
        if "close" not in df.columns and "close" in bars_3m.columns:
            df["close"] = bars_3m["close"]
    
    # Get TSI parameters from config (via params or defaults)
    tsi_long = getattr(params, 'tsi_long', 50)
    tsi_short = getattr(params, 'tsi_short', 25)
    tsi_siglen = getattr(params, 'tsi_siglen', 10)
    
    # Calculate TSI for 3-minute bars (if not already in sig)
    if "tsi" not in df.columns or "tsi_signal" not in df.columns:
        close_3m = df["close"].values
        tsi_3m, tsi_signal_3m = calculate_tsi_and_signal(close_3m, tsi_long, tsi_short, tsi_siglen)
        df["tsi"] = tsi_3m
        df["tsi_signal"] = tsi_signal_3m
    
    # Calculate EMA 4/44 diff
    ema4 = df["ema4"].fillna(0.0)
    ema44 = df["ema44"].fillna(0.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        ema_4_44_diff = ((ema4 - ema44) / ema4) * 100.0
        ema_4_44_diff = ema_4_44_diff.fillna(0.0)
    df["ema_4_44_diff"] = ema_4_44_diff
    
    # Calculate Bollinger Bands and BB_width
    bb_length = 20
    bb_stddev = 2.0
    close_series = df["close"]
    
    df["bb_basis"] = close_series.rolling(window=bb_length).mean()
    bb_std = close_series.rolling(window=bb_length).std()
    df["bb_upper"] = df["bb_basis"] + (bb_stddev * bb_std)
    df["bb_lower"] = df["bb_basis"] - (bb_stddev * bb_std)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        bb_width = df["bb_upper"] - df["bb_lower"]
        df["bb_width"] = (bb_width / df["bb_basis"]) * 100.0
        df["bb_width"] = df["bb_width"].fillna(0.0)
    
    # ENTRY CONDITIONS:
    # 1. EMA_4_44 diff > 10 (current bar)
    df["cond_ema_diff_above_10"] = (df["ema_4_44_diff"] > 10.0).fillna(False)
    
    # 1b. Fresh EMA rule: ALL previous N candles (default 3) must have EMA_4_44_diff <= 10
    # This ensures we enter on a FRESH up-cross, not when already deep in a trend
    # Pine Script: f_is_fresh_above checks: current > thr AND ALL previous N closes < thr
    fresh_bars = 3  # Default from Pine Script
    ema_diff_values = df["ema_4_44_diff"].fillna(0.0).values
    ema_fresh = np.zeros_like(ema_diff_values, dtype=np.bool)
    
    for i in range(fresh_bars, len(ema_diff_values)):
        # Current must be > 10
        if ema_diff_values[i] <= 10.0:
            continue
        
        # ALL previous N bars must be <= 10
        all_below = True
        for j in range(1, fresh_bars + 1):
            if i - j >= 0 and ema_diff_values[i - j] > 10.0:
                all_below = False
                break
        
        ema_fresh[i] = all_below
    
    df["cond_prev_3_bars_ema_diff_not_above_10"] = pd.Series(ema_fresh, index=df.index)
    
    # 2. TSI > -10
    df["cond_tsi_above_minus10"] = (df["tsi"] > -10.0).fillna(False)
    
    # 3. BB_width > 20
    df["cond_bb_width_above_20"] = (df["bb_width"] > 20.0).fillna(False)
    
    # BUY_RULE: All entry conditions must be met (including cumulative EMA check)
    df["BUY_RULE"] = (
        df["cond_ema_diff_above_10"].astype(bool) &
        df["cond_prev_3_bars_ema_diff_not_above_10"].astype(bool) &
        df["cond_tsi_above_minus10"].astype(bool) &
        df["cond_bb_width_above_20"].astype(bool)
    )
    
    # BUY_EDGE: Fresh up-cross into the gate (wasn't in gate before, now is)
    prev_buy = df["BUY_RULE"].shift(1).fillna(False)
    df["BUY_EDGE"] = df["BUY_RULE"] & (~prev_buy)
    
    # Store values for logging
    df["tsi_value"] = df["tsi"]
    df["tsi_signal_value"] = df["tsi_signal"]
    
    return df
# --- /EMA 4/44 DIFF + TSI + BB WIDTH STRATEGY ---

# =========================
# Main runner
# =========================
def run(dry: bool, cfg: dict, use_live: bool):
    log = setup_logger(cfg["bot"]["log_dir"])
    api_key = cfg.get("account", {}).get("api_key", "demo")
    access  = cfg.get("account", {}).get("access_token", "demo")
    # Get order slicing configuration
    order_config = cfg.get("orders", {})
    max_order_size = order_config.get("max_order_size", 1800)  # Default to NIFTY freeze limit
    slice_delay_sec = order_config.get("slice_delay_sec", 2.0)
    max_slices = order_config.get("max_slices", 10)
    
    broker = KiteBroker(api_key, access, dry_run=dry or cfg["bot"].get("dry_run", not use_live), 
                       logger=log, max_order_size=max_order_size, slice_delay_sec=slice_delay_sec, 
                       max_slices=max_slices)
    
    # Get order settings from config
    order_config = cfg.get("orders", {})
    autoslice_enabled = order_config.get("autoslice", False)
    manual_slice_enabled = order_config.get("manual_slice", True)
    smart_rate_limit = order_config.get("smart_rate_limit", True)

    kite = None
    if use_live:
        from kiteconnect import KiteConnect
        kite = KiteConnect(api_key=api_key)
        kite.set_access_token(access)

    state = State(cfg["bot"]["state_path"])
    rl = OrderRateLimiter(min_gap_sec=cfg.get("limits", {}).get("min_order_gap_sec", 1.0))

    # Positions can be carried overnight - no auto square-off

    # drop any ghost positions and warm cache (non-fatal)
    _reconcile_state_with_broker(state, kite, use_live, log)
    if use_live and kite is not None:
        try:
            _get_instruments_cached(kite, ttl_sec=900, log=log)
        except Exception:
            pass

    params = TvAnglesParams(
        slopeBars=cfg["tv"].get("slopeBars", 5),
        pctScale=cfg["tv"].get("pctScale", 100.0),
        rsiLen=cfg["tv"].get("rsiLen", 14),
        rsiPtsAt45=cfg["tv"].get("rsiPtsAt45", 1.0),
        buyAngle10=cfg["tv"].get("buyAngle10", 25.0),
        buyAngle20=cfg["tv"].get("buyAngle20", 10.0),
        exitAngle20=cfg["tv"].get("exitAngle20", 10.0),  # not used in exits now
        confirmClose=cfg["tv"].get("confirmClose", True),
        diff_5_13_threshold=cfg["tv"].get("diff_5_13_threshold", 4.0),  # NEW: 5-13 EMA diff threshold
        tsi_long=cfg["tv"].get("tsi_long", 50),
        tsi_short=cfg["tv"].get("tsi_short", 25),
        tsi_siglen=cfg["tv"].get("tsi_siglen", 10),
    )

    # Strategy knobs (mirror backtest)
    buy_gate      = float(cfg.get("tv", {}).get("minBuyDiffPct", 1.75))   # gate for BUY_RULE / BUY_EDGE (reduced from 2.0%)
    ratchet_arm   = float(cfg.get("tv_exit", {}).get("ratchet_arm_pct", 2.0))
    ratchet_unarm = float(cfg.get("tv_exit", {}).get("ratchet_unarmed_exit", 1.75))  # matches entry threshold
    ratchet_armed = float(cfg.get("tv_exit", {}).get("ratchet_armed_exit", 1.75))    # matches entry threshold

    # -------- EXIT-ONLY path if already in a trade (mirror backtest exits) --------
    if state.has_any_position():
        open_sym = state.first_open_symbol()
        log.info(f"Global lock: already in a trade ({open_sym}). Managing EXIT only.")
        pos = state.read().get("positions", {}).get(open_sym)
        if pos:
            if use_live:
                bars = get_bars_3m_live({"instrument_token": pos.get("instrument_token", 0)}, n=400, kite=kite)
            else:
                bars = get_bars_3m_dummy(open_sym, n=400)

            ltp = broker.ltp(open_sym)

            entry_avg = float(pos.get("avg", ltp))

            # ============================================================================
            # EXIT LOGIC: EMA 4/44 Diff + TSI + BB Width Strategy - SELL RULES
            # ============================================================================
            # 
            # EXIT CONDITIONS (checked in priority order, ANY ONE triggers exit IMMEDIATELY):
            # 
            # 1. 10% Profit Target
            #    - Exit IMMEDIATELY when current PnL >= 10.0% (real-time check)
            #    - Uses live LTP, exits as soon as profit target is hit
            #    - Calculated as: (current_price / entry_price - 1.0) * 100.0
            # 
            # 2. BB_width Ratcheting Stop
            #    - Initial exit threshold: BB_width < 20
            #    - If BB_width goes above 30, exit threshold becomes 30 (exit when BB_width < 30)
            #    - If BB_width goes above 40, exit threshold becomes 40 (exit when BB_width < 40)
            #    - Same for 50, 60, 70, 80, 90, 100... (ratcheting)
            #    - Uses live BB_width calculation with current LTP
            #    - This acts as a trailing stop that locks in profits as volatility increases
            # 
            # NOTE: All exits happen in REAL-TIME - no candle confirmation needed!
            # ============================================================================
            
            exit_reason = None
            
            # Calculate current PnL
            current_pnl = (ltp / entry_avg - 1.0) * 100.0
            
            # Get profit target from config (default 10%)
            tp_pct = float(cfg.get("tv_exit", {}).get("profit_take_pct", 10.0))
            
            # Get current 3-minute BB_width for exit decision
            current_bb_width = _last_bb_width_3m_with_ltp(bars, ltp, params)
            
            # Calculate exit threshold based on previous candle's closing BB_width
            # Logic: Get previous confirmed candle's BB_width, round down to nearest 10
            # Example: If previous candle BB_width was 65, exit threshold = 60
            #          If previous candle BB_width was 76, exit threshold = 70
            bars_normalized = _normalize_index_naive_ist(bars)
            confirmed_bars = bars_normalized[bars_normalized.get("is_confirmed", pd.Series([True]*len(bars_normalized))) == True].copy()
            
            prev_bb_width = 20.0  # Default value
            if len(confirmed_bars) >= 2:
                # Get previous confirmed candle's BB_width
                # Calculate BB_width for all confirmed bars
                sig = compute_signals(confirmed_bars[["close","is_confirmed"]].copy(), params)
                close_series = sig["close"]
                
                # Calculate Bollinger Bands
                bb_length = 20
                bb_stddev = 2.0
                bb_basis = close_series.rolling(window=bb_length).mean()
                bb_std = close_series.rolling(window=bb_length).std()
                bb_upper = bb_basis + (bb_stddev * bb_std)
                bb_lower = bb_basis - (bb_stddev * bb_std)
                
                # Calculate BB_width
                with np.errstate(divide='ignore', invalid='ignore'):
                    bb_width = bb_upper - bb_lower
                    bb_width_pct = (bb_width / bb_basis) * 100.0
                    bb_width_pct = bb_width_pct.fillna(0.0)
                
                # Get previous candle's BB_width (second to last confirmed candle)
                prev_bb_width = float(bb_width_pct.iloc[-2]) if len(bb_width_pct) >= 2 else 20.0
            
            # Calculate exit threshold: round down to nearest 10
            # Example: 65 -> 60, 76 -> 70, 55 -> 50
            exit_threshold = max(20.0, np.floor(prev_bb_width / 10.0) * 10.0)
            
            # Exit conditions (checked in priority order):
            # 1. Profit booking at 10%
            if current_pnl >= tp_pct:
                exit_reason = f"profit_booking_{tp_pct}pct (PnL: {current_pnl:.2f}%)"
            # 2. BB_width below threshold (based on previous candle's closing BB_width)
            elif current_bb_width < exit_threshold:
                exit_reason = f"bb_width_below_threshold (BB_width: {current_bb_width:.2f} < {exit_threshold:.2f} [from prev candle: {prev_bb_width:.2f}], PnL: {current_pnl:.2f}%)"

            if exit_reason:
                rl.wait()
                if smart_rate_limit and manual_slice_enabled:
                    # Use efficient slicing with smart rate limiting
                    order_ids = broker.place_market_sliced(open_sym, pos["qty"], "SELL", product="NRML", variety="regular", rate_limiter=rl)
                    order_id = order_ids[0] if order_ids else None
                else:
                    # Use old method with delays
                    order_id = broker.place_market(open_sym, pos["qty"], "SELL", autoslice=autoslice_enabled, 
                                                 rate_limiter=rl, manual_slice=manual_slice_enabled)
                if not order_id:
                    log.error("Exit order failed after retries; keeping position in state.")
                    return
                
                # Get actual execution price for accurate profit calculation
                if use_live and kite is not None:
                    time.sleep(1.0)  # Wait for order to be processed
                    try:
                        orders = kite.orders()
                        actual_exit_price = None
                        for order in orders:
                            if order.get('order_id') == order_id and order.get('status') == 'COMPLETE':
                                actual_exit_price = float(order.get('average_price', ltp))
                                break
                        
                        if actual_exit_price:
                            actual_profit_pct = ((actual_exit_price - entry_avg) / entry_avg) * 100.0
                            log.info(f"EXIT {open_sym} @ {actual_exit_price} | {exit_reason} | Actual profit: {actual_profit_pct:.2f}%")
                        else:
                            log.info(f"EXIT {open_sym} @ {ltp} | {exit_reason}")
                    except Exception as e:
                        log.warning(f"Could not get actual execution price: {e}")
                        log.info(f"EXIT {open_sym} @ {ltp} | {exit_reason}")
                else:
                    log.info(f"EXIT {open_sym} @ {ltp} | {exit_reason}")
                
                # Cooldown after exit:
                # - Profit booking: 6 minutes
                # - BB_width exit: 3 minutes
                cooldown_minutes = 0
                if exit_reason and exit_reason.startswith("profit_booking_"):
                    cooldown_minutes = 6
                elif exit_reason and "bb_width_below_threshold" in exit_reason:
                    cooldown_minutes = 3
                
                if cooldown_minutes > 0:
                    cooldown_until = pd.Timestamp.now(tz=IST_TZ) + pd.Timedelta(minutes=cooldown_minutes)
                    state_data = state.read()
                    state_data["cooldown_until"] = cooldown_until.isoformat()
                    state.write(state_data)
                    log.info(f"COOLDOWN set for {cooldown_minutes} minutes until {cooldown_until.strftime('%H:%M:%S')} - no new entries until then")
                
                state.drop_position(open_sym)
        return

    # -------- Build pool and scan BUY on confirmed 3m close --------
    # Note: We only reach here if there's NO position (exit path returns early above)
    
    # Check cooldown FIRST (before building pool to avoid wasted API calls)
    cooldown_until = state.read().get("cooldown_until")
    if cooldown_until is not None:
        cooldown_until = pd.Timestamp(cooldown_until)
        if pd.Timestamp.now(tz=IST_TZ) < cooldown_until:
            remaining = cooldown_until - pd.Timestamp.now(tz=IST_TZ)
            log.info(f"COOLDOWN active - {remaining.total_seconds()/60:.1f} minutes remaining")
            return  # ⛔ Stop here - don't build pool or scan
        else:
            # Cooldown expired, clear it
            state_data = state.read()
            state_data.pop("cooldown_until", None)
            state.write(state_data)
            log.info("COOLDOWN expired - resuming trading")
    
    # ============================================================================
    # TRADING WINDOW AND INDEX SELECTION
    # ============================================================================
    # Trading window: 9:20 AM onwards (positions can be carried overnight)
    # Index selection:
    #   - Tuesday (weekday 1) → NIFTY
    #   - All other days → SENSEX
    # ============================================================================
    
    now = pd.Timestamp.now(tz=IST_TZ)
    if now.hour < 9 or (now.hour == 9 and now.minute < 20):
        log.info(f"Trading window not open yet (current time: {now.strftime('%H:%M')}, opens at 9:20)")
        return
    
    index_name = which_index_for_today()
    log.info(f"Selected index for today: {index_name} (Mon/Tue=NIFTY, Wed/Thu/Fri=SENSEX)")
    
    # Set price range based on index (hardcoded, not from config)
    if index_name == "NIFTY":
        ltp_min = 70.0
        ltp_max = 170.0
    else:  # SENSEX
        ltp_min = 160.0
        ltp_max = 300.0
    
    log.info(f"Price range for {index_name}: {ltp_min} to {ltp_max}")
    
    if use_live:
        symbols, underlying, expiries = live_option_chain_for_today(index_name, kite=kite, log=log)
    else:
        symbols, underlying, expiries = dummy_option_chain(index_name)

    if not expiries:
        log.warning(f"No expiries found for {index_name}")
        return

    # Get nearest expiry and filter all contracts in price range
    # Try each expiry in order until we find one with contracts
    from selection.picker import nearest_expiry, _to_date
    sorted_expiries = sorted(expiries) if expiries else []
    today = pd.Timestamp.now(tz=IST_TZ).date()
    future_expiries = [e for e in sorted_expiries if _to_date(e) >= today]
    
    if not future_expiries:
        log.info("No future expiries found; aborting.")
        return
    
    tgt_exp = None
    all_in_range = []
    
    # Try each expiry until we find one with contracts in price range
    for expiry in future_expiries:
        expiry_date = _to_date(expiry)
        contracts_on_expiry = [s for s in symbols if _to_date(s.get("expiry")) == expiry_date]
        
        if len(contracts_on_expiry) == 0:
            continue
        
        # Get ALL contracts in price range (for scanning)
        all_in_range = []
        for s in contracts_on_expiry:
            ltp_val = float(s.get("ltp", 0.0))
            if ltp_val == 0.0:
                continue
            if ltp_min <= ltp_val <= ltp_max:
                all_in_range.append(s)
        
        if len(all_in_range) > 0:
            tgt_exp = expiry_date
            break
    
    if not tgt_exp or not all_in_range:
        log.info(f"No contracts in price range {ltp_min}-{ltp_max} for {index_name} on any available expiry; aborting.")
        return
    
    log.info(f"Found {len(all_in_range)} contracts in price range {ltp_min}-{ltp_max} for {index_name} (nearest expiry: {tgt_exp})")
    
    # Sort all contracts by ATM (closest to underlying)
    if underlying is None:
        try:
            underlying = float(pd.Series([s.get("strike", 0.0) for s in all_in_range]).median())
        except Exception:
            underlying = 0.0
    
    log.info(f"Scanning all {len(all_in_range)} contracts in price range {ltp_min}-{ltp_max} for {index_name} (nearest expiry: {tgt_exp})")

    candidates = []
    # Scan ALL contracts in price range - any contract in range is valid for buying
    for s in all_in_range:
        symbol = f'{s["exchange"]}:{s["tradingsymbol"]}'
        
        # Fetch 3-minute bars for TSI strategy
        bars_3m = get_bars_3m_live(s, n=400, kite=kite) if use_live else get_bars_3m_dummy(symbol, n=400)

        # Filter to only confirmed (closed) candles
        # For 3-minute candles, a candle closes at :00, :03, :06, :09, :12, :15, :18, :21, :24, :27, :30, :33, :36, :39, :42, :45, :48, :51, :54, :57
        # IMPORTANT: Only check for entry signals AFTER a candle has fully closed
        # Example: If now is 15:08:09, we're still in the 15:06-15:09 period (candle forming)
        #          We should wait until 15:09:05+ (in the 15:09-15:12 period) to check the 15:09 candle
        now = pd.Timestamp.now(tz=IST_TZ)
        current_minute = now.minute
        current_second = now.second
        
        # Calculate which 3-minute period we're currently in
        # Example: At 11:45:32, current_minute=45, current_period_start=45 (45//3*3=45)
        current_period_start = (current_minute // 3) * 3
        
        # The most recently CLOSED candle is the one that closed at current_period_start
        # Example: At 11:45:32, the candle that closed is 11:42:00 (closed at 11:45:00)
        #          At 11:48:15, the candle that closed is 11:45:00 (closed at 11:48:00)
        
        # We need to ensure:
        # 1. We're past the close time of the candle (current_period_start:00)
        # 2. We're at least 5 seconds into the next period to ensure the candle is fully closed
        # 3. We're in the NEXT candle period (not still in the period where the candle was forming)
        
        if current_minute < current_period_start:
            # This shouldn't happen with integer division, but handle it
            continue
        
        # Check if we're at least 5 seconds past the candle's close time
        if current_minute == current_period_start:
            if current_second < 5:
                # Still too early, candle might not be fully closed
                continue
            # We're at the start of a new period, check the candle that just closed
            candle_to_check_minute = current_period_start - 3
            if candle_to_check_minute < 0:
                candle_to_check_minute += 60
                check_hour = now.hour - 1
            else:
                check_hour = now.hour
        elif current_minute > current_period_start:
            # We're past the start of the current period
            # The candle that closed is at (current_period_start - 3)
            candle_to_check_minute = current_period_start - 3
            if candle_to_check_minute < 0:
                candle_to_check_minute += 60
                check_hour = now.hour - 1
            else:
                check_hour = now.hour
        else:
            # current_minute == current_period_start already handled above
            continue
        
        # Set the last confirmed time to the candle we're checking
        last_confirmed_time = pd.Timestamp(
            year=now.year, month=now.month, day=now.day,
            hour=check_hour, minute=candle_to_check_minute, second=0,
            tz=IST_TZ
        )
        
        # Filter bars to only include confirmed (closed) candles
        # Only use bars that closed before or at the last_confirmed time
        confirmed_bars = bars_3m[bars_3m.index <= last_confirmed_time].copy()
        if len(confirmed_bars) == 0:
            log.info(f"Skip {symbol}: No confirmed candles yet (last confirmed: {last_confirmed_time.strftime('%H:%M:%S')})")
            continue
        
        # Ensure we have at least 2 confirmed bars for BUY_EDGE calculation (needs previous bar)
        if len(confirmed_bars) < 2:
            log.info(f"Skip {symbol}: Need at least 2 confirmed candles for entry signal")
            continue
        
        # Use single timeframe TSI strategy on confirmed bars only
        df = _compute_ce_pe_edges_ema_bb(confirmed_bars, params)
        
        # Check the last few confirmed candles (last 3) for BUY_EDGE signals
        # This ensures we don't miss signals if the bot runs between candle closes
        # We check from most recent backwards, and take the first BUY_EDGE we find
        last = None
        candle_time = None
        for i in range(min(3, len(df))):
            idx = -(i + 1)  # Check from most recent backwards: -1, -2, -3
            candidate = df.iloc[idx]
            if bool(candidate.get("BUY_EDGE", False)):
                last = candidate
                candle_time = candidate.name if hasattr(candidate, 'name') else df.index[idx]
                break
        
        # If no BUY_EDGE found in recent candles, check the latest candle for logging
        if last is None:
            last = df.iloc[-1]
            candle_time = last.name if hasattr(last, 'name') else confirmed_bars.index[-1]
        
        # DEBUG: Log which candle we're checking and its values
        ema_4_44_diff = float(last.get("ema_4_44_diff", np.nan)) if pd.notna(last.get("ema_4_44_diff", np.nan)) else np.nan
        tsi = float(last.get("tsi_value", np.nan)) if pd.notna(last.get("tsi_value", np.nan)) else np.nan
        bb_width = float(last.get("bb_width", np.nan)) if pd.notna(last.get("bb_width", np.nan)) else np.nan
        buy_rule = bool(last.get("BUY_RULE", False))
        buy_edge = bool(last.get("BUY_EDGE", False))
        
        # Log which candle we're checking (INFO level so user can see it)
        log.info(f"Checking {symbol} at candle {candle_time} | EMA_diff={ema_4_44_diff:.2f} TSI={tsi:.2f} BB_width={bb_width:.2f} | BUY_RULE={buy_rule} BUY_EDGE={buy_edge}")

        # ENTRY = fresh-signal up-cross into gate (BUY_EDGE) on confirmed candle
        # BUT: We enter at the OPEN of the NEXT candle, not immediately
        # Example: Signal detected on 14:00:00 candle → Enter at 14:03:00 open
        if bool(last.get("BUY_EDGE", False)):
            # Calculate the next candle's start time (when we should enter)
            signal_candle_time = candle_time
            # Ensure timezone consistency
            if isinstance(signal_candle_time, pd.Timestamp):
                if signal_candle_time.tz is None:
                    signal_candle_time = signal_candle_time.tz_localize(IST_TZ)
                else:
                    signal_candle_time = signal_candle_time.tz_convert(IST_TZ)
            next_candle_start = signal_candle_time + pd.Timedelta(minutes=3)
            
            # CRITICAL: We must be in the NEXT candle period to enter
            # Example: Signal detected on 11:42:00 candle (closed at 11:45:00) → Enter at 11:45:00 candle's open
            #          We must be in the 11:45:00-11:48:00 period to enter (not still in 11:42:00-11:45:00)
            
            # Check if we're past the next candle's start time
            if now < next_candle_start:
                # Too early - signal candle hasn't closed yet or we're before next candle's start
                continue
            
            # Check if we're in the next candle's period (not past it)
            next_candle_period_end = next_candle_start + pd.Timedelta(minutes=3)
            if now >= next_candle_period_end:
                # We're past the next candle's period - signal is stale, skip
                log.debug(f"Skip {symbol}: Signal stale - signal candle {signal_candle_time} closed, but we're past next candle period {next_candle_period_end}")
                continue
            
            # Ensure we're at least 5 seconds into the next candle period to avoid entering too early
            time_since_next_candle_start = (now - next_candle_start).total_seconds()
            if time_since_next_candle_start < 5:
                log.debug(f"Skip {symbol}: Too early in next candle period - wait at least 5 seconds (current: {time_since_next_candle_start:.1f}s)")
                continue
            
            # We're in the next candle's period and at least 5 seconds into it - safe to enter
            # EMA 4/44 Diff + TSI + BB Width strategy
            trigger_condition = "EMA_BB_STRATEGY"
            
            # Get current values for logging
            ema_4_44_diff = float(last.get("ema_4_44_diff", np.nan)) if pd.notna(last.get("ema_4_44_diff", np.nan)) else np.nan
            tsi = float(last.get("tsi_value", np.nan)) if pd.notna(last.get("tsi_value", np.nan)) else np.nan
            bb_width = float(last.get("bb_width", np.nan)) if pd.notna(last.get("bb_width", np.nan)) else np.nan
            
            log.info(f"✅ ENTRY SIGNAL for {symbol}: EMA_4_44_diff={ema_4_44_diff:.2f} (>10) | TSI={tsi:.2f} (>-10) | BB_width={bb_width:.2f} (>20)")
            
            candidates.append({
                "symbol": symbol, 
                "meta": s, 
                "last": last, 
                "trigger_condition": trigger_condition
            })
        else:
            if not bool(last["BUY_RULE"]):
                # Debug: Show why BUY_RULE is False
                ema_diff_above = bool(last.get("cond_ema_diff_above_10", False))
                prev_ema_cumulative = bool(last.get("cond_prev_3_bars_ema_diff_not_above_10", False))
                tsi_above = bool(last.get("cond_tsi_above_minus10", False))
                bb_width_above = bool(last.get("cond_bb_width_above_20", False))
                
                ema_diff_val = float(last.get("ema_4_44_diff", 0.0)) if pd.notna(last.get("ema_4_44_diff", np.nan)) else np.nan
                tsi_val = float(last.get("tsi_value", 0.0)) if pd.notna(last.get("tsi_value", np.nan)) else np.nan
                bb_width_val = float(last.get("bb_width", 0.0)) if pd.notna(last.get("bb_width", np.nan)) else np.nan
                
                missing = []
                if not ema_diff_above:
                    missing.append(f"EMA_4_44_diff_not_above_10 (EMA_4_44_diff={ema_diff_val:.2f})")
                if not prev_ema_cumulative:
                    missing.append(f"prev_3_bars_ema_diff_not_below_10 (all previous 3 bars had EMA_4_44_diff > 10)")
                if not tsi_above:
                    missing.append(f"TSI_not_above_-10 (TSI={tsi_val:.2f})")
                if not bb_width_above:
                    missing.append(f"BB_width_not_above_20 (BB_width={bb_width_val:.2f})")
                
                if missing:
                    log.info(f"Skip {symbol}: BUY_RULE not satisfied - Missing {', '.join(missing)}")
                else:
                    log.info(f"Skip {symbol}: BUY_RULE not satisfied on last confirmed bar.")
            else:
                log.info(f"Skip {symbol}: not a fresh up-cross (already inside gate, waiting for gate to open).")

    if not candidates:
        log.info("No BUY on latest confirmed 3m bar for CE/PE pool.")
        return

    # -------- Pick, size, and BUY --------
    def choose_tiebreak(cands, mode: str):
        if not cands: return None
        if len(cands) == 1: return cands[0]
        if mode == "STRONGER_ANG20": return max(cands, key=lambda c: c["last"]["ang20"])
        if mode == "HIGHER_RSIANG":  return max(cands, key=lambda c: c["last"]["rsiAng"])
        if mode == "HIGHER_DIFF":    return max(cands, key=lambda c: c["last_diff"])
        return cands[0]

    pick = choose_tiebreak(candidates, cfg["trade"].get("tiebreak", "FIRST"))
    symbol = pick["symbol"]
    ltp    = broker.ltp(symbol)
    lot_sz = int(pick["meta"].get("lot_size", 50))
    budget = float(cfg["capital"].get("max_deploy", 70000))
    slip   = float(cfg["capital"].get("slippage_pct", 0.10))

    lots = affordable_lots(budget, ltp, lot_sz, slippage_pct=slip)
    qty  = lots * lot_sz
    if qty <= 0:
        log.info(f"Cannot size within budget <= Rs{budget:.0f} at LTP≈{ltp}.")
        return

    rl.wait()
    # Get slicing configuration
    manual_slice_enabled = order_config.get("manual_slice", True)
    smart_rate_limit = order_config.get("smart_rate_limit", True)
    
    if smart_rate_limit and manual_slice_enabled:
        # Use efficient slicing with smart rate limiting
        order_ids = broker.place_market_sliced(symbol, qty, "BUY", product="NRML", variety="regular", rate_limiter=rl)
        order_id = order_ids[0] if order_ids else None  # Use first order ID for compatibility
    else:
        # Use old method with delays
        order_id = broker.place_market(symbol, qty, "BUY", autoslice=autoslice_enabled, 
                                     rate_limiter=rl, manual_slice=manual_slice_enabled)
    if not order_id:
        log.warning("Order placement failed after retries (503/ratelimit/etc). Skipping this cycle.")
        return

    entry_ts = pd.Timestamp.now(tz=IST_TZ).isoformat()  # tz-aware in IST
    
    # Get entry TSI value for logging
    entry_tsi = float(pick["last"].get("tsi_value", np.nan)) if pd.notna(pick["last"].get("tsi_value", np.nan)) else np.nan

    pos = Position(
        symbol, qty, "LONG", avg=ltp, sl=0.0, target=0.0,
        trail_at=0.0, trail_by=0.0, entry_ts=entry_ts
    ).to_dict()
    pos["instrument_token"] = int(pick["meta"].get("instrument_token", 0))
    pos["trigger_condition"] = pick.get("trigger_condition", "EMA_BB_STRATEGY")
    pos["max_bb_width_reached"] = 20.0  # Track maximum BB_width reached during trade (initial threshold)

    os.makedirs("logs", exist_ok=True)
    trigger_condition = pick.get("trigger_condition", "EMA_BB_STRATEGY")
    ema_4_44_diff = float(pick["last"].get("ema_4_44_diff", np.nan)) if pd.notna(pick["last"].get("ema_4_44_diff", np.nan)) else np.nan
    tsi = float(pick["last"].get("tsi_value", np.nan)) if pd.notna(pick["last"].get("tsi_value", np.nan)) else np.nan
    bb_width = float(pick["last"].get("bb_width", np.nan)) if pd.notna(pick["last"].get("bb_width", np.nan)) else np.nan
    log.info(f"Opened LONG {symbol} @ {ltp} | qty={qty} (~Rs{ltp*qty*(1+slip/100.0):,.0f}) | EMA_4_44_diff: {ema_4_44_diff:.2f} (>10) | TSI: {tsi:.2f} (>-10) | BB_width: {bb_width:.2f} (>20) [trigger: {trigger_condition}]")

    # verify the order exists on broker; if not, rollback local state
    if use_live and kite is not None:
        time.sleep(0.7)
        live_qty = _live_net_qty_for_symbol(kite, symbol)
        if live_qty == 0:
            state.drop_position(symbol)
            log.info(f"Order verification failed for {symbol}; rolled back state.")
            return

    state.upsert_position(symbol, pos)
    log.info(f"DEBUG: Position saved for {symbol}. State positions: {state.read().get('positions', {})}")
    
    # Verify position was actually saved
    if not state.has_any_position():
        log.error(f"CRITICAL: Position not detected after saving! State: {state.read()}")
        return

# =========================
# Entrypoint with flags
# =========================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="simulate orders even in --live mode")
    ap.add_argument("--live", action="store_true", help="use KiteConnect live providers")
    ap.add_argument("--interval-sec", type=int, default=12, help="poll every N seconds")
    args = ap.parse_args()

    cfg = toml.load("config.toml") if os.path.exists("config.toml") else {
        "bot": {"log_dir": "logs", "state_path": "state.json", "dry_run": True},
        "tv": {
            "slopeBars": 5, "pctScale": 100.0, "rsiLen": 14, "rsiPtsAt45": 1.0,
            "buyAngle10": 25.0, "buyAngle20": 10.0, "buyAngleRSI": 45.0,
            "exitAngle20": 10.0, "confirmClose": True,
            "minBuyDiffPct": 2.0
        },
        "tv_exit": {
            "profit_take_pct": 6.0,
            "ratchet_arm_pct": 2.0,
            "ratchet_unarmed_exit": 1.0,
            "ratchet_armed_exit": 2.0
        },
        "capital": {"total": 100000, "max_deploy": 14000, "slippage_pct": 0.10},
        "trade": {"scan_both": True, "tiebreak": "FIRST", "pool_strikes": 5},
        "limits": {"min_order_gap_sec": 1.0, "square_off_enable": True, "square_off_time": "15:20", "position_check_interval_sec": 2}
    }

    # Initialize State to check for positions for dynamic interval
    state = State(cfg["bot"]["state_path"])
    log_main = setup_logger(cfg["bot"]["log_dir"])
    
    while True:
        # Check if it's past 2:30 PM (14:30) - square off and stop
        now = pd.Timestamp.now(tz=IST_TZ)
        if now.hour >= 14 and (now.hour > 14 or now.minute >= 30):
            if state.has_any_position():
                log_main.info("AUTO SQUARE-OFF: 2:30 PM reached, closing all positions and stopping program")
                # Initialize broker for square-off (same pattern as in run function)
                api_key = cfg.get("account", {}).get("api_key", "demo")
                access = cfg.get("account", {}).get("access_token", "demo")
                order_config = cfg.get("orders", {})
                max_order_size = order_config.get("max_order_size", 1800)
                slice_delay_sec = order_config.get("slice_delay_sec", 2.0)
                max_slices = order_config.get("max_slices", 10)
                
                broker = KiteBroker(api_key, access, dry_run=args.dry_run or cfg["bot"].get("dry_run", not args.live), 
                                   logger=log_main, max_order_size=max_order_size, slice_delay_sec=slice_delay_sec, 
                                   max_slices=max_slices)
                
                kite = None
                if args.live:
                    from kiteconnect import KiteConnect
                    kite = KiteConnect(api_key=api_key)
                    kite.set_access_token(access)
                
                # Square off all positions
                while state.has_any_position():
                    open_sym = state.first_open_symbol()
                    if open_sym:
                        pos = state.read().get("positions", {}).get(open_sym)
                        if pos:
                            log_main.info(f"AUTO SQUARE-OFF: Closing {open_sym} (qty: {pos.get('qty', 0)})")
                            try:
                                order_id = broker.place_market(open_sym, pos["qty"], "SELL", autoslice=True)
                                if order_id:
                                    state.drop_position(open_sym)
                                    log_main.info(f"AUTO SQUARE-OFF: {open_sym} closed successfully")
                                else:
                                    log_main.error(f"AUTO SQUARE-OFF: Failed to close {open_sym}, removing from state")
                                    state.drop_position(open_sym)  # Remove from state even if order failed
                                time.sleep(1)  # Small delay between orders
                            except Exception as e:
                                log_main.error(f"AUTO SQUARE-OFF: Error closing {open_sym}: {e}")
                                # Still remove from state to avoid infinite loop
                                state.drop_position(open_sym)
            log_main.info("Program stopped at 2:30 PM")
            break
        
        run(args.dry_run, cfg, use_live=args.live)
        try:
            # Dynamic interval: faster when in position, normal when scanning
            if state.has_any_position():
                # When in position, use faster interval (default 2 seconds) to catch quick exit signals
                position_interval = float(cfg.get("limits", {}).get("position_check_interval_sec", 5))
                log_main.debug(f"In position - using {position_interval}s interval for faster exit monitoring")
                time.sleep(position_interval)
            else:
                # When scanning, use the specified interval (default 15 seconds)
                time.sleep(args.interval_sec)
        except KeyboardInterrupt:
            break
