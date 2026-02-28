# strategies/tv_angles_strategy.py
from dataclasses import dataclass
import numpy as np
import pandas as pd
import math

@dataclass
class TvAnglesParams:
    slopeBars: int = 5
    pctScale: float = 100.0       # 1%/bar ≈ 45°
    rsiLen: int = 14
    rsiPtsAt45: float = 1.0       # RSI pts/bar ≈ 45°
    buyAngle10: float = 25.0
    buyAngle20: float = 10.0
    buyAngleRSI: float = 45.0
    exitAngle20: float = 10.0
    confirmClose: bool = True
    minBuyDiffPct: float = 2.0    # << NEW: your diff% floor for entries
    diff_5_13_threshold: float = 4.0  # << NEW: 5-13 EMA diff threshold for entries
    tsi_long: int = 50            # TSI Long period (default: 50)
    tsi_short: int = 25           # TSI Short period (default: 25)
    tsi_siglen: int = 10          # TSI Signal length (default: 10)

# --- Pine-exact helpers ---

def _ema_pine(x: np.ndarray, length: int) -> np.ndarray:
    """Pine's ta.ema: EMA with alpha=2/(len+1), seeded with first valid value."""
    alpha = 2.0 / (length + 1.0)
    out = np.empty_like(x, dtype=float)
    out[:] = np.nan
    # seed at first non-nan
    idx = np.flatnonzero(~np.isnan(x))
    if len(idx) == 0:
        return out
    i0 = idx[0]
    out[i0] = x[i0]
    for i in range(i0 + 1, len(x)):
        if np.isnan(x[i]):
            out[i] = out[i-1]
        else:
            out[i] = out[i-1] + alpha * (x[i] - out[i-1])
    return out

def _rsi_pine(close: np.ndarray, length: int) -> np.ndarray:
    """Pine's ta.rsi: wilders (RMA) of gains/losses."""
    # price change
    diff = np.diff(close, prepend=np.nan)
    up = np.where(diff > 0, diff, 0.0)
    dn = np.where(diff < 0, -diff, 0.0)

    def _rma(x: np.ndarray, length: int) -> np.ndarray:
        alpha = 1.0 / length  # Wilder smoothing
        out = np.empty_like(x, dtype=float)
        out[:] = np.nan
        idx = np.flatnonzero(~np.isnan(x))
        if len(idx) == 0: return out
        i0 = idx[0]
        # seed with SMA of first 'length' samples from i0
        j0 = max(i0, 0)
        # find first window with enough points
        k = j0 + length - 1
        if k >= len(x):
            return out
        first = np.nanmean(x[j0:k+1])
        out[k] = first
        for i in range(k + 1, len(x)):
            out[i] = out[i-1] + alpha * (x[i] - out[i-1])
        return out

    avg_up = _rma(up, length)
    avg_dn = _rma(dn, length)
    # Suppress divide by zero warnings - we handle these cases with np.where
    with np.errstate(divide='ignore', invalid='ignore'):
        rs = np.where((avg_dn == 0) | np.isnan(avg_dn), np.nan, avg_up / avg_dn)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi

def _atr_pine(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int) -> np.ndarray:
    """Pine's ta.atr: ATR using RMA (Wilder's smoothing)."""
    # True Range calculation
    prev_close = np.roll(close, 1)
    prev_close[0] = np.nan
    
    tr1 = high - low
    tr2 = np.abs(high - prev_close)
    tr3 = np.abs(low - prev_close)
    
    true_range = np.maximum(tr1, np.maximum(tr2, tr3))
    
    # RMA of True Range
    def _rma(x: np.ndarray, length: int) -> np.ndarray:
        alpha = 1.0 / length  # Wilder smoothing
        out = np.empty_like(x, dtype=float)
        out[:] = np.nan
        idx = np.flatnonzero(~np.isnan(x))
        if len(idx) == 0: return out
        i0 = idx[0]
        # seed with SMA of first 'length' samples from i0
        j0 = max(i0, 0)
        k = j0 + length - 1
        if k >= len(x):
            return out
        first = np.nanmean(x[j0:k+1])
        out[k] = first
        for i in range(k + 1, len(x)):
            out[i] = out[i-1] + alpha * (x[i] - out[i-1])
        return out
    
    return _rma(true_range, length)

def _angle_from_ratio(ratio_per_bar: np.ndarray) -> np.ndarray:
    # angleDeg = atan(ratio_per_bar * pctScale) * 180/pi
    return np.degrees(np.arctan(ratio_per_bar))

def _stoch_rsi_pine(rsi: np.ndarray, k_period: int = 14, d_period: int = 3) -> tuple:
    """Pine's stoch_rsi: Stochastic RSI calculation."""
    # Find highest and lowest RSI over k_period
    highest_rsi = np.full_like(rsi, np.nan)
    lowest_rsi = np.full_like(rsi, np.nan)
    
    for i in range(k_period - 1, len(rsi)):
        window = rsi[i - k_period + 1:i + 1]
        valid_window = window[~np.isnan(window)]
        if len(valid_window) > 0:
            highest_rsi[i] = np.max(valid_window)
            lowest_rsi[i] = np.min(valid_window)
    
    # Calculate %K
    with np.errstate(divide='ignore', invalid='ignore'):
        stoch_k = 100.0 * (rsi - lowest_rsi) / (highest_rsi - lowest_rsi)
        stoch_k = np.clip(stoch_k, 0, 100)  # Clamp between 0 and 100
    
    # Calculate %D (SMA of %K)
    stoch_d = np.full_like(stoch_k, np.nan)
    for i in range(d_period - 1, len(stoch_k)):
        window = stoch_k[i - d_period + 1:i + 1]
        valid_window = window[~np.isnan(window)]
        if len(valid_window) > 0:
            stoch_d[i] = np.mean(valid_window)
    
    return stoch_k, stoch_d

def compute_signals(df: pd.DataFrame, p: TvAnglesParams) -> pd.DataFrame:
    """
    df: columns = close, is_confirmed (bool)
    Returns columns: ema10, ema20, ema200, ang10, ang20, rsi, rsiAng, BUY, SELL
    """
    out = pd.DataFrame(index=df.index.copy())
    close = df["close"].astype(float).to_numpy()

    ema2 = _ema_pine(close, 2)
    ema3 = _ema_pine(close, 3)
    ema4 = _ema_pine(close, 4)
    ema5 = _ema_pine(close, 5)
    ema6 = _ema_pine(close, 6)
    ema7 = _ema_pine(close, 7)
    ema8 = _ema_pine(close, 8)
    ema9 = _ema_pine(close, 9)
    ema10 = _ema_pine(close, 10)
    ema12 = _ema_pine(close, 12)
    ema13 = _ema_pine(close, 13)
    ema15 = _ema_pine(close, 15)
    ema17 = _ema_pine(close, 17)
    ema20 = _ema_pine(close, 20)
    ema19 = _ema_pine(close, 19)
    ema21 = _ema_pine(close, 21)
    ema25 = _ema_pine(close, 25)
    ema30 = _ema_pine(close, 30)
    ema44 = _ema_pine(close, 44)
    ema50 = _ema_pine(close, 50)
    ema163 = _ema_pine(close, 163)
    ema200 = _ema_pine(close, 200)
    
    # ATR calculation (14-period default)
    high = df["high"].astype(float).to_numpy() if "high" in df.columns else close
    low = df["low"].astype(float).to_numpy() if "low" in df.columns else close
    atr = _atr_pine(high, low, close, 14)
    rsi = _rsi_pine(close, p.rsiLen)
    
    # Stochastic RSI calculation
    stoch_rsi_k, stoch_rsi_d = _stoch_rsi_pine(rsi, k_period=14, d_period=3)

    # True Strength Index (TSI) calculation
    # Use parameters from TvAnglesParams
    tsi_long = p.tsi_long
    tsi_short = p.tsi_short
    tsi_siglen = p.tsi_siglen
    
    # Price change (momentum) - uses previous bar's close (can be from previous day)
    # This matches TradingView ta.change(close) behavior: first bar = NaN, then close[i] - close[i-1]
    # Since we fetch multiple days of data, the first bar of current day will use previous day's last close
    close_series = pd.Series(close, index=df.index)
    price_change_series = close_series.diff()  # First value = NaN, then close[i] - close[i-1]
    price_change = price_change_series.values
    
    # Absolute price change
    abs_price_change = np.abs(price_change)
    
    # Double EMA smoothing for price change
    pc1 = _ema_pine(price_change, tsi_short)  # First smoothing
    pc2 = _ema_pine(pc1, tsi_long)  # Second smoothing
    
    # Double EMA smoothing for absolute price change
    abs_pc1 = _ema_pine(abs_price_change, tsi_short)  # First smoothing
    abs_pc2 = _ema_pine(abs_pc1, tsi_long)  # Second smoothing
    
    # TSI = (double-smoothed momentum / double-smoothed absolute momentum) * 100
    with np.errstate(divide='ignore', invalid='ignore'):
        tsi = (pc2 / abs_pc2) * 100.0
        tsi = np.nan_to_num(tsi, nan=0.0, posinf=100.0, neginf=-100.0)
        tsi = np.clip(tsi, -100.0, 100.0)  # Clamp between -100 and 100
    
    # Signal line = EMA of TSI
    tsi_signal = _ema_pine(tsi, tsi_siglen)
    
    # TSI crossover detection and difference
    tsi_above_signal = tsi > tsi_signal
    # Cross above: TSI crosses above signal (was below, now above)
    tsi_prev_above = np.roll(tsi_above_signal, 1)
    tsi_prev_above[0] = False  # First value has no previous
    tsi_cross_above = tsi_above_signal & (~tsi_prev_above)
    # Cross below: TSI crosses below signal (was above, now below)
    tsi_cross_below = (~tsi_above_signal) & tsi_prev_above
    
    # TSI difference (TSI - Signal) - this is what you want!
    tsi_diff = tsi - tsi_signal

    # slope Δ over p.slopeBars bars
    sb = int(p.slopeBars)
    ema10_prev = np.roll(ema10, sb)
    ema20_prev = np.roll(ema20, sb)
    rsi_prev   = np.roll(rsi,   sb)

    # percent-per-bar and points-per-bar
    # pctPerBar = (ema - ema[sb]) / ema[sb] / sb
    # rsiPtsPerBar = (rsi - rsi[sb]) / sb
    with np.errstate(divide='ignore', invalid='ignore'):
        ema10_ch = ema10 - ema10_prev
        ema20_ch = ema20 - ema20_prev
        pct10_per_bar = (ema10_ch / ema10_prev) / sb
        pct20_per_bar = (ema20_ch / ema20_prev) / sb
        rsi_pts_per_bar = (rsi - rsi_prev) / sb

    # angles
    ang10 = _angle_from_ratio(pct10_per_bar * p.pctScale)
    ang20 = _angle_from_ratio(pct20_per_bar * p.pctScale)
    rsiAng = _angle_from_ratio(rsi_pts_per_bar / p.rsiPtsAt45)

    # >>> ADD THIS: EMA diffs% (as % of faster EMA)
    with np.errstate(divide='ignore', invalid='ignore'):
        diff_pct = 100.0 * (ema10 - ema20) / ema10
        diff_20_50 = 100.0 * (ema20 - ema50) / ema20
        diff_50_200 = 100.0 * (ema50 - ema200) / ema50
        # Additional EMA diffs for analysis
        diff_5_13 = 100.0 * (ema5 - ema13) / ema5
        diff_8_21 = 100.0 * (ema8 - ema21) / ema8
        diff_3_10 = 100.0 * (ema3 - ema10) / ema3
    # <<<

    prev_diff_less = diff_pct < p.minBuyDiffPct
    prev_diff_cumulative = np.zeros_like(prev_diff_less, dtype=np.bool)

    # 0 0 0 1 0 0 0 0 
    # 0 0 0 0 1 1 1 0
    for i in range(3,len(prev_diff_less)):
        for j in range(3):
            prev_diff_cumulative[i] |= prev_diff_less[i-j]
    

    # BUY/SELL conditions - multiple buy conditions (whichever triggers first)
    # 1. EMA angles: ema10 angle > 25, ema20 angle > 10
    # 2. Fresh lookback: 4 candles only
    # 3. diff_pct (10/20 EMA) > 1.75
    # 4. diff_5_9 (5/9 EMA) > 1.0
    diff_5_9 = (ema5 - ema9) / ema5 * 100.0
    
    # Two buy conditions - whichever triggers first
    # Condition 1: 6/30 EMA strategy (current)
    diff_6_30 = (ema6 - ema30) / ema6 * 100.0
    ema_6_30_entry_threshold = 1.0  # 6/30 EMA diff > 1.0%
    
    # Fresh lookback for 6/30 EMA: was below 1.0% in last 3 candles
    prev_diff_6_30_less = diff_6_30 < ema_6_30_entry_threshold
    prev_diff_6_30_cumulative = np.zeros_like(prev_diff_6_30_less, dtype=np.bool)
    for i in range(2, len(prev_diff_6_30_less)):
        for j in range(3):
            prev_diff_6_30_cumulative[i] |= prev_diff_6_30_less[i-j]
    
    cond_buy_1 = (
        (diff_6_30 > ema_6_30_entry_threshold) &  # 6/30 EMA diff > 1.0%
        prev_diff_6_30_cumulative                   # Fresh lookback
    )
    
    # Condition 2: 19/25 EMA strategy (new)
    diff_19_25 = (ema19 - ema25) / ema19 * 100.0
    ema_19_25_entry_threshold = 0.8  # 19/25 EMA diff > 0.8%
    
    # Fresh lookback for 19/25 EMA: was below 0.8% in last 3 candles
    prev_diff_19_25_less = diff_19_25 < ema_19_25_entry_threshold
    prev_diff_19_25_cumulative = np.zeros_like(prev_diff_19_25_less, dtype=np.bool)
    for i in range(2, len(prev_diff_19_25_less)):
        for j in range(3):
            prev_diff_19_25_cumulative[i] |= prev_diff_19_25_less[i-j]
    
    cond_buy_2 = (
        (diff_19_25 > ema_19_25_entry_threshold) &  # 19/25 EMA diff > 0.8%
        prev_diff_19_25_cumulative                   # Fresh lookback
    )
    
    # Combined: Either condition can trigger entry
    cond_buy = cond_buy_1 | cond_buy_2

    # For SELL we only expose the angle20 exit trigger (you also use ratchet/TP elsewhere)
    cond_sell = (ang20 < p.exitAngle20)

    out["close"]  = df["close"].astype(float)   # <-- pass-through
    out["ema2"] = ema2
    out["ema3"] = ema3
    out["ema4"] = ema4
    out["ema5"] = ema5
    out["ema6"] = ema6
    out["ema7"] = ema7
    out["ema8"] = ema8
    out["ema9"] = ema9
    out["ema10"] = ema10
    out["ema12"] = ema12
    out["ema13"] = ema13
    out["ema15"] = ema15
    out["ema17"] = ema17
    out["ema20"] = ema20
    out["ema19"] = ema19
    out["ema21"] = ema21
    out["ema25"] = ema25
    out["ema30"] = ema30
    out["ema44"] = ema44
    out["ema50"] = ema50
    out["ema163"] = ema163
    out["ema200"] = ema200
    out["atr"] = atr
    out["ang10"] = ang10
    out["ang20"] = ang20
    out["rsi"] = rsi
    out["stoch_rsi_k"] = stoch_rsi_k
    out["stoch_rsi_d"] = stoch_rsi_d
    out["rsiAng"] = rsiAng
    # True Strength Index (TSI)
    out["tsi"] = tsi
    out["tsi_signal"] = tsi_signal
    out["tsi_diff"] = tsi_diff  # TSI - Signal (the difference you want!)
    out["tsi_cross_above"] = tsi_cross_above
    out["tsi_cross_below"] = tsi_cross_below
    out["diff_pct"] = diff_pct
    out["diff_20_50"] = diff_20_50
    out["diff_50_200"] = diff_50_200
    out["diff_5_13"] = diff_5_13
    out["diff_5_15"] = (ema5 - ema15) / ema5 * 100.0  # 5/15 EMA diff
    out["diff_8_21"] = diff_8_21
    out["diff_3_10"] = diff_3_10
    out["diff_2_9"] = (ema2 - ema9) / ema2 * 100.0  # 2/9 EMA diff
    out["diff_5_9"] = diff_5_9  # Key diff for new logic
    out["diff_7_30"] = (ema7 - ema30) / ema7 * 100.0  # 7/30 EMA diff
    out["prev_diff_cumulative"] = prev_diff_cumulative
    out["diff_6_30"] = diff_6_30
    out["diff_19_25"] = diff_19_25
    out["BUY_COND_1"] = cond_buy_1  # 6/30 EMA strategy
    out["BUY_COND_2"] = cond_buy_2  # 19/25 EMA strategy
    out["BUY"] = cond_buy & (df["is_confirmed"] if p.confirmClose else True)
    out["SELL"] = cond_sell & (df["is_confirmed"] if p.confirmClose else True)

    # Useful debug columns so we can compare with TradingView
    out["ema10_prev_sb"] = ema10_prev
    out["ema20_prev_sb"] = ema20_prev
    out["rsi_prev_sb"]   = rsi_prev
    out["pct10_per_bar"] = pct10_per_bar
    out["pct20_per_bar"] = pct20_per_bar
    out["rsi_pts_per_bar"] = rsi_pts_per_bar
    return out

def next_signal_stateful(df: pd.DataFrame,
                         pos: dict,
                         p: TvAnglesParams,
                         profit_take_pct: float = 10.0):
    """
    Decide exit using ONLY:
      - +profit_take_pct TP from entry
      - diff_pct ratchet:
          * if diff_pct has ever reached >= 2.0 since entry -> exit when diff_pct < 2.0
          * else (never reached 2.0) -> exit when diff_pct < 1.0
    Returns:
      dict like {"side": "EXIT", "reason": "...", "pos_update": {...}} or {"side": None, "pos_update": {...}}
    """
    sig = compute_signals(df, p).iloc[-1]
    cur_price = float(sig["close"])
    cur_diff  = float(sig["diff_pct"])

    # pull entry price
    entry_px = pos.get("avg") or pos.get("entry_price")
    if entry_px is None:
        # cannot make TP decision; still maintain ratchet state
        entry_px = cur_price

    # --- update ratchet tracking in pos ---
    # max diff seen since entry
    max_diff_since = pos.get("max_diff_since")
    if max_diff_since is None:
        max_diff_since = cur_diff
    else:
        max_diff_since = max(max_diff_since, cur_diff)

    # whether we've ever crossed 2%
    armed_2pct = pos.get("armed_2pct", False) or (max_diff_since >= 2.0)

    # default response with updated state (so caller can persist it)
    res = {"side": None, "reason": None,
           "pos_update": {"max_diff_since": max_diff_since, "armed_2pct": armed_2pct}}

    # ---- RULE A: Take Profit (+profit_take_pct%) ----
    if cur_price >= entry_px * (1.0 + profit_take_pct / 100.0):
        res.update({"side": "EXIT",
                    "reason": f"TP +{profit_take_pct:.0f}%",
                    })
        return res

    # ---- RULE B: diff% ratchet ----
    if armed_2pct:
        # once >=2% at any time, exit if drops below 2
        if cur_diff < 2.0:
            res.update({"side": "EXIT",
                        "reason": "diff_pct fell below 2% after being >= 2%"})
            return res
    else:
        # never reached 2%: stay until it drops below 1%
        if cur_diff < 1.0:
            res.update({"side": "EXIT",
                        "reason": "diff_pct < 1% (never armed at 2%)"})
            return res

    return res

