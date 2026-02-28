# backtest_pivot_trend.py - Pivot Trend Strategy Backtest
# Strategy: Buy on buy signal + retrace to 10 EMA, hold until sell signal or 10% profit
import argparse, os, toml, pandas as pd, numpy as np
from strategies.tv_angles_strategy import _ema_pine, _atr_pine
from core.utils import setup_logger

# ===================== Providers =====================

def dummy_bars_5m(n=840):
    """Synthetic 5m candles for quick sanity runs."""
    idx = pd.date_range(end=pd.Timestamp.now(), periods=n, freq="5min")
    base = 160.0
    close = base + np.cumsum(np.random.randn(n)) * 0.8
    high  = close * (1 + 0.003)
    low   = close * (1 - 0.003)
    open_ = pd.Series(close).shift(1).fillna(close[0]).values
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)
    df["is_confirmed"] = True
    return df

def live_bars_5m_by_token(kite, instrument_token: int, days: int = 3):
    """
    Pull ~N market days of 5m candles (with extra buffer so indicators stabilize).
    Kite API has 100-day limit, so we'll fetch maximum available data.
    Note: Using 5-minute interval.
    """
    # Kite API limit is 100 days, so cap at 90 days to be safe
    max_days = min(days, 90)
    
    to_dt = pd.Timestamp.now(tz="Asia/Kolkata").to_pydatetime()
    from_dt = (pd.Timestamp.now(tz="Asia/Kolkata") - pd.Timedelta(days=max_days)).to_pydatetime()

    print(f"Fetching 5-minute data from {from_dt.strftime('%Y-%m-%d')} to {to_dt.strftime('%Y-%m-%d')} (max {max_days} days)")
    print("Note: Using 5-minute interval")

    try:
        candles = kite.historical_data(
            instrument_token=instrument_token,
            from_date=from_dt,
            to_date=to_dt,
            interval="5minute",
            continuous=False,
            oi=True,  # Enable OI data
        )
    except Exception as e:
        if "interval exceeds max limit" in str(e):
            # Try with 30 days if 90 days fails
            print("90 days failed, trying 30 days...")
            from_dt = (pd.Timestamp.now(tz="Asia/Kolkata") - pd.Timedelta(days=30)).to_pydatetime()
            candles = kite.historical_data(
                instrument_token=instrument_token,
                from_date=from_dt,
                to_date=to_dt,
                interval="5minute",
                continuous=False,
                oi=True,  # Enable OI data
            )
        else:
            raise e
    
    df = pd.DataFrame(candles)
    if df.empty:
        raise RuntimeError("No historical data returned for token.")
    
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    
    # Debug: Print available columns
    print(f"Available columns: {list(df.columns)}")
    
    # Process OHLC and Volume data
    for c in ("open","high","low","close","volume"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    
    # Process OI data if available
    if "oi" in df.columns:
        df["oi"] = pd.to_numeric(df["oi"], errors="coerce")
        # Calculate OI change
        df["oi_change"] = df["oi"].diff()
        df["oi_change_pct"] = (df["oi_change"] / df["oi"].shift(1)) * 100.0
        print("✅ OI data processed")
    else:
        print("⚠️ OI data not available in historical data")
        # Create dummy OI columns
        df["oi"] = 0
        df["oi_change"] = 0
        df["oi_change_pct"] = 0
    
    df = df.dropna(subset=["close"])
    df["is_confirmed"] = True
    
    print(f"Retrieved {len(df)} candles from {df.index.min()} to {df.index.max()}")
    return df

def resolve_token_from_symbol(kite, exch_colon_symbol: str) -> int:
    """
    exch_colon_symbol like "NFO:NIFTY25O0725000PE".
    """
    if ":" not in exch_colon_symbol:
        raise ValueError('Use format EXCHANGE:TRADINGSYMBOL e.g. NFO:NIFTY25O0725000PE')
    exch, tsym = exch_colon_symbol.split(":", 1)
    instruments = kite.instruments()
    for r in instruments:
        if r.get("exchange")==exch and r.get("tradingsymbol")==tsym:
            return int(r["instrument_token"])
    raise ValueError(f"Could not resolve instrument_token for {exch_colon_symbol}")

# ===================== Pivot Trend Indicator =====================

def calculate_pivot_high_low(high: np.ndarray, low: np.ndarray, left_bars: int, right_bars: int, atr: np.ndarray, offset: float):
    """
    Calculate pivot highs and lows with ATR offset.
    
    Parameters:
    high: Array of high prices
    low: Array of low prices
    left_bars: Number of bars to the left
    right_bars: Number of bars to the right
    atr: ATR values
    offset: ATR offset multiplier
    
    Returns:
    pivot_high: Array of pivot high values (NaN where not a pivot)
    pivot_low: Array of pivot low values (NaN where not a pivot)
    """
    n = len(high)
    pivot_high = np.full(n, np.nan)
    pivot_low = np.full(n, np.nan)
    
    # Adjust high/low with ATR offset
    high_adj = high + atr * offset
    low_adj = low - atr * offset
    
    # Calculate pivot highs
    for i in range(left_bars, n - right_bars):
        # Check if current high is the highest in the window
        window_start = i - left_bars
        window_end = i + right_bars + 1
        window_highs = high_adj[window_start:window_end]
        if high_adj[i] == np.max(window_highs):
            pivot_high[i] = high[i]  # Store original high, not adjusted
    
    # Calculate pivot lows
    for i in range(left_bars, n - right_bars):
        # Check if current low is the lowest in the window
        window_start = i - left_bars
        window_end = i + right_bars + 1
        window_lows = low_adj[window_start:window_end]
        if low_adj[i] == np.min(window_lows):
            pivot_low[i] = low[i]  # Store original low, not adjusted
    
    return pivot_high, pivot_low

def calculate_pivot_trend(df: pd.DataFrame, left_bars: int = 10, right_bars: int = 10, atr_offset: float = 2.0):
    """
    Calculate Pivot Trend indicator.
    
    Parameters:
    df: DataFrame with OHLC data
    left_bars: Left bars for pivot calculation
    right_bars: Right bars for pivot calculation
    atr_offset: ATR offset multiplier
    
    Returns:
    DataFrame with added columns: atr, pivot_high, pivot_low, phy, ply, trend, Trend, buy_signal, sell_signal
    """
    out = df.copy()
    
    # Convert to numpy arrays
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    
    # Calculate ATR(200)
    atr = _atr_pine(high, low, close, 200)
    out["atr"] = atr
    
    # Calculate pivot highs and lows
    pivot_high, pivot_low = calculate_pivot_high_low(high, low, left_bars, right_bars, atr, atr_offset)
    out["pivot_high"] = pivot_high
    out["pivot_low"] = pivot_low
    
    # Track last pivot high (phy) and last pivot low (ply)
    # In PineScript, these are var variables that persist across bars
    phy = np.full(len(df), np.nan)
    ply = np.full(len(df), np.nan)
    
    current_phy = np.nan
    current_ply = np.nan
    
    for i in range(len(df)):
        # Update phy if we have a new pivot high
        if not np.isnan(pivot_high[i]):
            current_phy = pivot_high[i]
        # Update ply if we have a new pivot low
        if not np.isnan(pivot_low[i]):
            current_ply = pivot_low[i]
        
        # Store current values (even if NaN, they persist)
        phy[i] = current_phy
        ply[i] = current_ply
    
    out["phy"] = phy
    out["ply"] = ply
    
    # Calculate trend
    upperBand = phy
    lowerBand = ply
    
    # Use nz() equivalent: replace NaN with previous value or 0
    prevLowerBand = np.roll(lowerBand, 1)
    prevLowerBand[0] = np.nan
    prevUpperBand = np.roll(upperBand, 1)
    prevUpperBand[0] = np.nan
    
    # Forward fill to replace NaN with previous value
    prevLowerBand = pd.Series(prevLowerBand).ffill().values
    prevUpperBand = pd.Series(prevUpperBand).ffill().values
    
    trend = np.full(len(df), np.nan)
    Trend = np.full(len(df), np.nan)
    
    for i in range(len(df)):
        if i == 0:
            # Initialize first bar
            if not np.isnan(upperBand[i]) and not np.isnan(lowerBand[i]):
                trend[i] = 1 if close[i] > upperBand[i] else -1
                Trend[i] = lowerBand[i] if trend[i] == 1 else upperBand[i]
            continue
        
        prevTrend = Trend[i-1]
        prevLower = prevLowerBand[i] if not np.isnan(prevLowerBand[i]) else None
        prevUpper = prevUpperBand[i] if not np.isnan(prevUpperBand[i]) else None
        
        # Use tolerance for floating point comparison
        tolerance = 0.01
        
        # Check if previous Trend equals previous upper or lower band
        # PineScript logic: if prevTrend == prevUpperBand, then trend = close > upperBand ? 1 : -1
        #                   else (prevTrend == prevLowerBand), trend = close < lowerBand ? -1 : 1
        if not np.isnan(prevTrend):
            if prevUpper is not None and abs(prevTrend - prevUpper) < tolerance:
                # Previous trend was using upper band
                if not np.isnan(upperBand[i]):
                    trend[i] = 1 if close[i] > upperBand[i] else -1
                else:
                    trend[i] = -1  # No upper band, default to -1
            elif prevLower is not None and abs(prevTrend - prevLower) < tolerance:
                # Previous trend was using lower band
                if not np.isnan(lowerBand[i]):
                    trend[i] = -1 if close[i] < lowerBand[i] else 1
                else:
                    trend[i] = 1  # No lower band, default to 1
            else:
                # Fallback: determine based on current close vs bands
                if not np.isnan(upperBand[i]) and not np.isnan(lowerBand[i]):
                    trend[i] = 1 if close[i] > upperBand[i] else -1
                elif not np.isnan(upperBand[i]):
                    trend[i] = 1 if close[i] > upperBand[i] else -1
                elif not np.isnan(lowerBand[i]):
                    trend[i] = -1 if close[i] < lowerBand[i] else 1
                else:
                    # No bands available, keep previous trend
                    trend[i] = trend[i-1] if i > 0 and not np.isnan(trend[i-1]) else np.nan
        else:
            # No previous trend, initialize
            if not np.isnan(upperBand[i]) and not np.isnan(lowerBand[i]):
                trend[i] = 1 if close[i] > upperBand[i] else -1
            elif not np.isnan(upperBand[i]):
                trend[i] = 1 if close[i] > upperBand[i] else -1
            elif not np.isnan(lowerBand[i]):
                trend[i] = -1 if close[i] < lowerBand[i] else 1
            else:
                trend[i] = np.nan
        
        # Set Trend value based on current trend
        if trend[i] == 1:
            Trend[i] = lowerBand[i] if not np.isnan(lowerBand[i]) else Trend[i-1] if i > 0 else np.nan
        elif trend[i] == -1:
            Trend[i] = upperBand[i] if not np.isnan(upperBand[i]) else Trend[i-1] if i > 0 else np.nan
        else:
            Trend[i] = Trend[i-1] if i > 0 else np.nan
    
    out["trend"] = trend
    out["Trend"] = Trend
    
    # Detect buy and sell signals
    # Buy signal: trend crosses from -1 to 1 (crossover)
    # Sell signal: trend crosses from 1 to -1 (crossunder)
    buy_signal = np.zeros(len(df), dtype=bool)
    sell_signal = np.zeros(len(df), dtype=bool)
    
    prev_trend = np.roll(trend, 1)
    prev_trend[0] = np.nan
    
    for i in range(1, len(df)):
        if not np.isnan(trend[i]) and not np.isnan(prev_trend[i]):
            # Buy signal: crossover (trend goes from -1 to 1)
            if prev_trend[i] == -1 and trend[i] == 1:
                buy_signal[i] = True
            # Sell signal: crossunder (trend goes from 1 to -1)
            elif prev_trend[i] == 1 and trend[i] == -1:
                sell_signal[i] = True
    
    out["buy_signal"] = buy_signal
    out["sell_signal"] = sell_signal
    
    return out

# ===================== Backtest Core =====================

def backtest(
    df_5m: pd.DataFrame,
    left_bars: int = 10,
    right_bars: int = 10,
    atr_offset: float = 2.0,
    days: int = 3,
    logger=None,
    explain=False,
    tp_pct: float = 10.0,
    ema_touch_tolerance: float = 0.5,  # Percentage tolerance for EMA touch
):
    """
    Pivot Trend Strategy Backtest:
    
    Entry Conditions:
    1. Buy signal occurs (trend crossover from -1 to 1)
    2. Price retraces back and touches 10 EMA (within tolerance)
    
    Exit Conditions:
    - Sell signal (trend crossunder from 1 to -1)
    - 10% profit target
    """
    
    # Cut to recent window (but keep enough data for indicators)
    # We need at least 200 bars for ATR + left_bars + right_bars for pivots
    min_bars_needed = 200 + left_bars + right_bars + 50  # Extra buffer
    if len(df_5m) < min_bars_needed:
        print(f"⚠️ Warning: Only {len(df_5m)} bars available, need at least {min_bars_needed} for proper indicator calculation")
        print(f"   Consider using --days with a larger value to get more historical data")
    else:
        # Cut to recent window only if we have enough data
        cutoff_5m = df_5m.index.max() - pd.Timedelta(days=days+1)
        df_5m = df_5m[df_5m.index >= cutoff_5m].copy()
    
    # Calculate 10 EMA
    close_values = df_5m["close"].values
    ema10 = _ema_pine(close_values, 10)
    df_5m["ema10"] = ema10
    
    # Calculate Pivot Trend indicator
    out = calculate_pivot_trend(df_5m, left_bars=left_bars, right_bars=right_bars, atr_offset=atr_offset)
    
    # Debug: Count signals
    buy_signals_count = out["buy_signal"].sum()
    sell_signals_count = out["sell_signal"].sum()
    
    if explain:
        print(f"✅ Using Pivot Trend Strategy")
        print(f"📊 Primary trading timeframe: 5-minute bars")
        print(f"📊 Parameters: left_bars={left_bars}, right_bars={right_bars}, atr_offset={atr_offset}")
        print(f"📊 Entry: Buy signal + retrace to 10 EMA (tolerance: {ema_touch_tolerance}%)")
        print(f"📊 Exit: Sell signal OR {tp_pct}% profit target")
        print(f"📊 Detected: {buy_signals_count} buy signals, {sell_signals_count} sell signals")
        
        # Show buy/sell signal timestamps
        if buy_signals_count > 0:
            buy_times = out[out["buy_signal"]].index
            print(f"📊 Buy signals at: {[t.strftime('%Y-%m-%d %H:%M') for t in buy_times[:5]]}")
        if sell_signals_count > 0:
            sell_times = out[out["sell_signal"]].index
            print(f"📊 Sell signals at: {[t.strftime('%Y-%m-%d %H:%M') for t in sell_times[:5]]}")
        
        # Show sample data
        print("\n---- PIVOT TREND STRATEGY DATA (last 20 bars) ----")
        summary_cols = ['open', 'high', 'low', 'close', 'ema10', 'atr', 'pivot_high', 'pivot_low', 'phy', 'ply', 'trend', 'Trend', 'buy_signal', 'sell_signal']
        available_summary_cols = [col for col in summary_cols if col in out.columns]
        if available_summary_cols:
            summary = out[available_summary_cols].tail(20)
            print(summary)
            
            # Show current values
            last_close = float(out['close'].iloc[-1]) if pd.notna(out['close'].iloc[-1]) else np.nan
            last_ema10 = float(out['ema10'].iloc[-1]) if pd.notna(out['ema10'].iloc[-1]) else np.nan
            last_trend = float(out['trend'].iloc[-1]) if pd.notna(out['trend'].iloc[-1]) else np.nan
            last_Trend = float(out['Trend'].iloc[-1]) if pd.notna(out['Trend'].iloc[-1]) else np.nan
            last_buy_signal = bool(out['buy_signal'].iloc[-1]) if pd.notna(out['buy_signal'].iloc[-1]) else False
            last_sell_signal = bool(out['sell_signal'].iloc[-1]) if pd.notna(out['sell_signal'].iloc[-1]) else False
            
            print(f"\nCurrent Status:")
            print(f"   Close: {last_close:.2f}" if pd.notna(last_close) else "   Close: N/A")
            print(f"   EMA10: {last_ema10:.2f}" if pd.notna(last_ema10) else "   EMA10: N/A")
            print(f"   Trend: {last_trend:.0f}" if pd.notna(last_trend) else "   Trend: N/A")
            print(f"   Trend Value: {last_Trend:.2f}" if pd.notna(last_Trend) else "   Trend Value: N/A")
            print(f"   Buy Signal: {last_buy_signal}")
            print(f"   Sell Signal: {last_sell_signal}")
            print(f"   Strategy: Buy signal + retrace to 10 EMA (tolerance: {ema_touch_tolerance}%)")
            print(f"            Exit: Sell signal OR {tp_pct}% profit target")
        
        print("\n   (Note: Debug CSV and Excel will be saved after backtest completes)")
    
    # Add columns to track entry/exit logic
    out["buy_signal_active"] = False
    out["waiting_for_retrace"] = False
    out["price_touches_ema10"] = False
    out["in_position"] = False
    out["entry_price"] = np.nan
    out["current_pnl_pct"] = np.nan
    out["should_exit"] = False
    out["exit_reason"] = ""
    
    # Track buy signal state (to wait for retrace)
    buy_signal_active = False
    buy_signal_time = None
    buy_signal_timeout_bars = 20  # Cancel buy signal if no retrace within 20 bars (100 minutes)
    
    # ---------- iterate bars to simulate trades ----------
    buys, trades = [], []
    in_pos = False
    entry_px = None
    entry_time = None
    
    for t, row in out.iterrows():
        # Auto square-off at 15:15 PM to prevent carrying positions overnight
        if (t.hour == 15 and t.minute >= 15) or t.hour > 15:
            if in_pos:
                exit_px = float(row["close"])
                reason = "Auto square-off at 15:15 (no position carry)"
                pnl = (exit_px / entry_px - 1.0) * 100.0
                trades.append({
                    "entry_time": entry_time,
                    "entry_price": entry_px,
                    "exit_time": t,
                    "exit_price": exit_px,
                    "pnl_pct": pnl,
                    "reason": reason
                })
                if logger:
                    logger.info(f"AUTO SQUARE-OFF @ {t} price={exit_px:.2f} reason={reason} pnl={pnl:+.2f}%")
                in_pos = False
                entry_px = entry_time = None
            # Reset buy signal tracking after square-off
            buy_signal_active = False
            buy_signal_time = None
            continue
        
        # Check for buy signal
        if bool(row["buy_signal"]) and not in_pos and not buy_signal_active:
            buy_signal_active = True
            buy_signal_time = t
            buy_signal_price = float(row["close"])
            buy_signal_ema10 = float(row["ema10"])
            out.loc[t, "buy_signal_active"] = True
            out.loc[t, "waiting_for_retrace"] = True
            if explain:
                print(f"🟢 BUY SIGNAL @ {t.strftime('%H:%M')} | Price: {buy_signal_price:.2f} | EMA10: {buy_signal_ema10:.2f} | Waiting for retrace to 10 EMA...")
            continue
        
        # Check if buy signal is still active and price touches 10 EMA
        if buy_signal_active and not in_pos:
            out.loc[t, "buy_signal_active"] = True
            out.loc[t, "waiting_for_retrace"] = True
            
            # Check timeout - cancel buy signal if too much time has passed
            bars_since_signal = len(out.loc[(out.index > buy_signal_time) & (out.index <= t)])
            if bars_since_signal > buy_signal_timeout_bars:
                if explain:
                    print(f"⏱️  Buy signal timeout @ {t.strftime('%H:%M')} | No retrace within {buy_signal_timeout_bars} bars")
                buy_signal_active = False
                buy_signal_time = None
                out.loc[t, "buy_signal_active"] = False
                out.loc[t, "waiting_for_retrace"] = False
                continue
            
            current_price = float(row["close"])
            ema10_val = float(row["ema10"])
            
            # Check if price has retraced to touch 10 EMA
            # For a buy signal, price should retrace down to touch EMA10
            # We check if current price is close to EMA10 (within tolerance)
            price_diff_pct = abs((current_price - ema10_val) / ema10_val) * 100.0
            
            # Price touches EMA10 if it's within tolerance
            touches_ema = price_diff_pct <= ema_touch_tolerance
            out.loc[t, "price_touches_ema10"] = touches_ema
            
            if explain and bars_since_signal <= 10:  # Debug first 10 bars after signal
                print(f"   {t.strftime('%H:%M')} | Price: {current_price:.2f} | EMA10: {ema10_val:.2f} | Diff: {price_diff_pct:.2f}% | Touches: {touches_ema} | Bars since signal: {bars_since_signal}")
            
            if touches_ema:
                # Entry condition met: buy signal + retrace to 10 EMA
                in_pos = True
                entry_px = current_price
                entry_time = t
                buy_signal_active = False
                buy_signal_time = None
                out.loc[t, "buy_signal_active"] = False
                out.loc[t, "waiting_for_retrace"] = False
                out.loc[t, "in_position"] = True
                out.loc[t, "entry_price"] = entry_px
                buys.append({"time": t, "price": entry_px, "ema10": ema10_val})
                if logger:
                    logger.info(f"BUY @ {t} price={entry_px:.2f} | EMA10={ema10_val:.2f} | After buy signal retrace")
                if explain:
                    print(f"✅ ENTRY @ {t.strftime('%H:%M')} | Price: {entry_px:.2f} | EMA10: {ema10_val:.2f} | Diff: {price_diff_pct:.2f}% | Bars since signal: {bars_since_signal}")
            continue
        
        # EXIT LOGIC
        if in_pos:
            out.loc[t, "in_position"] = True
            out.loc[t, "entry_price"] = entry_px
            
            current_price = float(row["close"])
            current_pnl = (current_price / entry_px - 1.0) * 100.0
            out.loc[t, "current_pnl_pct"] = current_pnl
            
            should_exit = False
            exit_reason = ""
            
            # 1. Sell signal
            if bool(row["sell_signal"]):
                should_exit = True
                exit_reason = f"sell_signal (PnL: {current_pnl:.2f}%)"
            # 2. Profit target
            elif current_pnl >= tp_pct:
                should_exit = True
                exit_reason = f"profit_target_{tp_pct}pct (PnL: {current_pnl:.2f}%)"
            
            out.loc[t, "should_exit"] = should_exit
            out.loc[t, "exit_reason"] = exit_reason
            
            if should_exit:
                exit_px = current_price
                pnl = (exit_px / entry_px - 1.0) * 100.0
                trades.append({
                    "entry_time": entry_time,
                    "entry_price": entry_px,
                    "exit_time": t,
                    "exit_price": exit_px,
                    "pnl_pct": pnl,
                    "reason": exit_reason
                })
                
                if logger:
                    logger.info(f"EXIT @ {t} price={exit_px:.2f} reason={exit_reason} pnl={pnl:+.2f}%")
                if explain:
                    print(f"🔴 EXIT @ {t.strftime('%H:%M')} | Price: {exit_px:.2f} | Reason: {exit_reason} | PnL: {pnl:+.2f}%")
                
                in_pos = False
                entry_px = entry_time = None
                out.loc[t, "in_position"] = False
    
    # Mark unrealized if still open
    if in_pos:
        last_close = float(out["close"].iloc[-1])
        trades.append({
            "entry_time": entry_time,
            "entry_price": entry_px,
            "exit_time": out.index[-1],
            "exit_price": last_close,
            "pnl_pct": (last_close/entry_px - 1.0) * 100.0,
            "reason": "EOD_MARK"
        })
    
    # Summary
    n_buys = len(buys)
    n_trades = len(trades)
    wins = sum(1 for tr in trades if tr["pnl_pct"] > 0)
    winrate = (wins / n_trades * 100.0) if n_trades else 0.0
    avg_pnl = float(np.mean([tr["pnl_pct"] for tr in trades])) if trades else 0.0
    
    # Save debug CSV and Excel after backtest completes (so all tracking columns are populated)
    if explain:
        os.makedirs("logs", exist_ok=True)
        try:
            out.to_csv("logs/backtest_pivot_trend_debug.csv")
            print("\n✅ Saved full debug data to logs/backtest_pivot_trend_debug.csv")
        except PermissionError:
            print("\n⚠️ Could not save debug CSV (file may be open in Excel/another program). Continuing...")
        except Exception as e:
            print(f"\n⚠️ Error saving debug CSV: {e}. Continuing...")
        
        # Export to Excel with Pivot Trend strategy data
        excel_path = "logs/backtest_pivot_trend_analysis.xlsx"
        try:
            with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
                # ===== SHEET 1: 5-MINUTE TIMEFRAME DATA =====
                analysis_cols_5m = [
                    'open',
                    'high',
                    'low',
                    'close',
                    'volume',
                    'ema10',
                    'atr',
                    'pivot_high',
                    'pivot_low',
                    'phy',
                    'ply',
                    'trend',
                    'Trend',
                    'buy_signal',
                    'sell_signal',
                    'buy_signal_active',
                    'waiting_for_retrace',
                    'price_touches_ema10',
                    'in_position',
                    'entry_price',
                    'current_pnl_pct',
                    'should_exit',
                    'exit_reason',
                    'oi',
                    'oi_change',
                    'oi_change_pct'
                ]
                available_cols_5m = [col for col in analysis_cols_5m if col in out.columns]
                
                # Create a copy and remove timezone info for Excel compatibility
                excel_data_5m = out[available_cols_5m].copy()
                if hasattr(excel_data_5m.index, 'tz') and excel_data_5m.index.tz is not None:
                    excel_data_5m.index = excel_data_5m.index.tz_localize(None)
                
                excel_data_5m.to_excel(writer, sheet_name='5min_Data', index=True)
                
                # ===== SHEET 2: SUMMARY STATISTICS =====
                summary_data = {
                    'Metric': [
                        'Total 5-min Bars',
                        'Buy Signals',
                        'Sell Signals',
                        'Pivot Highs',
                        'Pivot Lows',
                        'Entries (Buys)',
                        'Exits (Trades)'
                    ],
                    'Count': [
                        len(out),
                        int(out['buy_signal'].sum()),
                        int(out['sell_signal'].sum()),
                        int(out['pivot_high'].notna().sum()),
                        int(out['pivot_low'].notna().sum()),
                        n_buys,
                        n_trades
                    ]
                }
                pd.DataFrame(summary_data).to_excel(writer, sheet_name='Summary', index=False)
                
            print(f"✅ Saved Pivot Trend strategy analysis to {excel_path}")
            print(f"  - Sheet '5min_Data': 5-minute timeframe data ({len(excel_data_5m)} bars)")
            print(f"  - Sheet 'Summary': Summary statistics")
        except PermissionError:
            print(f"\n⚠️ Could not save Excel file (file may be open in Excel/another program): {excel_path}")
            print("   Please close the file and run again, or check the CSV file for data.")
        except Exception as e:
            print(f"\n⚠️ Error saving Excel file: {e}. Continuing...")
    
    result_df = pd.DataFrame(trades)
    return {
        "buys": n_buys,
        "trades": n_trades,
        "winrate": winrate,
        "avg_pnl": avg_pnl,
        "details": result_df
    }

# ===================== CLI =====================

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="use Kite historical_data")
    ap.add_argument("--token", type=int, help="instrument_token of the option")
    ap.add_argument("--symbol", type=str, help='EXCHANGE:TRADINGSYMBOL (e.g., NFO:NIFTY25O0725000PE)')
    ap.add_argument("--days", type=int, default=3, help="lookback trading days (approx.)")
    ap.add_argument("--left-bars", type=int, default=10, help="Left bars for pivot calculation")
    ap.add_argument("--right-bars", type=int, default=10, help="Right bars for pivot calculation")
    ap.add_argument("--atr-offset", type=float, default=2.0, help="ATR offset multiplier")
    ap.add_argument("--tp-pct", type=float, default=10.0, help="Profit target percentage")
    ap.add_argument("--ema-tolerance", type=float, default=0.5, help="EMA touch tolerance percentage")
    ap.add_argument("--api-key", type=str)
    ap.add_argument("--access-token", type=str)
    ap.add_argument("--explain", action="store_true", help="print breakdown and dump debug CSV")
    args = ap.parse_args()
    
    log = setup_logger("logs", name="backtest_pivot_trend")
    cfg = toml.load("config.toml") if os.path.exists("config.toml") else {}
    
    # Fetch candles
    if args.live:
        from kiteconnect import KiteConnect, exceptions as kite_ex
        api_key = args.api_key or os.getenv("KITE_API_KEY") or cfg.get("account", {}).get("api_key")
        access  = args.access_token or os.getenv("KITE_ACCESS_TOKEN") or cfg.get("account", {}).get("access_token")
        if not api_key or not access:
            raise SystemExit("Missing Kite API credentials. Provide via config.toml, env, or --api-key/--access-token.")
        kite = KiteConnect(api_key=api_key)
        try:
            kite.set_access_token(access)
        except kite_ex.TokenException:
            raise SystemExit("Your Kite access_token is invalid/expired. Generate a fresh token and retry.")
        
        if args.token:
            token = args.token
        elif args.symbol:
            token = resolve_token_from_symbol(kite, args.symbol)
        else:
            raise SystemExit("Provide --token or --symbol in --live mode.")
        
        print(f"Resolved token: {token}")
        
        # Fetch 5-minute data
        print("\n=== Fetching 5-minute data ===")
        df_5m = live_bars_5m_by_token(kite, token, days=args.days)
    else:
        # For dummy data
        df_5m = dummy_bars_5m(n=840)
    
    # Get profit target from config or args
    tp_pct = args.tp_pct or float(cfg.get("tv_exit", {}).get("profit_take_pct", 10.0))
    
    # Run backtest
    res = backtest(
        df_5m=df_5m,
        left_bars=args.left_bars,
        right_bars=args.right_bars,
        atr_offset=args.atr_offset,
        days=args.days,
        logger=log,
        explain=args.explain,
        tp_pct=tp_pct,
        ema_touch_tolerance=args.ema_tolerance
    )
    
    print("\n===== BACKTEST SUMMARY =====")
    print(f"Buy Signals: {res['buys']}")
    print(f"Trades (with exits): {res['trades']}")
    print(f"Win rate: {res['winrate']:.1f}%")
    print(f"Avg PnL per trade: {res['avg_pnl']:+.2f}%")
    if not res["details"].empty:
        print("\nTrade details:")
        print(res["details"].to_string(index=False))
        csv_path = "logs/backtest_pivot_trend_trades.csv"
        os.makedirs("logs", exist_ok=True)
        res["details"].to_csv(csv_path, index=False)
        print(f"Trade details saved to {csv_path}")
    else:
        print("No completed trades in the lookback window.")

