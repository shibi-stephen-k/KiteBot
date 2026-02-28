# backtest_ema_bb_strategy.py - EMA 4/44 Diff + TSI + BB Width Strategy
"""
Strategy Rules:
- Entry: EMA_4_44 diff > 10 AND TSI > -10 AND BB_width > 20
- Exit: BB_width ratcheting stop
  - Initial exit: BB_width < 20
  - If BB_width goes above 30, exit when it goes below 30
  - If BB_width goes above 40, exit when it goes below 40
  - Same for 50, 60, 70, 80, 90... (ratcheting)
- No 10% profit taking
"""

import argparse, os, toml, pandas as pd, numpy as np
from strategies.tv_angles_strategy import TvAnglesParams, compute_signals, _ema_pine
from core.utils import setup_logger

CANDLE_FREQ = "5min"
CANDLE_INTERVAL = "5minute"

# ===================== Providers =====================

def dummy_bars_3m(n=840):
    """Synthetic 5m candles for quick sanity runs."""
    idx = pd.date_range(end=pd.Timestamp.now(), periods=n, freq=CANDLE_FREQ)
    base = 160.0
    close = base + np.cumsum(np.random.randn(n)) * 0.8
    high  = close * (1 + 0.003)
    low   = close * (1 - 0.003)
    open_ = pd.Series(close).shift(1).fillna(close[0]).values
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)
    df["is_confirmed"] = True
    return df

def live_bars_3m_by_token(kite, instrument_token: int, days: int = 3):
    """Pull ~N market days of 5m candles."""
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
            interval=CANDLE_INTERVAL,
            continuous=False,
            oi=True,
        )
    except Exception as e:
        if "interval exceeds max limit" in str(e):
            print("90 days failed, trying 30 days...")
            from_dt = (pd.Timestamp.now(tz="Asia/Kolkata") - pd.Timedelta(days=30)).to_pydatetime()
            candles = kite.historical_data(
                instrument_token=instrument_token,
                from_date=from_dt,
                to_date=to_dt,
                interval=CANDLE_INTERVAL,
                continuous=False,
                oi=True,
            )
        else:
            raise

    if not candles:
        print("No historical data returned")
        return pd.DataFrame()

    df = pd.DataFrame(candles)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    
    # Process OI data
    if "oi" in df.columns:
        df["oi"] = pd.to_numeric(df["oi"], errors="coerce").ffill()
        df["oi_change"] = df["oi"].diff().fillna(0.0)
        df["oi_change_pct"] = (df["oi_change"] / df["oi"].shift(1).replace(0, np.nan)) * 100.0
        df["oi_change_pct"] = df["oi_change_pct"].fillna(0.0)
        print("✅ OI data processed")
    else:
        df["oi"] = 0.0
        df["oi_change"] = 0.0
        df["oi_change_pct"] = 0.0

    df["is_confirmed"] = True
    print(f"Retrieved {len(df)} candles from {df.index.min()} to {df.index.max()}")
    return df

def calculate_tsi_and_signal(close_values, tsi_long=50, tsi_short=25, tsi_siglen=10):
    """Calculate TSI and TSI signal."""
    close_series = pd.Series(close_values)
    price_change = close_series.diff().values
    abs_price_change = np.abs(price_change)
    
    pc1 = _ema_pine(price_change, tsi_short)
    pc2 = _ema_pine(pc1, tsi_long)
    
    abs_pc1 = _ema_pine(abs_price_change, tsi_short)
    abs_pc2 = _ema_pine(abs_pc1, tsi_long)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        tsi = (pc2 / abs_pc2) * 100.0
        tsi = np.where(np.isnan(tsi) | np.isinf(tsi), 0.0, tsi)
    
    tsi_signal = _ema_pine(tsi, tsi_siglen)
    
    return tsi, tsi_signal

def backtest(
    df_3m: pd.DataFrame,
    params: TvAnglesParams,
    days=3,
    logger=None,
    explain=False,
    tp_pct=10.0
):
    """
    EMA 4/44 Diff + TSI + BB Width Strategy Backtest:
    
    Entry Conditions (ALL must be satisfied):
    1. EMA_4_44 diff > 10
    2. TSI > -10
    3. BB_width > 20
    
    Exit Conditions (checked in priority order):
    1. 10% profit target (if reached first)
    2. BB_width ratcheting stop:
       - Initial: Exit when BB_width < 20
       - If BB_width goes above 30, exit when it goes below 30
       - If BB_width goes above 40, exit when it goes below 40
       - Same for 50, 60, 70, 80, 90... (ratcheting)
    """
    
    cutoff_3m = df_3m.index.max() - pd.Timedelta(days=days+1)
    df_3m = df_3m[df_3m.index >= cutoff_3m].copy()

    # Calculate indicators
    sig = compute_signals(df_3m[["close","is_confirmed"]].copy(), params)
    
    # Join OHLC data
    extra_cols = [c for c in ["open","high","low","close","volume","oi"] if c not in sig.columns]
    out = sig.join(df_3m[extra_cols], how="left")
    
    # Calculate EMA 4/44 diff
    ema4 = out["ema4"].fillna(0.0)
    ema44 = out["ema44"].fillna(0.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        ema_4_44_diff = ((ema4 - ema44) / ema4) * 100.0
        ema_4_44_diff = ema_4_44_diff.fillna(0.0)
    out["ema_4_44_diff"] = ema_4_44_diff
    
    # Calculate TSI
    close_values = out["close"].values
    tsi, tsi_signal = calculate_tsi_and_signal(close_values, params.tsi_long, params.tsi_short, params.tsi_siglen)
    out["tsi"] = tsi
    out["tsi_signal"] = tsi_signal
    
    # Calculate Bollinger Bands and BB_width
    bb_length = 20
    bb_stddev = 2.0
    close_series = out["close"]
    
    out["bb_basis"] = close_series.rolling(window=bb_length).mean()
    bb_std = close_series.rolling(window=bb_length).std()
    out["bb_upper"] = out["bb_basis"] + (bb_stddev * bb_std)
    out["bb_lower"] = out["bb_basis"] - (bb_stddev * bb_std)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        bb_width = out["bb_upper"] - out["bb_lower"]
        out["bb_width"] = (bb_width / out["bb_basis"]) * 100.0
        out["bb_width"] = out["bb_width"].fillna(0.0)
    
    # Calculate angles for EMA 50 and EMA 200
    # Using the same pattern as ang10 and ang20: angle = atan((ema - ema[slopeBars]) / ema[slopeBars] / slopeBars * pctScale) * 180/pi
    from strategies.tv_angles_strategy import _angle_from_ratio
    sb = int(params.slopeBars)
    pct_scale = params.pctScale
    
    # EMA 50 angle
    if "ema50" in out.columns:
        ema50_values = out["ema50"].values
        ema50_prev = np.roll(ema50_values, sb)
        with np.errstate(divide='ignore', invalid='ignore'):
            ema50_ch = ema50_values - ema50_prev
            pct50_per_bar = (ema50_ch / ema50_prev) / sb
            out["ang50"] = _angle_from_ratio(pct50_per_bar * pct_scale)
    else:
        out["ang50"] = np.nan
    
    # EMA 200 angle
    if "ema200" in out.columns:
        ema200_values = out["ema200"].values
        ema200_prev = np.roll(ema200_values, sb)
        with np.errstate(divide='ignore', invalid='ignore'):
            ema200_ch = ema200_values - ema200_prev
            pct200_per_bar = (ema200_ch / ema200_prev) / sb
            out["ang200"] = _angle_from_ratio(pct200_per_bar * pct_scale)
    else:
        out["ang200"] = np.nan
    
    # Entry conditions
    out["cond_ema_diff_above_10"] = (out["ema_4_44_diff"] > 10.0).fillna(False)
    
    # Fresh EMA rule: ALL previous N candles (default 3) must have EMA_4_44_diff <= 10
    # This ensures we enter on a FRESH up-cross, not when already deep in a trend
    # Pine Script: f_is_fresh_above checks: current > thr AND ALL previous N closes < thr
    fresh_bars = 3  # Default from Pine Script
    ema_diff_values = out["ema_4_44_diff"].fillna(0.0).values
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
    
    out["cond_prev_3_bars_ema_diff_not_above_10"] = pd.Series(ema_fresh, index=out.index)
    
    out["cond_tsi_above_minus10"] = (out["tsi"] > -10.0).fillna(False)
    out["cond_bb_width_above_20"] = (out["bb_width"] > 20.0).fillna(False)
    
    out["BUY_RULE"] = (
        out["cond_ema_diff_above_10"] &
        out["cond_prev_3_bars_ema_diff_not_above_10"] &
        out["cond_tsi_above_minus10"] &
        out["cond_bb_width_above_20"]
    )
    
    # BUY_EDGE: Fresh up-cross
    prev_buy = out["BUY_RULE"].shift(1).fillna(False)
    out["BUY_EDGE"] = out["BUY_RULE"] & (~prev_buy)
    
    # Simulate trades
    trades = []
    in_pos = False
    entry_px = None
    entry_time = None
    
    for t, row in out.iterrows():
        # ENTRY
        if not in_pos and bool(row["BUY_EDGE"]):
            entry_px = float(row["close"])
            entry_time = t
            in_pos = True
            if logger:
                logger.info(f"BUY @ {t} price={entry_px:.2f} | EMA_4_44_diff={row['ema_4_44_diff']:.2f} | TSI={row['tsi']:.2f} | BB_width={row['bb_width']:.2f}")
        
        # EXIT
        if in_pos:
            current_price = float(row["close"])
            current_pnl = (current_price / entry_px - 1.0) * 100.0
            current_bb_width = float(row["bb_width"])
            
            # Calculate exit threshold based on previous candle's closing BB_width
            # Logic: Get previous candle's BB_width, round down to nearest 10
            # Example: If previous candle BB_width was 65, exit threshold = 60
            #          If previous candle BB_width was 76, exit threshold = 70
            exit_threshold = 20.0  # Default
            if t != out.index[0]:  # Not the first bar
                # Get previous candle's BB_width
                prev_idx = out.index.get_loc(t) - 1
                if prev_idx >= 0:
                    prev_bb_width = float(out.iloc[prev_idx]["bb_width"])
                    # Calculate exit threshold: round down to nearest 10
                    # Example: 65 -> 60, 76 -> 70, 55 -> 50
                    exit_threshold = max(20.0, np.floor(prev_bb_width / 10.0) * 10.0)
            
            # Exit conditions (checked in priority order)
            should_exit = False
            exit_reason = ""
            
            # 1. Profit booking at 10% (highest priority)
            if current_pnl >= tp_pct:
                should_exit = True
                exit_reason = f"profit_booking_{tp_pct}pct (PnL: {current_pnl:.2f}%)"
            # 2. BB_width below threshold (based on previous candle's closing BB_width)
            elif current_bb_width < exit_threshold:
                prev_bb_width = exit_threshold  # For logging
                if t != out.index[0]:
                    prev_idx = out.index.get_loc(t) - 1
                    if prev_idx >= 0:
                        prev_bb_width = float(out.iloc[prev_idx]["bb_width"])
                should_exit = True
                exit_reason = f"bb_width_below_threshold (BB_width: {current_bb_width:.2f} < {exit_threshold:.2f} [from prev candle: {prev_bb_width:.2f}])"
            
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
                
                in_pos = False
                entry_px = entry_time = None
    
    # Close any open position at end
    if in_pos:
        last_price = float(out.iloc[-1]["close"])
        pnl = (last_price / entry_px - 1.0) * 100.0
        trades.append({
            "entry_time": entry_time,
            "entry_price": entry_px,
            "exit_time": out.index[-1],
            "exit_price": last_price,
            "pnl_pct": pnl,
            "reason": "EOD_MARK",
        })
        if logger:
            logger.info(f"EXIT @ EOD price={last_price:.2f} pnl={pnl:+.2f}%")
    
    # Add trade tracking columns to output DataFrame
    out["in_position"] = False
    out["entry_price"] = np.nan
    out["current_pnl_pct"] = np.nan
    out["exit_threshold"] = np.nan
    out["should_exit"] = False
    out["exit_reason"] = ""
    
    # Replay trades to populate tracking columns
    in_pos = False
    entry_px = None
    
    for t, row in out.iterrows():
        # ENTRY
        if not in_pos and bool(row["BUY_EDGE"]):
            entry_px = float(row["close"])
            in_pos = True
            out.loc[t, "in_position"] = True
            out.loc[t, "entry_price"] = entry_px
        
        # EXIT
        if in_pos:
            current_price = float(row["close"])
            current_bb_width = float(row["bb_width"])
            
            # Calculate exit threshold based on previous candle's closing BB_width
            exit_threshold = 20.0  # Default
            if t != out.index[0]:  # Not the first bar
                prev_idx = out.index.get_loc(t) - 1
                if prev_idx >= 0:
                    prev_bb_width = float(out.iloc[prev_idx]["bb_width"])
                    exit_threshold = max(20.0, np.floor(prev_bb_width / 10.0) * 10.0)
            
            # Update tracking columns
            out.loc[t, "in_position"] = True
            out.loc[t, "entry_price"] = entry_px
            out.loc[t, "current_pnl_pct"] = (current_price / entry_px - 1.0) * 100.0
            out.loc[t, "exit_threshold"] = exit_threshold
            
            # Check exit conditions (same priority as in trade simulation)
            current_pnl_check = (current_price / entry_px - 1.0) * 100.0 if entry_px else 0.0
            
            if current_pnl_check >= tp_pct:
                out.loc[t, "should_exit"] = True
                out.loc[t, "exit_reason"] = f"profit_booking_{tp_pct}pct (PnL: {current_pnl_check:.2f}%)"
                in_pos = False
                entry_px = None
            elif current_bb_width < exit_threshold:
                out.loc[t, "should_exit"] = True
                prev_bb_width = exit_threshold
                if t != out.index[0]:
                    prev_idx = out.index.get_loc(t) - 1
                    if prev_idx >= 0:
                        prev_bb_width = float(out.iloc[prev_idx]["bb_width"])
                out.loc[t, "exit_reason"] = f"bb_width_below_threshold ({current_bb_width:.2f} < {exit_threshold:.2f} [from prev candle: {prev_bb_width:.2f}])"
                in_pos = False
                entry_px = None
            else:
                out.loc[t, "should_exit"] = False
    
    # Summary
    if trades:
        trades_df = pd.DataFrame(trades)
        wins = trades_df[trades_df["pnl_pct"] > 0]
        print(f"\n===== BACKTEST SUMMARY =====")
        print(f"Buys: {len(trades)}")
        print(f"Trades (with exits): {len(trades)}")
        print(f"Win rate: {len(wins)/len(trades)*100:.1f}%")
        print(f"Avg PnL per trade: {trades_df['pnl_pct'].mean():+.2f}%")
        print(f"\nTrade details:")
        print(trades_df.to_string())
        
        # Save to CSV
        os.makedirs("logs", exist_ok=True)
        trades_df.to_csv("logs/backtest_ema_bb_trades.csv", index=False)
        print(f"\nTrade details saved to logs/backtest_ema_bb_trades.csv")
    else:
        print("\n===== BACKTEST SUMMARY =====")
        print("No trades executed.")
    
    # Save debug CSV with all bar-by-bar data
    os.makedirs("logs", exist_ok=True)
    try:
        out.to_csv("logs/backtest_ema_bb_debug.csv")
        print("\nSaved full debug data to logs/backtest_ema_bb_debug.csv")
    except PermissionError:
        print("\n⚠️ Could not save debug CSV (file may be open in Excel/another program). Continuing...")
    except Exception as e:
        print(f"\n⚠️ Error saving debug CSV: {e}. Continuing...")
    
    return out, trades

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", type=str, help="Symbol like NFO:NIFTY25DEC26200PE")
    parser.add_argument("--live", action="store_true", help="Use live data")
    parser.add_argument("--days", type=int, default=3, help="Days of data")
    parser.add_argument("--explain", action="store_true", help="Show detailed explanation")
    args = parser.parse_args()
    
    cfg = toml.load("config.toml")
    logger = setup_logger(cfg["bot"]["log_dir"])
    
    # Load params
    params = TvAnglesParams(
        tsi_long=cfg["tv"].get("tsi_long", 50),
        tsi_short=cfg["tv"].get("tsi_short", 25),
        tsi_siglen=cfg["tv"].get("tsi_siglen", 10)
    )
    
    # Get profit target from config (default 10%)
    tp_pct = float(cfg.get("tv_exit", {}).get("profit_take_pct", 10.0))
    
    if args.live and args.symbol:
        from brokers.kite import KiteBroker
        api_key = cfg["account"]["api_key"]
        access_token = cfg["account"]["access_token"]
        broker = KiteBroker(api_key, access_token)
        kite = broker.kite
        
        # Resolve token
        instruments = kite.instruments()
        token = None
        for inst in instruments:
            if f"{inst['exchange']}:{inst['tradingsymbol']}" == args.symbol:
                token = inst["instrument_token"]
                break
        
        if not token:
            print(f"Could not resolve token for {args.symbol}")
            exit(1)
        
        print(f"Resolved token: {token}")
        df_3m = live_bars_3m_by_token(kite, token, days=args.days)
    else:
        df_3m = dummy_bars_3m()
    
    if df_3m.empty:
        print("No data available")
        exit(1)
    
    out, trades = backtest(df_3m, params, days=args.days, logger=logger, explain=args.explain, tp_pct=tp_pct)
    
    if args.explain:
        print("\n---- LAST 20 ROWS (Strategy Data) ----")
        print(out[["close", "ema_4_44_diff", "tsi", "bb_width", "BUY_RULE", "BUY_EDGE"]].tail(20).to_string())
