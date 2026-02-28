# backtest_9ema_vwap_sma.py - Backtest for 9EMA + VWAP + 20SMA Strategy
import argparse, os, toml, pandas as pd, numpy as np
from core.utils import setup_logger
from datetime import datetime, timedelta
import pytz

IST_TZ = "Asia/Kolkata"

# ===================== Providers =====================

def dummy_bars(n=400):
    """Synthetic candles for quick sanity runs."""
    idx = pd.date_range(end=pd.Timestamp.now(), periods=n, freq="5min")
    base = 20000.0
    close = base + np.cumsum(np.random.randn(n)) * 10
    high  = close * (1 + 0.001)
    low   = close * (1 - 0.001)
    open_ = pd.Series(close).shift(1).fillna(close[0]).values
    volume = np.random.randint(1000, 10000, n)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)
    return df

def live_bars_by_token(kite, instrument_token: int, days: int = 3):
    """Pull historical 5-minute candles."""
    max_days = min(days, 90)
    
    to_dt = pd.Timestamp.now(tz=IST_TZ).to_pydatetime()
    from_dt = (pd.Timestamp.now(tz=IST_TZ) - pd.Timedelta(days=max_days)).to_pydatetime()

    print(f"Fetching 5-minute data from {from_dt.strftime('%Y-%m-%d')} to {to_dt.strftime('%Y-%m-%d')} (max {max_days} days)")

    try:
        candles = kite.historical_data(
            instrument_token=instrument_token,
            from_date=from_dt,
            to_date=to_dt,
            interval="5minute",
            continuous=False,
            oi=False,
        )
    except Exception as e:
        if "interval exceeds max limit" in str(e):
            print("90 days failed, trying 30 days...")
            from_dt = (pd.Timestamp.now(tz=IST_TZ) - pd.Timedelta(days=30)).to_pydatetime()
            candles = kite.historical_data(
                instrument_token=instrument_token,
                from_date=from_dt,
                to_date=to_dt,
                interval="5minute",
                continuous=False,
                oi=False,
            )
        else:
            raise e
    
    df = pd.DataFrame(candles)
    if df.empty:
        raise RuntimeError("No historical data returned for token.")
    
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    
    for c in ("open","high","low","close","volume"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    
    df = df.dropna(subset=["close"])
    
    print(f"Retrieved {len(df)} candles from {df.index.min()} to {df.index.max()}")
    return df

def resolve_token_from_symbol(kite, exch_colon_symbol: str) -> int:
    """Resolve instrument token from exchange:symbol format."""
    if ":" not in exch_colon_symbol:
        raise ValueError('Use format EXCHANGE:TRADINGSYMBOL e.g. NFO:NIFTY25DECFUT')
    exch, tsym = exch_colon_symbol.split(":", 1)
    instruments = kite.instruments()
    for r in instruments:
        if r.get("exchange")==exch and r.get("tradingsymbol")==tsym:
            return int(r["instrument_token"])
    raise ValueError(f"Could not resolve instrument_token for {exch_colon_symbol}")

# ===================== Strategy Functions =====================

def compute_indicators(df: pd.DataFrame, ema_period=9, sma_period=20) -> pd.DataFrame:
    """
    Adds 9 EMA, 20 SMA, VWAP columns on the futures data.
    """
    if df.empty:
        return df

    df = df.copy()

    # EMA 9
    df["ema9"] = df["close"].ewm(span=ema_period, adjust=False).mean()

    # SMA 20
    df["sma20"] = df["close"].rolling(window=sma_period).mean()

    # Intraday VWAP (reset per day)
    df["date_only"] = df.index.date
    df["cum_vol_price"] = df.groupby("date_only")["close"].transform(lambda x: (x * df.loc[x.index, "volume"]).cumsum())
    df["cum_vol"] = df.groupby("date_only")["volume"].transform(lambda x: x.cumsum())
    df["vwap"] = df["cum_vol_price"] / df["cum_vol"]
    df = df.drop(columns=["date_only", "cum_vol_price", "cum_vol"])

    return df

def get_entry_signal(df: pd.DataFrame, confirmation_candles=3):
    """
    Returns "CE", "PE", or None based on last N candles vs 9EMA & VWAP.
    """
    if len(df) < confirmation_candles + 5:
        return None

    last = df.iloc[-confirmation_candles:]

    above_ema = (last["close"] > last["ema9"]).all()
    below_ema = (last["close"] < last["ema9"]).all()

    above_vwap = (last["close"] > last["vwap"]).all()
    below_vwap = (last["close"] < last["vwap"]).all()

    if above_ema and above_vwap:
        return "CE"
    elif below_ema and below_vwap:
        return "PE"
    else:
        return None

def get_exit_signal(position_type: str, df: pd.DataFrame):
    """
    Exit when 2 candles close beyond SMA20 against direction.
    CE: 2 closes below sma20
    PE: 2 closes above sma20
    """
    if len(df) < 5:
        return False

    last2 = df.iloc[-2:]
    if position_type == "CE":
        cond = (last2["close"] < last2["sma20"]).all()
        return bool(cond)
    elif position_type == "PE":
        cond = (last2["close"] > last2["sma20"]).all()
        return bool(cond)
    else:
        return False

def update_trailing_sl(position_type: str, df: pd.DataFrame, current_sl: float | None, lookback=7):
    """
    Simple swing-based trailing SL on FUTURES close prices.
    For CE: SL trails up to the most recent swing low (over last N candles).
    For PE: SL trails down to the most recent swing high.
    """
    if len(df) < lookback:
        return current_sl

    recent = df.iloc[-lookback:]

    if position_type == "CE":
        # Trailing SL = max of previous SL and min of last few lows
        swing_low = recent["low"].min()
        if current_sl is None:
            return swing_low
        else:
            return max(current_sl, swing_low)  # never loosen SL
    elif position_type == "PE":
        swing_high = recent["high"].max()
        if current_sl is None:
            return swing_high
        else:
            return min(current_sl, swing_high)
    return current_sl

# ===================== Backtest Core =====================

def backtest(
    df_fut: pd.DataFrame,
    df_ce: pd.DataFrame,
    df_pe: pd.DataFrame,
    ema_period=9,
    sma_period=20,
    confirmation_candles=3,
    days=3,
    logger=None,
    explain=False,
    start_time=(9, 20),
    end_time=(15, 15),
    trailing_sl_lookback=7,
):
    """
    Backtest the 9EMA + VWAP + 20SMA strategy.
    
    Entry:
    - CE: Last N candles all close above 9EMA AND above VWAP
    - PE: Last N candles all close below 9EMA AND below VWAP
    
    Exit:
    - CE: 2 candles close below SMA20
    - PE: 2 candles close above SMA20
    - Trailing stop loss (swing-based)
    """

    # Cut to recent window
    cutoff = df_fut.index.max() - pd.Timedelta(days=days+1)
    df_fut = df_fut[df_fut.index >= cutoff].copy()
    df_ce = df_ce[df_ce.index >= cutoff].copy()
    df_pe = df_pe[df_pe.index >= cutoff].copy()

    # Compute indicators on futures
    df_fut = compute_indicators(df_fut, ema_period=ema_period, sma_period=sma_period)

    # Align option prices to futures timeframe (forward fill)
    df_ce_aligned = df_ce["close"].reindex(df_fut.index, method='ffill')
    df_pe_aligned = df_pe["close"].reindex(df_fut.index, method='ffill')

    # ---------- iterate bars to simulate trades ----------
    trades = []
    in_pos = False
    position_type = None  # "CE" or "PE"
    entry_px = None
    entry_time = None
    trailing_sl_fut = None
    entry_fut_price = None

    for t, row in df_fut.iterrows():
        # Trading window: 9:20 AM to 15:15 PM
        if t.hour < start_time[0] or (t.hour == start_time[0] and t.minute < start_time[1]):
            continue
        if (t.hour == end_time[0] and t.minute >= end_time[1]) or t.hour > end_time[0]:
            # Auto square-off at end time
            if in_pos:
                if position_type == "CE":
                    exit_px = df_ce_aligned.loc[t] if pd.notna(df_ce_aligned.loc[t]) else entry_px
                else:
                    exit_px = df_pe_aligned.loc[t] if pd.notna(df_pe_aligned.loc[t]) else entry_px
                reason = f"Auto square-off at {end_time[0]}:{end_time[1]:02d}"
                pnl = (exit_px / entry_px - 1.0) * 100.0
                trades.append({
                    "entry_time": entry_time,
                    "entry_price": entry_px,
                    "exit_time": t,
                    "exit_price": exit_px,
                    "pnl_pct": pnl,
                    "reason": reason,
                    "position_type": position_type
                })
                if logger:
                    logger.info(f"AUTO SQUARE-OFF @ {t} price={exit_px:.2f} reason={reason} pnl={pnl:+.2f}%")
                in_pos = False
                position_type = None
                entry_px = entry_time = entry_fut_price = trailing_sl_fut = None
            continue

        # Get current futures price
        current_fut_price = float(row["close"])
        
        # Get current option prices
        current_ce_price = df_ce_aligned.loc[t] if pd.notna(df_ce_aligned.loc[t]) else np.nan
        current_pe_price = df_pe_aligned.loc[t] if pd.notna(df_pe_aligned.loc[t]) else np.nan

        if not in_pos:
            # Look for fresh entry
            signal = get_entry_signal(df_fut.loc[:t], confirmation_candles=confirmation_candles)
            
            if explain and signal:
                last_n = df_fut.loc[:t].iloc[-confirmation_candles:]
                above_ema = (last_n["close"] > last_n["ema9"]).all()
                below_ema = (last_n["close"] < last_n["ema9"]).all()
                above_vwap = (last_n["close"] > last_n["vwap"]).all()
                below_vwap = (last_n["close"] < last_n["vwap"]).all()
                print(f"📊 {t.strftime('%H:%M')} | Entry signal: {signal} | Above EMA9: {above_ema}, Above VWAP: {above_vwap}, Below EMA9: {below_ema}, Below VWAP: {below_vwap}")
            
            if signal == "CE" and pd.notna(current_ce_price):
                in_pos = True
                position_type = "CE"
                entry_px = float(current_ce_price)
                entry_time = t
                entry_fut_price = current_fut_price
                trailing_sl_fut = None
                
                if logger:
                    logger.info(f"BUY CE @ {t} price={entry_px:.2f} | FUT={current_fut_price:.2f}")
                if explain:
                    print(f"✅ BUY CE @ {t.strftime('%H:%M')} | Option={entry_px:.2f} | FUT={current_fut_price:.2f}")
            elif signal == "PE":
                if pd.notna(current_pe_price):
                    in_pos = True
                    position_type = "PE"
                    entry_px = float(current_pe_price)
                    entry_time = t
                    entry_fut_price = current_fut_price
                    trailing_sl_fut = None
                    
                    if logger:
                        logger.info(f"BUY PE @ {t} price={entry_px:.2f} | FUT={current_fut_price:.2f}")
                    if explain:
                        print(f"✅ BUY PE @ {t.strftime('%H:%M')} | Option={entry_px:.2f} | FUT={current_fut_price:.2f}")
                elif explain:
                    print(f"⚠️  PE signal detected but PE option price not available (PE data may be missing)")
        else:
            # Manage existing position
            # Update trailing SL
            trailing_sl_fut = update_trailing_sl(position_type, df_fut.loc[:t], trailing_sl_fut, lookback=trailing_sl_lookback)
            
            # Get current option price
            if position_type == "CE":
                current_option_price = current_ce_price
            else:
                current_option_price = current_pe_price
            
            if pd.isna(current_option_price):
                continue  # Skip if option price not available
            
            current_option_price = float(current_option_price)
            current_pnl = (current_option_price / entry_px - 1.0) * 100.0
            
            should_exit = False
            exit_reason = ""
            
            # Check exit due to SMA20 invalidation
            if get_exit_signal(position_type, df_fut.loc[:t]):
                should_exit = True
                exit_reason = f"SMA20_exit ({position_type})"
            # Check exit due to trailing SL
            elif trailing_sl_fut is not None:
                if position_type == "CE" and current_fut_price < trailing_sl_fut:
                    should_exit = True
                    exit_reason = f"Trailing_SL_CE (FUT={current_fut_price:.2f} < SL={trailing_sl_fut:.2f})"
                elif position_type == "PE" and current_fut_price > trailing_sl_fut:
                    should_exit = True
                    exit_reason = f"Trailing_SL_PE (FUT={current_fut_price:.2f} > SL={trailing_sl_fut:.2f})"
            
            if should_exit:
                exit_px = current_option_price
                pnl = (exit_px / entry_px - 1.0) * 100.0
                trades.append({
                    "entry_time": entry_time,
                    "entry_price": entry_px,
                    "exit_time": t,
                    "exit_price": exit_px,
                    "pnl_pct": pnl,
                    "reason": exit_reason,
                    "position_type": position_type
                })
                
                if logger:
                    logger.info(f"EXIT {position_type} @ {t} price={exit_px:.2f} reason={exit_reason} pnl={pnl:+.2f}%")
                if explain:
                    print(f"❌ EXIT {position_type} @ {t.strftime('%H:%M')} | Option={exit_px:.2f} | PnL={pnl:+.2f}% | {exit_reason}")
                
                in_pos = False
                position_type = None
                entry_px = entry_time = entry_fut_price = trailing_sl_fut = None

    # Mark unrealized if still open
    if in_pos:
        last_t = df_fut.index[-1]
        if position_type == "CE":
            last_price = df_ce_aligned.loc[last_t] if pd.notna(df_ce_aligned.loc[last_t]) else entry_px
        else:
            last_price = df_pe_aligned.loc[last_t] if pd.notna(df_pe_aligned.loc[last_t]) else entry_px
        trades.append({
            "entry_time": entry_time,
            "entry_price": entry_px,
            "exit_time": last_t,
            "exit_price": last_price,
            "pnl_pct": (last_price/entry_px - 1.0) * 100.0,
            "reason": "EOD_MARK",
            "position_type": position_type
        })

    # Summary
    n_trades = len(trades)
    wins = sum(1 for tr in trades if tr["pnl_pct"] > 0)
    winrate = (wins / n_trades * 100.0) if n_trades else 0.0
    avg_pnl = float(np.mean([tr["pnl_pct"] for tr in trades])) if trades else 0.0
    ce_trades = sum(1 for tr in trades if tr.get("position_type") == "CE")
    pe_trades = sum(1 for tr in trades if tr.get("position_type") == "PE")

    result_df = pd.DataFrame(trades)
    return {
        "trades": n_trades,
        "winrate": winrate,
        "avg_pnl": avg_pnl,
        "ce_trades": ce_trades,
        "pe_trades": pe_trades,
        "details": result_df
    }

# ===================== CLI =====================

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="use Kite historical_data")
    ap.add_argument("--fut-token", type=int, help="instrument_token of the futures contract")
    ap.add_argument("--fut-symbol", type=str, help='EXCHANGE:TRADINGSYMBOL for futures (e.g., NFO:NIFTY25DECFUT)')
    ap.add_argument("--ce-token", type=int, help="instrument_token of the CE option")
    ap.add_argument("--ce-symbol", type=str, help='EXCHANGE:TRADINGSYMBOL for CE option')
    ap.add_argument("--pe-token", type=int, help="instrument_token of the PE option")
    ap.add_argument("--pe-symbol", type=str, help='EXCHANGE:TRADINGSYMBOL for PE option')
    ap.add_argument("--days", type=int, default=3, help="lookback trading days (approx.)")
    ap.add_argument("--api-key", type=str)
    ap.add_argument("--access-token", type=str)
    ap.add_argument("--explain", action="store_true", help="print breakdown")
    ap.add_argument("--ema-period", type=int, default=9, help="EMA period (default: 9)")
    ap.add_argument("--sma-period", type=int, default=20, help="SMA period (default: 20)")
    ap.add_argument("--confirmation-candles", type=int, default=3, help="Number of confirmation candles (default: 3)")
    ap.add_argument("--trailing-sl-lookback", type=int, default=7, help="Lookback for trailing SL (default: 7)")
    args = ap.parse_args()

    log = setup_logger("logs", name="backtest_9ema_vwap")
    cfg = toml.load("config.toml") if os.path.exists("config.toml") else {}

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
        
        # Resolve tokens
        if args.fut_token:
            fut_token = args.fut_token
        elif args.fut_symbol:
            fut_token = resolve_token_from_symbol(kite, args.fut_symbol)
            print(f"Resolved FUT token: {fut_token}")
        else:
            raise SystemExit("Provide --fut-token or --fut-symbol in --live mode.")
        
        if args.ce_token:
            ce_token = args.ce_token
        elif args.ce_symbol:
            ce_token = resolve_token_from_symbol(kite, args.ce_symbol)
            print(f"Resolved CE token: {ce_token}")
        else:
            raise SystemExit("Provide --ce-token or --ce-symbol in --live mode.")
        
        # PE is optional - if not provided, only CE trades will be executed
        pe_token = None
        if args.pe_token:
            pe_token = args.pe_token
        elif args.pe_symbol:
            pe_token = resolve_token_from_symbol(kite, args.pe_symbol)
            print(f"Resolved PE token: {pe_token}")
        else:
            print("⚠️  PE option not provided. Strategy will only trade CE positions.")
        
        # Fetch data
        print("\n=== Fetching Futures data ===")
        df_fut = live_bars_by_token(kite, fut_token, days=args.days)
        print("\n=== Fetching CE option data ===")
        df_ce = live_bars_by_token(kite, ce_token, days=args.days)
        
        if pe_token:
            print("\n=== Fetching PE option data ===")
            df_pe = live_bars_by_token(kite, pe_token, days=args.days)
        else:
            print("\n⚠️  No PE data - creating dummy PE DataFrame (will not trade PE)")
            # Create dummy PE data that will never trigger trades
            df_pe = pd.DataFrame(index=df_ce.index)
            df_pe["close"] = np.nan
    else:
        # Dummy data
        df_fut = dummy_bars(n=400)
        df_ce = dummy_bars(n=400)
        df_pe = dummy_bars(n=400)
        # Scale option prices relative to futures
        df_ce["close"] = df_fut["close"] * 0.01 + np.random.randn(len(df_fut)) * 5
        df_pe["close"] = df_fut["close"] * 0.01 + np.random.randn(len(df_fut)) * 5

    # Run backtest
    res = backtest(
        df_fut=df_fut,
        df_ce=df_ce,
        df_pe=df_pe,
        ema_period=args.ema_period,
        sma_period=args.sma_period,
        confirmation_candles=args.confirmation_candles,
        days=args.days,
        logger=log,
        explain=args.explain,
        start_time=(9, 20),
        end_time=(15, 15),
        trailing_sl_lookback=args.trailing_sl_lookback
    )

    print("\n===== BACKTEST SUMMARY =====")
    print(f"Total Trades: {res['trades']}")
    print(f"CE Trades: {res['ce_trades']}")
    print(f"PE Trades: {res['pe_trades']}")
    print(f"Win Rate: {res['winrate']:.1f}%")
    print(f"Avg PnL per Trade: {res['avg_pnl']:+.2f}%")
    if not res["details"].empty:
        print("\nTrade Details:")
        print(res["details"].to_string(index=False))
        csv_path = "logs/backtest_9ema_vwap_trades.csv"
        os.makedirs("logs", exist_ok=True)
        res["details"].to_csv(csv_path, index=False)
        print(f"\nTrade details saved to {csv_path}")
    else:
        print("No completed trades in the lookback window.")

