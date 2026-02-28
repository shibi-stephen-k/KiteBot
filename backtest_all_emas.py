
# backtest_single_option.py
import argparse, os, toml, pandas as pd, numpy as np, time
from strategies.tv_angles_strategy import TvAnglesParams, compute_signals
from core.utils import setup_logger

# ===================== Providers =====================

def dummy_bars_3m(n=1400):
    """Synthetic 3m candles for quick sanity runs."""
    idx = pd.date_range(end=pd.Timestamp.now(), periods=n, freq="3min")
    base = 160.0
    close = base + np.cumsum(np.random.randn(n)) * 0.8
    high  = close * (1 + 0.003)
    low   = close * (1 - 0.003)
    open_ = pd.Series(close).shift(1).fillna(close[0]).values
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)
    df["is_confirmed"] = True
    return df

def live_bars_3m_by_token(kite, instrument_token: int, days: int = 3):
    """
    Pull ~N market days of 3m candles (with extra buffer so EMAs stabilize).
    Kite API has 100-day limit, so we'll fetch maximum available data.
    """
    # Kite API limit is 100 days, so cap at 90 days to be safe
    max_days = min(days, 90)
    
    to_dt = pd.Timestamp.now(tz="Asia/Kolkata").to_pydatetime()
    from_dt = (pd.Timestamp.now(tz="Asia/Kolkata") - pd.Timedelta(days=max_days)).to_pydatetime()

    print(f"Fetching 3-minute data from {from_dt.strftime('%Y-%m-%d')} to {to_dt.strftime('%Y-%m-%d')} (max {max_days} days)")

    try:
        candles = kite.historical_data(
            instrument_token=instrument_token,
            from_date=from_dt,
            to_date=to_dt,
            interval="3minute",  # 3-minute interval
            continuous=False,
            oi=False,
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
                interval="3minute",  # 3-minute interval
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
    for c in ("open","high","low","close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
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

# ===================== Backtest Core =====================

def backtest(
    df: pd.DataFrame,
    params: TvAnglesParams,
    price_band=(130.0, 200.0),
    minBuyDiffPct=1.5,          # OLD LIVE GUARD: must be >= this to enter
    ratchet_arm_pct=2.0,        # once ever >= this after entry -> armed
    ratchet_unarmed_exit=1.75,  # if not armed yet, exit when diff < this (matches entry threshold)
    ratchet_armed_exit=1.75,    # if armed, exit when diff < this (matches entry threshold)
    tp_pct=10.0,                # emulate intrabar TP with HIGH
    days=3,
    logger=None,
    explain=False,
    strategy="15_30",
    skip_backtest=False
):
    """
    Match main_tv_stateful 15/30 EMA strategy:

    ENTRY (confirmed close):
    - 15/30 EMA diff > 0.9% AND fresh lookback (was < 0.9% in last 3 candles)

    EXIT:
    - 10% profit target OR
    - 15/30 EMA diff < 0.7%
    """

    # Cut to recent window (we fetched extra warm-up already)
    cutoff = df.index.max() - pd.Timedelta(days=days+1)
    df = df[df.index >= cutoff].copy()

    # Indicators
    sig = compute_signals(df[["close","is_confirmed"]].copy(), params)

    # Join OHLC safely
    extra_cols = [c for c in ["open","high","low","close"] if c not in sig.columns]
    out = sig.join(df[extra_cols], how="left")

    # Diff per your live file (ema10-ema20)/ema10 * 100
    out["diff_pct"] = (out["ema10"] - out["ema20"]) / out["ema10"] * 100.0
    
    # Key EMA diffs for refined logic
    out["diff_2_9"] = (out["ema2"] - out["ema9"]) / out["ema2"] * 100.0   # 2/9 EMA diff for analysis
    out["diff_5_9"] = (out["ema5"] - out["ema9"]) / out["ema5"] * 100.0  # Key diff for new logic
    out["diff_5_13"] = (out["ema5"] - out["ema13"]) / out["ema5"] * 100.0  # 5/13 EMA diff for testing
    out["diff_5_20"] = (out["ema5"] - out["ema20"]) / out["ema5"] * 100.0  # 5/20 EMA diff for analysis
    out["diff_7_30"] = (out["ema7"] - out["ema30"]) / out["ema7"] * 100.0  # 7/30 EMA diff
    out["diff_pct_x2"] = out["diff_pct"] * 2.0  # diff_pct multiplied by 2 for comparison
    
    # Add ALL EMA combinations from 2-3 to 499-500 (total combinations)
    print("📊 Calculating all EMA combinations (2-3 to 499-500)...")
    ema_combinations = []
    for first in range(2, 500):
        for second in range(first + 1, 501):
            ema_combinations.append((first, second))
    
    print(f"🔢 Adding {len(ema_combinations)} EMA diff combinations...")
    
    # Pre-calculate all required EMAs first (batch approach for performance)
    from strategies.tv_angles_strategy import _ema_pine
    close = out["close"].values
    
    # Get unique EMA periods needed
    unique_ema_periods = set()
    for ema1, ema2 in ema_combinations:
        unique_ema_periods.add(ema1)
        unique_ema_periods.add(ema2)
    unique_ema_periods = sorted(unique_ema_periods)
    
    print(f"📈 Calculating {len(unique_ema_periods)} unique EMA periods...")
    ema_dict = {}
    for period in unique_ema_periods:
        if f"ema{period}" not in out.columns:
            ema_dict[period] = _ema_pine(close, period)
        else:
            ema_dict[period] = out[f"ema{period}"].values
    
    # Batch create all diff columns
    print(f"📊 Creating {len(ema_combinations)} diff columns in batch...")
    diff_data = {}
    for ema1, ema2 in ema_combinations:
        col_name = f"diff_{ema1}_{ema2}"
        ema_fast = ema_dict[ema1]
        ema_slow = ema_dict[ema2]
        with np.errstate(divide='ignore', invalid='ignore'):
            diff_data[col_name] = (ema_fast - ema_slow) / ema_fast * 100.0
    
    # Add EMA columns that don't exist yet
    new_ema_cols = {}
    for period, ema_values in ema_dict.items():
        if f"ema{period}" not in out.columns:
            new_ema_cols[f"ema{period}"] = ema_values
    
    # Concatenate all new columns at once (much more efficient)
    if new_ema_cols or diff_data:
        new_df = pd.DataFrame({**new_ema_cols, **diff_data}, index=out.index)
        out = pd.concat([out, new_df], axis=1)
    
    print(f"✅ Added {len(ema_combinations)} EMA diff columns")

    # NEW 15/30 EMA STRATEGY (NO PRICE BAND FILTER)
    # Calculate 15/30 EMA diff
    out["diff_15_30"] = (out["ema15"] - out["ema30"]) / out["ema15"] * 100.0
    
    # Primary condition: 15/30 EMA diff > 0.9%
    out["cond_diff_15_30"] = out["diff_15_30"] > 0.9
    
    # Fresh lookback: 15/30 EMA was below 0.9% in any of last 3 candles
    # Use rolling window with vectorized apply for performance
    out["prev_diff_15_30_cumulative"] = out["diff_15_30"].rolling(window=3, min_periods=1).apply(lambda x: (x < 0.9).any(), raw=True)
    
    # SINGLE BUY RULE: 15/30 EMA diff > 0.9% with fresh lookback
    out["BUY_RULE"] = out["cond_diff_15_30"] & out["prev_diff_15_30_cumulative"]

    # Always export Excel if explain is True or skip_backtest is True
    export_excel = explain or skip_backtest
    
    if export_excel:
        print("\n---- CONDITION COUNTS (last window) ----")
        print(f"diff_15_30 > 0.9%: {int(out['cond_diff_15_30'].sum())}")
        print(f"fresh lookback 15_30 (3 candles): {int(out['prev_diff_15_30_cumulative'].sum())}")
        print(f"15/30 BUY RULE: {int(out['BUY_RULE'].sum())}")

        near = out[
            out["BUY_RULE"] |
            (out["diff_15_30"] > 0.5)
        ][[
            "close","ema15","ema30",
            "ang10","ang20","rsiAng","diff_pct","diff_15_30",
            "cond_diff_15_30","prev_diff_15_30_cumulative",
            "BUY_RULE"
        ]].tail(15)

        print("\n---- LAST NEAR-SIGNAL ROWS ----")
        if near.empty:
            print("(none)")
        else:
            with pd.option_context('display.width', 200, 'display.max_columns', 200):
                print(near)

        os.makedirs("logs", exist_ok=True)
        
        # Save CSV first (always)
        try:
            out.to_csv("logs/backtest_debug.csv")
            print("\nSaved full debug data to logs/backtest_debug.csv")
        except PermissionError:
            print("\n⚠️ Could not save debug CSV (file may be open in Excel/another program). Continuing...")
        except Exception as e:
            print(f"\n⚠️ Error saving debug CSV: {e}. Continuing...")
        
        # Export to Excel with multiple sheets (split EMA diffs across sheets)
        excel_path = "logs/backtest_debug.xlsx"
        try:
            excel_start_time = time.time()
            print(f"\n📊 Starting Excel export to {excel_path}...")
            
            # Get all EMA diff columns
            ema_diff_cols = [col for col in out.columns if col.startswith('diff_') and '_' in col]
            print(f"📊 Found {len(ema_diff_cols)} EMA diff columns to export...")
            
            # Excel has a limit of 16,384 columns per sheet
            # Using 5,000 per sheet for faster finalization (less memory pressure)
            MAX_COLS_PER_SHEET = 5000
            
            num_sheets = 0
            with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
                # Split EMA diffs across multiple sheets
                if len(ema_diff_cols) > 0:
                    num_sheets = (len(ema_diff_cols) + MAX_COLS_PER_SHEET - 1) // MAX_COLS_PER_SHEET
                    print(f"📑 Will split into {num_sheets} sheet(s) (max {MAX_COLS_PER_SHEET} columns per sheet)")
                    
                    for sheet_num in range(num_sheets):
                        start_idx = sheet_num * MAX_COLS_PER_SHEET
                        end_idx = min(start_idx + MAX_COLS_PER_SHEET, len(ema_diff_cols))
                        sheet_cols = ema_diff_cols[start_idx:end_idx]
                        
                        sheet_name = f"Sheet_{sheet_num + 1}"
                        print(f"  📝 Writing sheet '{sheet_name}' with {len(sheet_cols)} columns (indices {start_idx + 1}-{end_idx})...")
                        
                        # Include 'close' and index for reference
                        sheet_data = out[['close'] + sheet_cols].copy()
                        if hasattr(sheet_data.index, 'tz') and sheet_data.index.tz is not None:
                            sheet_data.index = sheet_data.index.tz_localize(None)
                        
                        sheet_start_time = time.time()
                        sheet_data.to_excel(writer, sheet_name=sheet_name, index=True)
                        sheet_time = time.time() - sheet_start_time
                        print(f"  ✅ Sheet '{sheet_name}' written successfully ({sheet_time:.1f}s)")
                else:
                    print("  ⚠️ No EMA diff columns found")
                
                # Finalize the Excel file (this happens when exiting the with block)
                # Estimate: ~0.5-1 minute per sheet for large datasets
                estimated_minutes = num_sheets * 0.75
                print(f"\n💾 Finalizing Excel file...")
                print(f"   Estimated time: {estimated_minutes:.1f}-{estimated_minutes*1.5:.1f} minutes ({num_sheets} sheets)")
                print(f"   Please wait, DO NOT close the program...")
                finalize_start = time.time()
            
            # ExcelWriter finalization happens here (outside the with block)
            finalize_time = time.time() - finalize_start
            excel_time = time.time() - excel_start_time
            file_size = os.path.getsize(excel_path) / (1024*1024)
            print(f"✅ Excel file saved successfully: {excel_path}")
            print(f"   Total columns: {len(ema_diff_cols)} EMA diffs")
            print(f"   Number of sheets: {num_sheets}")
            print(f"   File size: {file_size:.1f} MB")
            print(f"   Finalization took: {finalize_time:.1f} seconds")
            print(f"   Total export time: {excel_time/60:.1f} minutes")
            
        except PermissionError as e:
            print(f"\n❌ PermissionError: Could not save Excel file (file may be open in Excel)")
            print(f"   Error details: {e}")
            print("   Continuing with backtest...")
        except Exception as e:
            print(f"\n❌ Error saving Excel file:")
            print(f"   Error type: {type(e).__name__}")
            print(f"   Error message: {e}")
            import traceback
            print("\n   Full traceback:")
            traceback.print_exc()
            print("\n   Continuing with backtest...")

    # ---------- iterate bars to simulate trades ----------
    print("\n🔄 Starting trade simulation...")
    buys, trades = [], []
    in_pos = False
    entry_px = None
    entry_time = None
    armed = False  # becomes True once diff >= ratchet_arm_pct after entry
    cooldown_until = None  # Track cooldown period after 10% profit

    for t, row in out.iterrows():
        # Auto square-off at 15:20 PM to prevent overnight positions (check this FIRST)
        if t.hour == 15 and t.minute >= 20 and in_pos:
            exit_px = float(row["close"])
            reason = "Auto square-off at 15:20"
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
            armed = False
            continue
            
        # Skip trades before 9:25 AM and after 15:00 PM
        if t.hour < 9 or (t.hour == 9 and t.minute < 25):
            continue
        if t.hour >= 15:
            continue
        d = float(row["diff_pct"]) if pd.notna(row["diff_pct"]) else np.nan

        # ENTRY (confirmed close) mirrors main_tv_stateful
        if not in_pos:
            # Check if we're in cooldown period
            if cooldown_until is not None and t <= cooldown_until:
                continue  # Skip entry during cooldown
            
            if bool(row["BUY_RULE"]):
                in_pos = True
                entry_px   = float(row["close"])
                entry_time = t
                armed      = (not np.isnan(d)) and (d >= ratchet_arm_pct)
                buys.append({"time": t, "price": entry_px})
                if logger:
                    logger.info(f"BUY @ {t} close={entry_px:.2f} diff={d:.2f}%")
            continue

        # EXIT LOGIC: Match main_tv_stateful exactly
        # 1) Profit target: 10%
        hit_tp = row["high"] >= entry_px * 1.10  # 10% profit target
        
        # 2) 15/30 EMA safety exit: diff < 0.7%
        diff_15_30 = float(row["diff_15_30"]) if pd.notna(row["diff_15_30"]) else np.nan
        safety_exit_15_30 = not np.isnan(diff_15_30) and diff_15_30 < 0.7

        if hit_tp or safety_exit_15_30:
            if hit_tp:
                exit_px = entry_px * 1.10  # 10% profit
                reason = "10% profit"
                # Set cooldown for 3 candles after 10% profit
                cooldown_until = t + pd.Timedelta(minutes=9)  # 3 candles * 3 minutes per candle
            elif safety_exit_15_30:
                exit_px = float(row["close"])
                reason = "diff_15_30<0.7%"
                # No cooldown for safety exits
                cooldown_until = None
            else:
                exit_px = float(row["close"])
                reason = "unknown_exit"
                cooldown_until = None
            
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
                logger.info(f"EXIT @ {t} price={exit_px:.2f} reason={trades[-1]['reason']} pnl={pnl:+.2f}%")
                if hit_tp:
                    logger.info(f"COOLDOWN until {cooldown_until} (3 candles)")
            in_pos = False
            entry_px = entry_time = None
            armed = False

    # mark unrealized if still open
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

    # summary
    n_buys = len(buys)
    n_trades = len(trades)
    wins = sum(1 for tr in trades if tr["pnl_pct"] > 0)
    winrate = (wins / n_trades * 100.0) if n_trades else 0.0
    avg_pnl = float(np.mean([tr["pnl_pct"] for tr in trades])) if trades else 0.0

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
    ap.add_argument("--band-min", type=float, default=130.0)
    ap.add_argument("--band-max", type=float, default=200.0)
    ap.add_argument("--minBuyDiff", type=float, default=None, help="entry diff gate; default from config or 1.5")
    ap.add_argument("--tp", type=float, default=None, help="TP% (default from config tv_exit.profit_take_pct or 10)")
    ap.add_argument("--api-key", type=str)
    ap.add_argument("--access-token", type=str)
    ap.add_argument("--explain", action="store_true", help="print breakdown and dump debug CSV")
    ap.add_argument("--skip-backtest", action="store_true", help="Skip trade simulation, only export EMA data to Excel")
    ap.add_argument("--strategy", choices=["15_30"], default="15_30",
                    help="Strategy to use: 15_30 (15/30 EMA only)")
    args = ap.parse_args()

    log = setup_logger("logs", name="backtest")
    cfg = toml.load("config.toml") if os.path.exists("config.toml") else {}

    params = TvAnglesParams(
        slopeBars=cfg.get("tv", {}).get("slopeBars", 5),
        pctScale=cfg.get("tv", {}).get("pctScale", 100.0),
        rsiLen=cfg.get("tv", {}).get("rsiLen", 14),
        rsiPtsAt45=cfg.get("tv", {}).get("rsiPtsAt45", 1.0),
        buyAngle10=cfg.get("tv", {}).get("buyAngle10", 25.0),
        buyAngle20=cfg.get("tv", {}).get("buyAngle20", 10.0),
        buyAngleRSI=cfg.get("tv", {}).get("buyAngleRSI", 45.0),
        exitAngle20=cfg.get("tv", {}).get("exitAngle20", 10.0),  # not used here
        confirmClose=True,  # entries use confirmed closes
    )

    # thresholds from config (mirror main_tv_stateful defaults)
    minBuyDiffCfg = cfg.get("tv", {}).get("minBuyDiffPct", 1.5)
    minBuyDiff = float(args.minBuyDiff) if args.minBuyDiff is not None else float(minBuyDiffCfg)
    tp_pct = float(args.tp) if args.tp is not None else float(cfg.get("tv_exit", {}).get("profit_take_pct", 10.0))

    # fetch candles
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
        df = live_bars_3m_by_token(kite, token, days=args.days)
    else:
        df = dummy_bars_3m(n=1400)  # 1400 = ~3 days of 3-minute candles (approx 140 candles per day * 3)

    # Set strategy based on argument
    strategy = args.strategy
    print(f"Using strategy: {strategy}")
    
    # run backtest
    res = backtest(
        df=df,
        params=params,
        price_band=(args.band_min, args.band_max),
        minBuyDiffPct=minBuyDiff,
        ratchet_arm_pct=2.0,
        ratchet_unarmed_exit=1.0,
        ratchet_armed_exit=2.0,
        tp_pct=tp_pct,
        days=args.days,
        logger=log,
        explain=args.explain or args.skip_backtest,  # Export Excel if explain or skip_backtest
        strategy=strategy,
        skip_backtest=args.skip_backtest
    )

    if not args.skip_backtest:
        print("\n===== BACKTEST SUMMARY =====")
        print(f"Buys: {res['buys']}")
        print(f"Trades (with exits): {res['trades']}")
        print(f"Win rate: {res['winrate']:.1f}%")
        print(f"Avg PnL per trade: {res['avg_pnl']:+.2f}%")
        if not res["details"].empty:
            print("\nTrade details:")
            print(res["details"].to_string(index=False))
            csv_path = "logs/backtest_trades.csv"
            os.makedirs("logs", exist_ok=True)
            res["details"].to_csv(csv_path, index=False)
            print(f"Trade details saved to {csv_path}")
        else:
            print("No completed trades in the lookback window.")
    else:
        print("\n✅ Export complete! All EMA diffs are in logs/backtest_debug.xlsx (split across multiple sheets)")
