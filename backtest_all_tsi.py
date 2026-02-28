# backtest_all_tsi.py - Test all TSI parameter combinations
import argparse, os, toml, pandas as pd, numpy as np, time
from strategies.tv_angles_strategy import TvAnglesParams, compute_signals, _ema_pine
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
    Pull ~N market days of 5m candles (with extra buffer so EMAs stabilize).
    Kite API has 100-day limit, so we'll fetch maximum available data.
    """
    # Kite API limit is 100 days, so cap at 90 days to be safe
    max_days = min(days, 90)
    
    to_dt = pd.Timestamp.now(tz="Asia/Kolkata").to_pydatetime()
    from_dt = (pd.Timestamp.now(tz="Asia/Kolkata") - pd.Timedelta(days=max_days)).to_pydatetime()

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
            # Try with 30 days if 90 days fails
            print("90 days failed, trying 30 days...")
            from_dt = (pd.Timestamp.now(tz="Asia/Kolkata") - pd.Timedelta(days=30)).to_pydatetime()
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

def compute_tsi_with_params(close: np.ndarray, tsi_long: int, tsi_short: int, tsi_siglen: int) -> tuple:
    """
    Calculate TSI with custom parameters.
    Returns: (tsi, tsi_signal, tsi_diff)
    """
    # Price change (momentum) - uses previous bar's close
    close_series = pd.Series(close)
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
    
    # TSI difference
    tsi_diff = tsi - tsi_signal
    
    return tsi, tsi_signal, tsi_diff

# ===================== Backtest Core =====================

def backtest_all_tsi(
    df: pd.DataFrame,
    params: TvAnglesParams,
    days=3,
    explain=False,
    skip_backtest=False,
    min_long=2,
    max_long=50,
    min_short=2,
    max_short=50,
    min_siglen=2,
    max_siglen=50
):
    """
    Test all TSI parameter combinations and export to Excel.
    Tests combinations of:
    - tsi_long: min_long to max_long
    - tsi_short: min_short to max_short (where short < long)
    - tsi_siglen: min_siglen to max_siglen
    """

    # Cut to recent window (we fetched extra warm-up already)
    cutoff = df.index.max() - pd.Timedelta(days=days+1)
    df = df[df.index >= cutoff].copy()

    # Get base indicators (for reference)
    sig = compute_signals(df[["close","is_confirmed"]].copy(), params)
    
    # Join OHLC safely
    extra_cols = [c for c in ["open","high","low","close"] if c not in sig.columns]
    out = sig.join(df[extra_cols], how="left")
    
    close = out["close"].values
    
    # Generate all TSI parameter combinations
    print("📊 Generating TSI parameter combinations...")
    tsi_combinations = []
    
    # Test all combinations where short < long
    for tsi_long in range(min_long, max_long + 1):
        for tsi_short in range(min_short, min(tsi_long, max_short + 1)):  # short must be < long
            for tsi_siglen in range(min_siglen, max_siglen + 1):
                tsi_combinations.append((tsi_long, tsi_short, tsi_siglen))
    
    print(f"🔢 Testing {len(tsi_combinations)} TSI parameter combinations...")
    print(f"   Long: {min_long}-{max_long}, Short: {min_short}-{max_short}, Signal: {min_siglen}-{max_siglen}")
    
    # Calculate TSI for all combinations
    print("📈 Calculating TSI for all combinations...")
    tsi_data = {}
    start_time = time.time()
    
    for idx, (tsi_long, tsi_short, tsi_siglen) in enumerate(tsi_combinations):
        if (idx + 1) % 1000 == 0:
            elapsed = time.time() - start_time
            print(f"   Progress: {idx + 1}/{len(tsi_combinations)} ({elapsed:.1f}s)")
        
        col_name = f"tsi_diff_{tsi_long}_{tsi_short}_{tsi_siglen}"
        try:
            tsi, tsi_signal, tsi_diff = compute_tsi_with_params(close, tsi_long, tsi_short, tsi_siglen)
            tsi_data[col_name] = tsi_diff
        except Exception as e:
            # If calculation fails, fill with NaN
            tsi_data[col_name] = np.full(len(close), np.nan)
    
    elapsed = time.time() - start_time
    print(f"✅ Calculated {len(tsi_combinations)} TSI combinations in {elapsed:.1f}s")
    
    # Add all TSI diff columns to output
    tsi_df = pd.DataFrame(tsi_data, index=out.index)
    out = pd.concat([out, tsi_df], axis=1)
    
    print(f"✅ Added {len(tsi_combinations)} TSI diff columns")
    
    # Export to Excel with multiple sheets (split TSI diffs across sheets)
    if explain or skip_backtest:
        excel_path = "logs/backtest_tsi_all_combinations.xlsx"
        try:
            excel_start_time = time.time()
            print(f"\n📊 Starting Excel export to {excel_path}...")
            
            # Get all TSI diff columns
            tsi_diff_cols = [col for col in out.columns if col.startswith('tsi_diff_')]
            print(f"📊 Found {len(tsi_diff_cols)} TSI diff columns to export...")
            
            # Excel has a limit of 16,384 columns per sheet
            # Using 5,000 per sheet for faster finalization
            MAX_COLS_PER_SHEET = 5000
            
            num_sheets = 0
            with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
                # Split TSI diffs across multiple sheets
                if len(tsi_diff_cols) > 0:
                    num_sheets = (len(tsi_diff_cols) + MAX_COLS_PER_SHEET - 1) // MAX_COLS_PER_SHEET
                    print(f"📑 Will split into {num_sheets} sheet(s) (max {MAX_COLS_PER_SHEET} columns per sheet)")
                    
                    for sheet_num in range(num_sheets):
                        start_idx = sheet_num * MAX_COLS_PER_SHEET
                        end_idx = min(start_idx + MAX_COLS_PER_SHEET, len(tsi_diff_cols))
                        sheet_cols = tsi_diff_cols[start_idx:end_idx]
                        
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
                    print("  ⚠️ No TSI diff columns found")
                
                # Finalize the Excel file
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
            print(f"   Total columns: {len(tsi_diff_cols)} TSI diffs")
            print(f"   Number of sheets: {num_sheets}")
            print(f"   File size: {file_size:.1f} MB")
            print(f"   Finalization took: {finalize_time:.1f} seconds")
            print(f"   Total export time: {excel_time/60:.1f} minutes")
            
        except PermissionError as e:
            print(f"\n❌ PermissionError: Could not save Excel file (file may be open in Excel)")
            print(f"   Error details: {e}")
        except Exception as e:
            print(f"\n❌ Error saving Excel file:")
            print(f"   Error type: {type(e).__name__}")
            print(f"   Error message: {e}")
            import traceback
            print("\n   Full traceback:")
            traceback.print_exc()
    
    # Save CSV as well
    os.makedirs("logs", exist_ok=True)
    try:
        out.to_csv("logs/backtest_tsi_all_combinations.csv")
        print("\n✅ Saved CSV data to logs/backtest_tsi_all_combinations.csv")
    except PermissionError:
        print("\n⚠️ Could not save CSV (file may be open). Continuing...")
    except Exception as e:
        print(f"\n⚠️ Error saving CSV: {e}. Continuing...")
    
    return out

# ===================== CLI =====================

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="use Kite historical_data")
    ap.add_argument("--token", type=int, help="instrument_token of the option")
    ap.add_argument("--symbol", type=str, help='EXCHANGE:TRADINGSYMBOL (e.g., NFO:NIFTY25O0725000PE)')
    ap.add_argument("--days", type=int, default=3, help="lookback trading days (approx.)")
    ap.add_argument("--api-key", type=str)
    ap.add_argument("--access-token", type=str)
    ap.add_argument("--explain", action="store_true", help="export TSI data to Excel")
    ap.add_argument("--skip-backtest", action="store_true", help="Skip backtest, only export TSI data to Excel")
    ap.add_argument("--min-long", type=int, default=2, help="Minimum TSI long period (default: 2)")
    ap.add_argument("--max-long", type=int, default=50, help="Maximum TSI long period (default: 50)")
    ap.add_argument("--min-short", type=int, default=2, help="Minimum TSI short period (default: 2)")
    ap.add_argument("--max-short", type=int, default=50, help="Maximum TSI short period (default: 50)")
    ap.add_argument("--min-siglen", type=int, default=2, help="Minimum TSI signal length (default: 2)")
    ap.add_argument("--max-siglen", type=int, default=50, help="Maximum TSI signal length (default: 50)")
    args = ap.parse_args()

    log = setup_logger("logs", name="backtest_tsi")
    cfg = toml.load("config.toml") if os.path.exists("config.toml") else {}

    params = TvAnglesParams(
        slopeBars=cfg.get("tv", {}).get("slopeBars", 5),
        pctScale=cfg.get("tv", {}).get("pctScale", 100.0),
        rsiLen=cfg.get("tv", {}).get("rsiLen", 14),
        rsiPtsAt45=cfg.get("tv", {}).get("rsiPtsAt45", 1.0),
        buyAngle10=cfg.get("tv", {}).get("buyAngle10", 25.0),
        buyAngle20=cfg.get("tv", {}).get("buyAngle20", 10.0),
        buyAngleRSI=cfg.get("tv", {}).get("buyAngleRSI", 45.0),
        exitAngle20=cfg.get("tv", {}).get("exitAngle20", 10.0),
        confirmClose=True,
    )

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
        df = live_bars_5m_by_token(kite, token, days=args.days)
    else:
        df = dummy_bars_5m(n=840)

    # run TSI combination analysis
    result = backtest_all_tsi(
        df=df,
        params=params,
        days=args.days,
        explain=args.explain or args.skip_backtest,
        skip_backtest=args.skip_backtest,
        min_long=args.min_long,
        max_long=args.max_long,
        min_short=args.min_short,
        max_short=args.max_short,
        min_siglen=args.min_siglen,
        max_siglen=args.max_siglen
    )

    print("\n✅ TSI combination analysis complete!")
    print(f"   All TSI diff combinations exported to logs/backtest_tsi_all_combinations.xlsx")
    print(f"   CSV backup saved to logs/backtest_tsi_all_combinations.csv")







