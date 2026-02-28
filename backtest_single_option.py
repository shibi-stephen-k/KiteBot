# backtest_single_option.py - Clean EMA Strategy Backtest
import argparse, os, toml, pandas as pd, numpy as np
from strategies.tv_angles_strategy import TvAnglesParams, compute_signals, _rsi_pine, _ema_pine, _angle_from_ratio
from core.utils import setup_logger
from scipy.stats import norm
from math import log, sqrt, exp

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

def detect_contract_type(symbol: str) -> str:
    """
    Detect if the contract is NIFTY or SENSEX from the symbol.
    Returns 'NIFTY', 'SENSEX', or 'UNKNOWN'.
    """
    if not symbol:
        return 'UNKNOWN'
    symbol_upper = symbol.upper()
    if "NIFTY" in symbol_upper and "SENSEX" not in symbol_upper:
        return 'NIFTY'
    elif "SENSEX" in symbol_upper or "BFO" in symbol_upper:
        return 'SENSEX'
    return 'UNKNOWN'

def detect_option_type(symbol: str) -> str:
    """
    Detect if the option is CE (Call) or PE (Put) from the symbol.
    Returns 'CE', 'PE', or 'UNKNOWN'.
    """
    if not symbol:
        return 'UNKNOWN'
    symbol_upper = symbol.upper()
    # Check if symbol ends with CE or PE
    if symbol_upper.endswith('CE'):
        return 'CE'
    elif symbol_upper.endswith('PE'):
        return 'PE'
    # Also check if CE/PE appears in the symbol (for formats like NIFTY25OCT26150CE)
    if 'CE' in symbol_upper and 'PE' not in symbol_upper:
        return 'CE'
    elif 'PE' in symbol_upper and 'CE' not in symbol_upper:
        return 'PE'
    return 'UNKNOWN'

def get_expiry_date_from_symbol(kite, symbol: str):
    """
    Get expiry date from option symbol by looking up in instruments.
    Returns expiry date as datetime.date or None.
    """
    try:
        if not kite or not symbol or ":" not in symbol:
            return None
        exch, tsym = symbol.split(":", 1)
        instruments = kite.instruments()
        for r in instruments:
            if r.get("exchange") == exch and r.get("tradingsymbol") == tsym:
                expiry = r.get("expiry")
                if expiry:
                    if isinstance(expiry, str):
                        return pd.to_datetime(expiry).date()
                    return expiry
        return None
    except Exception:
        return None

def get_option_parameters_from_symbol(kite, symbol: str):
    """
    Get option parameters (strike, expiry) from symbol by looking up in instruments.
    Returns dict with 'strike', 'expiry', 'instrument_type' or None.
    """
    try:
        if not kite or not symbol or ":" not in symbol:
            return None
        exch, tsym = symbol.split(":", 1)
        instruments = kite.instruments()
        for r in instruments:
            if r.get("exchange") == exch and r.get("tradingsymbol") == tsym:
                strike = r.get("strike")
                expiry = r.get("expiry")
                instrument_type = r.get("instrument_type")  # CE or PE
                if strike is not None and expiry:
                    if isinstance(expiry, str):
                        expiry = pd.to_datetime(expiry).date()
                    return {
                        "strike": float(strike),
                        "expiry": expiry,
                        "instrument_type": instrument_type
                    }
        return None
    except Exception as e:
        print(f"Error getting option parameters: {e}")
        return None

def calculate_black_scholes_greeks(S, K, T, r, sigma, option_type='CE'):
    """
    Calculate option Greeks using Black-Scholes model.
    
    Parameters:
    S: Spot price (underlying)
    K: Strike price
    T: Time to expiry (in years)
    r: Risk-free rate (annual, as decimal, e.g., 0.05 for 5%)
    sigma: Implied volatility (annual, as decimal, e.g., 0.20 for 20%)
    option_type: 'CE' for Call, 'PE' for Put
    
    Returns:
    dict with delta, gamma, theta, vega, rho
    """
    try:
        if T <= 0 or S <= 0 or K <= 0 or sigma <= 0:
            return {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "rho": 0.0}
        
        # Calculate d1 and d2
        d1 = (log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt(T))
        d2 = d1 - sigma * sqrt(T)
        
        # Standard normal CDF and PDF
        N_d1 = norm.cdf(d1)
        N_d2 = norm.cdf(d2)
        n_d1 = norm.pdf(d1)  # PDF
        
        if option_type.upper() == 'CE':
            # Call option Greeks
            delta = N_d1
            theta = (-(S * n_d1 * sigma) / (2 * sqrt(T)) - r * K * exp(-r * T) * N_d2) / 365.0
            rho = K * T * exp(-r * T) * N_d2 / 100.0
        else:
            # Put option Greeks
            delta = N_d1 - 1.0
            theta = (-(S * n_d1 * sigma) / (2 * sqrt(T)) + r * K * exp(-r * T) * (1 - N_d2)) / 365.0
            rho = -K * T * exp(-r * T) * (1 - N_d2) / 100.0
        
        # Gamma and Vega are same for both calls and puts
        gamma = n_d1 / (S * sigma * sqrt(T))
        vega = S * n_d1 * sqrt(T) / 100.0  # Divided by 100 to get per 1% change in vol
        
        return {
            "delta": delta,
            "gamma": gamma,
            "theta": theta,
            "vega": vega,
            "rho": rho
        }
    except Exception as e:
        # Return zeros if calculation fails
        return {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "rho": 0.0}

def calculate_greeks_for_dataframe(df, spot_df, option_params, risk_free_rate=0.06, default_iv=0.20):
    """
    Calculate Greeks for each row in the dataframe.
    
    Parameters:
    df: DataFrame with option prices (must have 'close' and datetime index)
    spot_df: DataFrame with spot prices (must have 'close' and datetime index)
    option_params: dict with 'strike', 'expiry', 'instrument_type'
    risk_free_rate: Annual risk-free rate (default 6% = 0.06)
    default_iv: Default implied volatility if not available (default 20% = 0.20)
    
    Returns:
    DataFrame with added columns: delta, gamma, theta, vega, rho, days_to_expiry
    """
    if option_params is None:
        print("⚠️ No option parameters available, skipping Greeks calculation")
        df["delta"] = 0.0
        df["gamma"] = 0.0
        df["theta"] = 0.0
        df["vega"] = 0.0
        df["rho"] = 0.0
        df["days_to_expiry"] = 0.0
        return df
    
    strike = option_params["strike"]
    expiry = option_params["expiry"]
    option_type = option_params.get("instrument_type", "CE")
    
    # Convert expiry to datetime if needed
    if isinstance(expiry, pd.Timestamp):
        expiry_dt = expiry
    else:
        expiry_dt = pd.Timestamp(expiry)
    
    # Initialize Greeks columns
    df["delta"] = 0.0
    df["gamma"] = 0.0
    df["theta"] = 0.0
    df["vega"] = 0.0
    df["rho"] = 0.0
    df["days_to_expiry"] = 0.0
    
    # Calculate Greeks for each row
    for idx in df.index:
        try:
            # Get spot price (try to match timestamp, use nearest if not exact)
            if spot_df is not None and not spot_df.empty:
                # Find closest spot price
                spot_idx = spot_df.index.get_indexer([idx], method='nearest')[0]
                if spot_idx >= 0:
                    spot_price = float(spot_df.iloc[spot_idx]["close"])
                else:
                    spot_price = float(df.loc[idx, "close"]) * 1.0  # Fallback to option price
            else:
                # If no spot data, use option price as proxy (not ideal but better than nothing)
                spot_price = float(df.loc[idx, "close"]) * 1.0
            
            # Calculate time to expiry in years
            if isinstance(idx, pd.Timestamp):
                current_time = idx
            else:
                current_time = pd.Timestamp(idx)
            
            # Calculate days to expiry
            days_to_expiry = (expiry_dt - current_time).total_seconds() / 86400.0
            days_to_expiry = max(0.0, days_to_expiry)  # Don't allow negative
            T = days_to_expiry / 365.0  # Convert to years
            
            # Use default IV (in practice, you'd fetch this from market data)
            iv = default_iv
            
            # Calculate Greeks
            greeks = calculate_black_scholes_greeks(
                S=spot_price,
                K=strike,
                T=T,
                r=risk_free_rate,
                sigma=iv,
                option_type=option_type
            )
            
            # Store in dataframe
            df.loc[idx, "delta"] = greeks["delta"]
            df.loc[idx, "gamma"] = greeks["gamma"]
            df.loc[idx, "theta"] = greeks["theta"]
            df.loc[idx, "vega"] = greeks["vega"]
            df.loc[idx, "rho"] = greeks["rho"]
            df.loc[idx, "days_to_expiry"] = days_to_expiry
            
        except Exception as e:
            # If calculation fails for a row, keep zeros
            continue
    
    return df

def is_expiry_day(date_to_check, expiry_date):
    """
    Check if a given date is an expiry day (same day as expiry date).
    Returns True if date_to_check matches expiry_date, False otherwise.
    """
    if expiry_date is None:
        return False
    if isinstance(date_to_check, pd.Timestamp):
        date_to_check = date_to_check.date()
    if isinstance(expiry_date, pd.Timestamp):
        expiry_date = expiry_date.date()
    return date_to_check == expiry_date

def get_underlying_spot_symbol(contract_type: str) -> str:
    """
    Get the spot symbol for the underlying index.
    Returns 'NSE:NIFTY 50' for NIFTY, 'BSE:SENSEX' for SENSEX, or None.
    """
    if contract_type == 'NIFTY':
        return 'NSE:NIFTY 50'
    elif contract_type == 'SENSEX':
        return 'BSE:SENSEX'
    return None

def is_expiry_day(date_to_check, expiry_date):
    """
    Check if a given date is an expiry day (same day as expiry date).
    Returns True if date_to_check matches expiry_date, False otherwise.
    """
    if expiry_date is None:
        return False
    if isinstance(date_to_check, pd.Timestamp):
        date_to_check = date_to_check.date()
    if isinstance(expiry_date, pd.Timestamp):
        expiry_date = expiry_date.date()
    return date_to_check == expiry_date

def fetch_spot_price_data(kite, spot_symbol: str, days: int = 3):
    """
    Fetch spot price historical data for the underlying index.
    Returns DataFrame with OHLC data indexed by date.
    """
    try:
        # Resolve token for spot symbol
        spot_token = resolve_token_from_symbol(kite, spot_symbol)
        
        # Fetch data using same parameters as option data
        max_days = min(days, 90)
        to_dt = pd.Timestamp.now(tz="Asia/Kolkata").to_pydatetime()
        from_dt = (pd.Timestamp.now(tz="Asia/Kolkata") - pd.Timedelta(days=max_days)).to_pydatetime()
        
        candles = kite.historical_data(
            instrument_token=spot_token,
            from_date=from_dt,
            to_date=to_dt,
            interval="5minute",
            continuous=False,
            oi=False,
        )
        
        df = pd.DataFrame(candles)
        if df.empty:
            return None
        
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        
        # Process OHLC data
        for c in ("open","high","low","close"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        
        df = df.dropna(subset=["close"])
        return df[["open","high","low","close"]]
        
    except Exception as e:
        print(f"⚠️ Warning: Could not fetch spot price data for {spot_symbol}: {e}")
        return None

def get_option_chain_data(kite, symbol: str, timestamp: pd.Timestamp):
    """
    Get option chain data for PCR calculation at a specific timestamp.
    """
    try:
        # Extract underlying from symbol (e.g., NIFTY from NIFTY25OCT26150PE)
        if "NIFTY" in symbol.upper():
            underlying = "NIFTY"
        elif "BANKNIFTY" in symbol.upper():
            underlying = "BANKNIFTY"
        else:
            return None
            
        # Get option chain (this is a simplified approach)
        # In practice, you'd need to get the full option chain and calculate PCR
        instruments = kite.instruments()
        
        # Filter for current month options
        current_month = timestamp.strftime("%b").upper()
        current_year = timestamp.year % 100
        
        call_oi = 0
        put_oi = 0
        
        for inst in instruments:
            if (inst.get("exchange") == "NFO" and 
                inst.get("name") == underlying and
                inst.get("instrument_type") in ["CE", "PE"]):
                
                # Check if it's current month
                if current_month in inst.get("tradingsymbol", ""):
                    try:
                        oi = float(inst.get("oi", 0))
                        if inst.get("instrument_type") == "CE":
                            call_oi += oi
                        else:
                            put_oi += oi
                    except:
                        continue
        
        if call_oi > 0 and put_oi > 0:
            pcr = put_oi / call_oi
            return {
                "call_oi": call_oi,
                "put_oi": put_oi,
                "pcr": pcr,
                "total_oi": call_oi + put_oi
            }
    except Exception as e:
        print(f"Error getting option chain data: {e}")
    
    return None

# ===================== Backtest Core =====================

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

def backtest(
    df_5m: pd.DataFrame,
    params: TvAnglesParams,
    price_band=(80.0, 200.0),
    days=3,
    logger=None,
    explain=False,
    entry_threshold=4.0,
    spot_df=None,
    contract_type='UNKNOWN',
    option_type='UNKNOWN',
    symbol=None,
    kite=None,
    tp_pct=10.0
):
    """
    TSI Strategy Backtest:
    
    Entry Conditions:
    1. TSI > -10
    2. Cumulative check: At least one of previous 3 candles had TSI < -10 (fresh crossing)
    
    Exit Conditions:
    - 10% profit target (if reached first), OR
    - Exit when TSI closes below -12, OR
    - If TSI goes above 0, wait for it to close below 0 to exit
    """

    # Cut to recent window (we fetched extra warm-up already)
    cutoff_5m = df_5m.index.max() - pd.Timedelta(days=days+1)
    df_5m = df_5m[df_5m.index >= cutoff_5m].copy()

    # Indicators for 5-minute
    sig = compute_signals(df_5m[["close","is_confirmed"]].copy(), params)

    # Join OHLC, OI, and Volume data safely
    extra_cols = [c for c in ["open","high","low","close","volume","oi","oi_change","oi_change_pct"] if c not in sig.columns]
    out = sig.join(df_5m[extra_cols], how="left")
    
    # Calculate option Greeks if symbol and kite are available
    option_params = None
    if symbol and kite:
        try:
            option_params = get_option_parameters_from_symbol(kite, symbol)
            if option_params:
                if explain:
                    print(f"📊 Option Parameters: Strike={option_params['strike']}, Expiry={option_params['expiry']}, Type={option_params['instrument_type']}")
                # Calculate Greeks for each row
                out = calculate_greeks_for_dataframe(out, spot_df, option_params, risk_free_rate=0.06, default_iv=0.20)
                if explain:
                    print(f"✅ Greeks calculated (Delta, Gamma, Theta, Vega, Rho)")
            else:
                if explain:
                    print(f"⚠️ Could not extract option parameters from symbol, skipping Greeks calculation")
                # Add empty Greeks columns
                out["delta"] = 0.0
                out["gamma"] = 0.0
                out["theta"] = 0.0
                out["vega"] = 0.0
                out["rho"] = 0.0
                out["days_to_expiry"] = 0.0
        except Exception as e:
            if explain:
                print(f"⚠️ Error calculating Greeks: {e}")
            # Add empty Greeks columns
            out["delta"] = 0.0
            out["gamma"] = 0.0
            out["theta"] = 0.0
            out["vega"] = 0.0
            out["rho"] = 0.0
            out["days_to_expiry"] = 0.0
    else:
        # Add empty Greeks columns if no symbol/kite
        out["delta"] = 0.0
        out["gamma"] = 0.0
        out["theta"] = 0.0
        out["vega"] = 0.0
        out["rho"] = 0.0
        out["days_to_expiry"] = 0.0
    
    if explain:
        print(f"✅ Using TSI Strategy")
        print(f"📊 Primary trading timeframe: 5-minute bars")
    
    # TSI and TSI signal are already calculated in compute_signals
    # Ensure tsi_diff exists (it should from compute_signals)
    if "tsi_diff" not in out.columns:
        # Calculate if missing
        if "tsi" in out.columns and "tsi_signal" in out.columns:
            out["tsi_diff"] = out["tsi"] - out["tsi_signal"]
        else:
            # Fallback: calculate TSI
            close_values = out["close"].values
            tsi, tsi_signal = calculate_tsi_and_signal(
                close_values, 
                tsi_long=params.tsi_long,
                tsi_short=params.tsi_short,
                tsi_siglen=params.tsi_siglen
            )
            out["tsi"] = tsi
            out["tsi_signal"] = tsi_signal
            out["tsi_diff"] = tsi - tsi_signal
    
    # Calculate 4/44 EMA diff
    if "ema4" in out.columns and "ema44" in out.columns:
        with np.errstate(divide='ignore', invalid='ignore'):
            out["diff_4_44"] = (out["ema4"] - out["ema44"]) / out["ema4"] * 100.0
    else:
        out["diff_4_44"] = 0.0
    
    # Calculate EMA 150 if not already present
    if "ema150" not in out.columns:
        close_values = out["close"].values
        ema150 = _ema_pine(close_values, 150)
        out["ema150"] = ema150
    
    # Calculate angles for EMA 50, 150, and 200
    # Using the same pattern as ang10 and ang20: angle = atan((ema - ema[slopeBars]) / ema[slopeBars] / slopeBars * pctScale) * 180/pi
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
    
    # EMA 150 angle
    if "ema150" in out.columns:
        ema150_values = out["ema150"].values
        ema150_prev = np.roll(ema150_values, sb)
        with np.errstate(divide='ignore', invalid='ignore'):
            ema150_ch = ema150_values - ema150_prev
            pct150_per_bar = (ema150_ch / ema150_prev) / sb
            out["ang150"] = _angle_from_ratio(pct150_per_bar * pct_scale)
    else:
        out["ang150"] = np.nan
    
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
    
    # EMA 19 angle
    if "ema19" in out.columns:
        ema19_values = out["ema19"].values
        ema19_prev = np.roll(ema19_values, sb)
        with np.errstate(divide='ignore', invalid='ignore'):
            ema19_ch = ema19_values - ema19_prev
            pct19_per_bar = (ema19_ch / ema19_prev) / sb
            out["ang19"] = _angle_from_ratio(pct19_per_bar * pct_scale)
    else:
        out["ang19"] = np.nan
    
    # EMA 25 angle
    if "ema25" in out.columns:
        ema25_values = out["ema25"].values
        ema25_prev = np.roll(ema25_values, sb)
        with np.errstate(divide='ignore', invalid='ignore'):
            ema25_ch = ema25_values - ema25_prev
            pct25_per_bar = (ema25_ch / ema25_prev) / sb
            out["ang25"] = _angle_from_ratio(pct25_per_bar * pct_scale)
    else:
        out["ang25"] = np.nan
    
    # Calculate Bollinger Bands (TradingView style: Length=20, StdDev=2, Source=Close, Basis=SMA)
    bb_length = 20
    bb_stddev = 2.0
    close_series = out["close"]
    
    # Middle Band (Basis) = SMA(Close, 20)
    out["bb_basis"] = close_series.rolling(window=bb_length).mean()
    
    # Standard Deviation of Close over 20 periods
    bb_std = close_series.rolling(window=bb_length).std()
    
    # Upper Band = Basis + (StdDev * Standard Deviation)
    out["bb_upper"] = out["bb_basis"] + (bb_stddev * bb_std)
    
    # Lower Band = Basis - (StdDev * Standard Deviation)
    out["bb_lower"] = out["bb_basis"] - (bb_stddev * bb_std)
    
    # Calculate %B (position within bands: 0 = lower band, 1 = upper band, 0.5 = middle)
    with np.errstate(divide='ignore', invalid='ignore'):
        bb_width = out["bb_upper"] - out["bb_lower"]
        out["bb_percent_b"] = (close_series - out["bb_lower"]) / bb_width
        out["bb_percent_b"] = out["bb_percent_b"].fillna(0.5)  # Default to middle if bands not calculated yet
    
    # Calculate Band Width (normalized)
    with np.errstate(divide='ignore', invalid='ignore'):
        out["bb_width"] = (bb_width / out["bb_basis"]) * 100.0
        out["bb_width"] = out["bb_width"].fillna(0.0)
    
    # Calculate Volume MA (20 period, matching TradingView default)
    volume_ma_length = 20
    if "volume" in out.columns:
        out["volume_ma"] = out["volume"].rolling(window=volume_ma_length).mean()
        # Detect green volume bars: current volume > previous volume (growing volume)
        out["volume_green"] = out["volume"] > out["volume"].shift(1).fillna(0)
        # Volume above MA condition
        out["volume_above_ma"] = (out["volume"] > out["volume_ma"]).fillna(False)
    else:
        # If no volume data, set defaults
        out["volume_ma"] = 0.0
        out["volume_green"] = True  # Allow entry if no volume data
        out["volume_above_ma"] = True  # Allow entry if no volume data
    
    # ENTRY/EXIT LOGIC - Choose strategy
    # Ensure we have open/high/low/close data
    if "open" not in out.columns:
        out["open"] = out["close"]
    if "high" not in out.columns:
        out["high"] = out["close"]
    if "low" not in out.columns:
        out["low"] = out["close"]
    
    # ===== TSI STRATEGY =====
    tsi = out["tsi"].fillna(0.0)
    tsi_signal = out["tsi_signal"].fillna(0.0)
    
    # Entry threshold: TSI > -10
    out["entry_threshold"] = -10.0
    
    # ENTRY CONDITIONS:
    # 1. TSI > -10
    out["tsi_above_threshold"] = (tsi > out["entry_threshold"]).fillna(False)
    
    # 2. Cumulative check: at least one of previous 3 candles had TSI < -10 (fresh crossing)
    prev_tsi_below_threshold = (tsi < out["entry_threshold"]).fillna(False).values
    prev_tsi_cumulative = np.zeros_like(prev_tsi_below_threshold, dtype=np.bool)
    for i in range(len(prev_tsi_below_threshold)):
        # Look back up to 3 bars (i-1, i-2, i-3) - these are 5-minute bars
        for j in range(1, min(4, i+1)):  # j = 1, 2, 3 (previous bars)
            if prev_tsi_below_threshold[i - j]:
                prev_tsi_cumulative[i] = True
                break
    
    out["prev_tsi_cumulative_below_threshold"] = pd.Series(prev_tsi_cumulative, index=out.index)
    
    # BUY_RULE: All entry conditions must be met
    out["BUY_RULE"] = (
        out["tsi_above_threshold"].astype(bool) &
        out["prev_tsi_cumulative_below_threshold"].astype(bool)
    )
    
    # Store for debugging
    out["tsi_value"] = tsi
    out["tsi_signal_value"] = tsi_signal
    out["cond_tsi_above_threshold"] = out["tsi_above_threshold"]
    out["cond_prev_tsi_cumulative"] = out["prev_tsi_cumulative_below_threshold"]

    if explain:
        print(f"\n---- ENTRY CONDITIONS (last window) ----")
        print(f"TSI > -10: {int(out['cond_tsi_above_threshold'].sum())}")
        print(f"Previous 3 candles had TSI < -10 (cumulative check): {int(out['cond_prev_tsi_cumulative'].sum())}")
        print(f"BUY RULE (all conditions): {int(out['BUY_RULE'].sum())}")
        print(f"\nStrategy: Buy when TSI > -10 with fresh crossing (previous 3 candles had TSI < -10)")
        print(f"Exit: {tp_pct}% profit target OR TSI closes below -12 OR (if TSI > 0, wait for close below 0)")
        
        analysis_cols = [
            "open",
            "high",
            "low",
            "close",
            "tsi_value",
            "tsi_signal_value",
            "cond_tsi_above_threshold",
            "cond_prev_tsi_cumulative",
            "entry_threshold",
            "BUY_RULE",
            "delta",
            "gamma",
            "theta",
            "vega",
            "rho",
            "days_to_expiry"
        ]
        
        # Filter available columns
        available_cols = [col for col in analysis_cols if col in out.columns]
        
        # Show rows near buy signals
        filt = out["BUY_RULE"]
        near = out[filt][available_cols].tail(15)

        print("\n---- LAST NEAR-SIGNAL ROWS (TSI Strategy Data) ----")
        if near.empty:
            print("(none)")
        else:
            with pd.option_context('display.width', 300, 'display.max_columns', 300):
                print(near)
        
        # Print TSI summary
        print("\n---- TSI STRATEGY SUMMARY (last 20 bars) ----")
        summary_cols = ['close', 'tsi_value', 'tsi_signal_value', 'cond_tsi_above_threshold', 'cond_prev_tsi_cumulative', 'entry_threshold', 'BUY_RULE', 'delta', 'gamma', 'theta', 'vega', 'days_to_expiry']
        available_summary_cols = [col for col in summary_cols if col in out.columns]
        if available_summary_cols:
            summary = out[available_summary_cols].tail(20)
            print(summary)
            # Show current values
            last_close = float(out['close'].iloc[-1]) if pd.notna(out['close'].iloc[-1]) else np.nan
            last_tsi = float(out['tsi_value'].iloc[-1]) if pd.notna(out['tsi_value'].iloc[-1]) else np.nan
            last_tsi_signal = float(out['tsi_signal_value'].iloc[-1]) if pd.notna(out['tsi_signal_value'].iloc[-1]) else np.nan
            last_tsi_above = bool(out['cond_tsi_above_threshold'].iloc[-1]) if pd.notna(out['cond_tsi_above_threshold'].iloc[-1]) else False
            last_cumulative = bool(out['cond_prev_tsi_cumulative'].iloc[-1]) if pd.notna(out['cond_prev_tsi_cumulative'].iloc[-1]) else False
            last_threshold = float(out['entry_threshold'].iloc[-1]) if pd.notna(out['entry_threshold'].iloc[-1]) else np.nan
            last_buy_rule = bool(out['BUY_RULE'].iloc[-1]) if pd.notna(out['BUY_RULE'].iloc[-1]) else False
            print(f"\nCurrent Status:")
            print(f"   Close: {last_close:.2f}" if pd.notna(last_close) else "   Close: N/A")
            print(f"   TSI: {last_tsi:.2f}" if pd.notna(last_tsi) else "   TSI: N/A")
            print(f"   TSI Signal: {last_tsi_signal:.2f}" if pd.notna(last_tsi_signal) else "   TSI Signal: N/A")
            print(f"   TSI > Threshold ({last_threshold:.1f}): {last_tsi_above}")
            print(f"   Previous 3 candles had TSI < Threshold: {last_cumulative}")
            print(f"   BUY_RULE: {last_buy_rule}")
            
            # Print Greeks if available
            last_delta = float(out['delta'].iloc[-1]) if pd.notna(out['delta'].iloc[-1]) else np.nan
            last_gamma = float(out['gamma'].iloc[-1]) if pd.notna(out['gamma'].iloc[-1]) else np.nan
            last_theta = float(out['theta'].iloc[-1]) if pd.notna(out['theta'].iloc[-1]) else np.nan
            last_vega = float(out['vega'].iloc[-1]) if pd.notna(out['vega'].iloc[-1]) else np.nan
            last_dte = float(out['days_to_expiry'].iloc[-1]) if pd.notna(out['days_to_expiry'].iloc[-1]) else np.nan
            
            if pd.notna(last_delta) and last_delta != 0.0:
                print(f"\n   Option Greeks:")
                print(f"   Delta: {last_delta:.4f}" if pd.notna(last_delta) else "   Delta: N/A")
                print(f"   Gamma: {last_gamma:.6f}" if pd.notna(last_gamma) else "   Gamma: N/A")
                print(f"   Theta: {last_theta:.4f}" if pd.notna(last_theta) else "   Theta: N/A")
                print(f"   Vega: {last_vega:.4f}" if pd.notna(last_vega) else "   Vega: N/A")
                print(f"   Days to Expiry: {last_dte:.1f}" if pd.notna(last_dte) else "   Days to Expiry: N/A")
            
            print(f"\n   Strategy: Buy when TSI > -10 with fresh crossing (previous 3 candles had TSI < -10)")
            print(f"            Exit: {tp_pct}% profit target OR TSI closes below -12 OR (if TSI > 0, wait for close below 0)")

        os.makedirs("logs", exist_ok=True)
        try:
            out.to_csv("logs/backtest_debug.csv")
            print("\nSaved full debug data to logs/backtest_debug.csv")
        except PermissionError:
            print("\n⚠️ Could not save debug CSV (file may be open in Excel/another program). Continuing...")
        except Exception as e:
            print(f"\n⚠️ Error saving debug CSV: {e}. Continuing...")
        
        # Export to Excel with TSI strategy data
        excel_path = "logs/backtest_tsi_strategy_analysis.xlsx"
        try:
            with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
                # ===== SHEET 1: 5-MINUTE TIMEFRAME DATA =====
                analysis_cols_5m = [
                    'open',
                    'high',
                    'low',
                    'close',
                    'tsi_value',
                    'tsi_signal_value',
                    'cond_tsi_above_threshold',
                    'cond_prev_tsi_cumulative',
                    'entry_threshold',
                    'BUY_RULE',
                    'delta',
                    'gamma',
                    'theta',
                    'vega',
                    'rho',
                    'days_to_expiry'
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
                        'TSI > Threshold (-10)',
                        'Previous 3 candles had TSI < Threshold',
                        'BUY_RULE (all conditions)'
                    ],
                    'Count': [
                        len(out),
                        int(out['cond_tsi_above_threshold'].sum()),
                        int(out['cond_prev_tsi_cumulative'].sum()),
                        int(out['BUY_RULE'].sum())
                    ]
                }
                pd.DataFrame(summary_data).to_excel(writer, sheet_name='Summary', index=False)
                
            print(f"Saved TSI strategy analysis to {excel_path}")
            print(f"  - Sheet '5min_Data': 5-minute timeframe data ({len(excel_data_5m)} bars)")
            print(f"  - Sheet 'Summary': Summary statistics")
        except PermissionError:
            print(f"\n⚠️ Could not save Excel file (file may be open in Excel/another program): {excel_path}")
            print("   Please close the file and run again, or check the CSV file for data.")
        except Exception as e:
            print(f"\n⚠️ Error saving Excel file: {e}. Continuing...")

    # ---------- iterate bars to simulate trades ----------
    buys, trades = [], []
    in_pos = False
    entry_px = None
    entry_time = None
    tsi_crossed_above_zero = False  # Track if TSI has crossed above 0 during the trade

    for t, row in out.iterrows():
        # Print strategy data every bar
        if explain:
            close = row.get("close", np.nan)
            open_price = row.get("open", np.nan)
            buy_signal = "✅ BUY" if row.get("BUY_RULE", False) else ""
            
            tsi = row.get("tsi_value", np.nan)
            tsi_sig = row.get("tsi_signal_value", np.nan)
            tsi_above = row.get("cond_tsi_above_threshold", False)
            prev_cumulative = row.get("cond_prev_tsi_cumulative", False)
            entry_thresh = row.get("entry_threshold", -10.0)
            
            tsi_str = f"TSI={tsi:.2f}" if pd.notna(tsi) else "TSI=N/A"
            tsi_color = "🟢" if tsi_above else "🔴"
            
            print(f"📊 {t.strftime('%H:%M')} (5m) | O={open_price:.2f} C={close:.2f} | {tsi_str} {tsi_color} | TSI_Sig={tsi_sig:.2f} | Thresh={entry_thresh:.1f} | Prev3<Thresh={prev_cumulative} {buy_signal}")
        
        # ENTRY: TSI conditions
        # Trading window: 9:20 AM onwards (positions can be carried overnight)
        if not in_pos:
            # Skip new entries before 9:20 AM
            if t.hour < 9 or (t.hour == 9 and t.minute < 20):
                continue
            
            # Debug: Show why BUY_RULE is False if conditions are not met
            if explain and not bool(row["BUY_RULE"]):
                missing = []
                tsi_above = bool(row.get("cond_tsi_above_threshold", False))
                prev_cumulative = bool(row.get("cond_prev_tsi_cumulative", False))
                tsi_val = float(row.get("tsi_value", 0.0)) if pd.notna(row.get("tsi_value", np.nan)) else np.nan
                entry_thresh = float(row.get("entry_threshold", -10.0))
                
                if not tsi_above:
                    missing.append(f"tsi_not_above_threshold (TSI={tsi_val:.2f}, need > {entry_thresh:.1f})")
                if not prev_cumulative:
                    missing.append("prev_3_candles_tsi_not_below_threshold")
                
                if missing:
                    print(f"⚠️  {t.strftime('%H:%M')} | BUY_RULE=False: Missing {', '.join(missing)}")
            
            if bool(row["BUY_RULE"]):
                in_pos = True
                # Enter on current bar's OPEN
                entry_px = float(row["open"])
                entry_time = t
                
                # Store entry values
                entry_threshold = float(row.get("entry_threshold", -10.0))
                tsi_val = float(row.get("tsi_value", 0.0))
                tsi_sig_val = float(row.get("tsi_signal_value", 0.0))
                buys.append({"time": t, "price": entry_px})
                if logger:
                    logger.info(f"BUY @ {t} open={entry_px:.2f} | TSI: {tsi_val:.2f} (> {entry_threshold}), TSI_Sig: {tsi_sig_val:.2f} (cumulative check passed)")
            continue

        # EXIT LOGIC
        current_price = float(row["close"])
        current_pnl = (current_price / entry_px - 1.0) * 100.0
        
        should_exit = False
        exit_reason = ""
        
        # ===== TSI STRATEGY EXIT LOGIC =====
        current_tsi = float(row.get("tsi_value", 0.0))
        
        # Track if TSI has crossed above 0 during the trade
        if current_tsi > 0.0:
            tsi_crossed_above_zero = True
        
        # Exit conditions (checked in priority order):
        # 1. Profit booking at 10%
        if current_pnl >= tp_pct:
            should_exit = True
            exit_reason = f"profit_booking_{tp_pct}pct (PnL: {current_pnl:.2f}%)"
        # 2. Exit when TSI closes below -12
        elif current_tsi < -12.0:
            should_exit = True
            exit_reason = f"tsi_below_minus12 (Current TSI: {current_tsi:.2f}, PnL: {current_pnl:.2f}%)"
        # 3. If TSI has crossed above 0, wait for it to close below 0 to exit
        elif tsi_crossed_above_zero and current_tsi < 0.0:
            should_exit = True
            exit_reason = f"tsi_closed_below_zero_after_crossing_above (Current TSI: {current_tsi:.2f}, PnL: {current_pnl:.2f}%)"
        
        if should_exit:
            exit_px = current_price
            reason = exit_reason
                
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
                logger.info(f"EXIT @ {t} price={exit_px:.2f} reason={reason} pnl={pnl:+.2f}%")
            in_pos = False
            entry_px = entry_time = None
            tsi_crossed_above_zero = False  # Reset for next trade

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
    ap.add_argument("--band-min", type=float, default=80.0)
    ap.add_argument("--band-max", type=float, default=200.0)
    ap.add_argument("--api-key", type=str)
    ap.add_argument("--access-token", type=str)
    ap.add_argument("--explain", action="store_true", help="print breakdown and dump debug CSV")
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
        tsi_long=cfg.get("tv", {}).get("tsi_long", 50),  # TSI Long period
        tsi_short=cfg.get("tv", {}).get("tsi_short", 25),  # TSI Short period
        tsi_siglen=cfg.get("tv", {}).get("tsi_siglen", 10),  # TSI Signal length
    )


    # fetch candles and detect contract type and option type
    contract_type = 'UNKNOWN'
    option_type = 'UNKNOWN'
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
            # Try to get symbol from token (for contract type detection)
            # If we can't detect, default to NIFTY threshold
            contract_type = 'UNKNOWN'
            option_type = 'UNKNOWN'
        elif args.symbol:
            contract_type = detect_contract_type(args.symbol)
            option_type = detect_option_type(args.symbol)
            token = resolve_token_from_symbol(kite, args.symbol)
        else:
            raise SystemExit("Provide --token or --symbol in --live mode.")
        print(f"Resolved token: {token}")
        if contract_type != 'UNKNOWN':
            print(f"Detected contract type: {contract_type}")
        if option_type != 'UNKNOWN':
            print(f"Detected option type: {option_type}")
        
        # Fetch 5-minute data only (TSI strategy)
        print("\n=== Fetching 5-minute data ===")
        df_5m = live_bars_5m_by_token(kite, token, days=args.days)
        
        # Fetch spot price data for underlying index (not used in new logic, but kept for compatibility)
        spot_df = None
        if contract_type != 'UNKNOWN':
            spot_symbol = get_underlying_spot_symbol(contract_type)
            if spot_symbol:
                print(f"Fetching spot price data for {spot_symbol}...")
                spot_df = fetch_spot_price_data(kite, spot_symbol, days=args.days)
                if spot_df is not None:
                    print(f"✅ Fetched {len(spot_df)} spot price candles")
                else:
                    print(f"⚠️ Could not fetch spot price data")
    else:
        # For dummy data, create 5-minute data only
        df_5m = dummy_bars_5m(n=840)  # More bars for 5-minute
        
        # For dummy data, default to NIFTY
        contract_type = 'NIFTY'
        option_type = 'CE'  # Default to CE for dummy data
        spot_df = None

    # Get profit target from config (default 10%)
    tp_pct = float(cfg.get("tv_exit", {}).get("profit_take_pct", 10.0))
    
    # run backtest
    res = backtest(
        df_5m=df_5m,
        params=params,
        price_band=(args.band_min, args.band_max),
        days=args.days,
        logger=log,
        explain=args.explain,
        entry_threshold=4.0,  # Not used in new logic, but kept for compatibility
        spot_df=spot_df,
        contract_type=contract_type,
        option_type=option_type,
        symbol=args.symbol if args.live else None,
        kite=kite if args.live else None,
        tp_pct=tp_pct
    )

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