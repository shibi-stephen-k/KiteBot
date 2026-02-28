# main_tv_websocket.py
import argparse, os, toml, pandas as pd, numpy as np, json, time, pathlib, pickle
import threading
from queue import Queue
from collections import defaultdict

from core.utils import setup_logger
from core.state import State
from core.position import Position
from brokers.kite import KiteBroker
from strategies.tv_angles_strategy import TvAnglesParams, compute_signals
from selection.picker import which_index_for_today, build_pool, PickConfig
from core.sizing import affordable_lots
from core.ratelimit import OrderRateLimiter

IST_TZ = "Asia/Kolkata"

# Global variables for WebSocket
ws_data = None
subscription_tokens = []

# =========================
# WebSocket Data Management
# =========================
class WebSocketDataManager:
    def __init__(self, log=None):
        self.log = log
        self.latest_ticks = {}  # {instrument_token: latest_tick_data}
        self.bars_cache = {}    # {instrument_token: DataFrame}
        self.lock = threading.Lock()
        
    def update_tick(self, instrument_token, tick_data):
        """Update latest tick data for an instrument"""
        with self.lock:
            self.latest_ticks[instrument_token] = tick_data
            
    def get_latest_price(self, instrument_token):
        """Get latest price for an instrument"""
        with self.lock:
            tick = self.latest_ticks.get(instrument_token)
            return tick.get('last_price', 0.0) if tick else 0.0
            
    def update_bars(self, instrument_token, new_bar):
        """Update bars cache with new bar data"""
        with self.lock:
            if instrument_token not in self.bars_cache:
                self.bars_cache[instrument_token] = pd.DataFrame()
            
            # Add new bar to cache
            new_row = pd.DataFrame([new_bar])
            self.bars_cache[instrument_token] = pd.concat([
                self.bars_cache[instrument_token], new_row
            ]).tail(400)  # Keep last 400 bars
            
    def get_bars(self, instrument_token):
        """Get cached bars for an instrument"""
        with self.lock:
            return self.bars_cache.get(instrument_token, pd.DataFrame())

# =========================
# WebSocket Event Handlers
# =========================
def on_ticks(ws, ticks):
    """Handle incoming tick data"""
    for tick in ticks:
        instrument_token = tick['instrument_token']
        ws_data.update_tick(instrument_token, tick)
        
        # Log significant price movements
        if ws_data.log:
            price = tick.get('last_price', 0)
            if price > 0:
                ws_data.log.debug(f"Tick: {instrument_token} @ {price}")

def on_connect(ws, response):
    """Handle WebSocket connection"""
    if ws_data.log:
        ws_data.log.info("WebSocket connected successfully")
    
    # Subscribe to all instruments in our pool
    global subscription_tokens
    if subscription_tokens:
        ws.subscribe(subscription_tokens)
        ws.set_mode(ws.MODE_FULL, subscription_tokens)
        ws_data.log.info(f"Subscribed to {len(subscription_tokens)} instruments")

def on_error(ws, code, reason):
    """Handle WebSocket errors"""
    if ws_data.log:
        ws_data.log.error(f"WebSocket error {code}: {reason}")

def on_close(ws, code, reason):
    """Handle WebSocket close"""
    if ws_data.log:
        ws_data.log.warning(f"WebSocket closed: {code} - {reason}")

# =========================
# WebSocket Strategy Logic
# =========================
def _compute_tv_edges_websocket(bars: pd.DataFrame, params: TvAnglesParams, cfg: dict) -> pd.DataFrame:
    """Compute TV edges with 15/30 EMA strategy for WebSocket data"""
    bars = _normalize_index_naive_ist(bars)
    df = compute_signals(bars, params).copy()
    
    # NEW 15/30 EMA STRATEGY: Only condition
    # Calculate 15/30 EMA diff
    diff_15_30 = (df["ema15"] - df["ema30"]) / df["ema15"] * 100.0
    
    # Primary condition: 15/30 EMA diff > 0.9%
    cond_diff_15_30 = diff_15_30 > 0.9
    
    # Fresh lookback: 15/30 EMA was below 0.9% in any of last 3 candles
    prev_diff_15_30_less = (diff_15_30 < 0.9).values  # Convert to numpy array
    prev_diff_15_30_cumulative = np.zeros_like(prev_diff_15_30_less, dtype=np.bool)
    
    # Cumulative lookback logic
    for i in range(2, len(prev_diff_15_30_less)):
        for j in range(3):
            prev_diff_15_30_cumulative[i] |= prev_diff_15_30_less[i-j]
    
    # Convert back to pandas Series
    prev_diff_15_30_cumulative = pd.Series(prev_diff_15_30_cumulative, index=df.index)
    
    # SINGLE BUY RULE: 15/30 EMA diff > 0.9% with fresh lookback
    buy_rule = cond_diff_15_30 & prev_diff_15_30_cumulative
    prev_buy = buy_rule.shift(1).fillna(False)
    
    df["BUY_RULE"] = buy_rule
    # BUY_EDGE: Fresh up-cross into the gate (wasn't in gate before, now is)
    df["BUY_EDGE"] = buy_rule & (~prev_buy)
    
    # Add individual condition columns for trigger detection
    df["cond_diff_15_30"] = cond_diff_15_30
    df["diff_15_30"] = diff_15_30
    
    return df

def _last_diff_15_30_with_ltp_websocket(bars: pd.DataFrame, params: TvAnglesParams, ltp: float) -> float:
    """Calculate live 15/30 EMA diff using WebSocket LTP"""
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

# =========================
# TZ helpers (same as main file)
# =========================
def _normalize_index_naive_ist(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure index is tz-naive but in IST time."""
    if getattr(df.index, "tz", None) is not None:
        df = df.copy()
        df.index = df.index.tz_convert(IST_TZ).tz_localize(None)
    return df

# =========================
# WebSocket Main Runner
# =========================
def run_websocket(dry: bool, cfg: dict, use_live: bool):
    """Main runner with WebSocket integration"""
    global ws_data, subscription_tokens
    
    log = setup_logger(cfg["bot"]["log_dir"])
    ws_data = WebSocketDataManager(log)
    
    # Initialize broker
    api_key = cfg.get("account", {}).get("api_key", "demo")
    access = cfg.get("account", {}).get("access_token", "demo")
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
    
    # Initialize Kite client first (needed for pool building)
    kite = None
    kws = None
    if use_live:
        from kiteconnect import KiteConnect, KiteTicker
        kite = KiteConnect(api_key=api_key)
        kite.set_access_token(access)
    
    state = State(cfg["bot"]["state_path"])
    rl = OrderRateLimiter(min_gap_sec=cfg.get("limits", {}).get("min_order_gap_sec", 1.0))
    
    # Auto square-off at 15:20 PM
    now = pd.Timestamp.now(tz=IST_TZ)
    if now.hour == 15 and now.minute >= 20 and state.has_any_position():
        log.info("AUTO SQUARE-OFF: 15:20 PM reached, closing all positions")
        for sym in state.list_positions():
            pos = state.get_position(sym)
            if pos:
                rl.wait()
                if smart_rate_limit and manual_slice_enabled:
                    # Use efficient slicing with smart rate limiting
                    order_ids = broker.place_market_sliced(sym, pos["qty"], "SELL", product="NRML", variety="regular", rate_limiter=rl)
                    order_id = order_ids[0] if order_ids else None
                else:
                    # Use old method with delays
                    order_id = broker.place_market(sym, pos["qty"], "SELL", autoslice=autoslice_enabled, 
                                                 rate_limiter=rl, manual_slice=manual_slice_enabled)
                if order_id:
                    state.drop_position(sym)
                    log.info(f"AUTO SQUARE-OFF {sym} @ market price")
    
    # Build instrument pool
    index_name = which_index_for_today()
    if use_live:
        symbols, underlying, expiries = live_option_chain_for_today(index_name, kite=kite, log=log)
    else:
        symbols, underlying, expiries = dummy_option_chain(index_name)
    
    pool = build_pool(
        symbols, underlying, expiries,
        cfg["trade"].get("pool_strikes", 5),
        PickConfig(
            ltp_min=cfg["trade"].get("price_band_min", 80.0),
            ltp_max=cfg["trade"].get("price_band_max", 300.0)
        )
    )
    
    if not pool:
        price_min = cfg["trade"].get("price_band_min", 80.0)
        price_max = cfg["trade"].get("price_band_max", 300.0)
        log.info(f"No contracts in {price_min:.0f}–{price_max:.0f} on nearest expiry; aborting.")
        return
    
    # Extract tokens for WebSocket subscription
    global subscription_tokens
    subscription_tokens = [int(s.get("instrument_token", 0)) for s in pool if s.get("instrument_token")]
    
    # Initialize WebSocket after pool is built
    if use_live and subscription_tokens:
        # Initialize WebSocket (kite client already initialized above)
        kws = KiteTicker(api_key, access)
        kws.on_ticks = on_ticks
        kws.on_connect = on_connect
        kws.on_error = on_error
        kws.on_close = on_close
        
        # Start WebSocket in separate thread
        ws_thread = threading.Thread(target=kws.connect, daemon=True)
        ws_thread.start()
        time.sleep(3)  # Wait for connection
    
    # Strategy parameters
    params = TvAnglesParams(
        slopeBars=cfg["tv"].get("slopeBars", 5),
        pctScale=cfg["tv"].get("pctScale", 100.0),
        rsiLen=cfg["tv"].get("rsiLen", 14),
        rsiPtsAt45=cfg["tv"].get("rsiPtsAt45", 1.0),
        buyAngle10=cfg["tv"].get("buyAngle10", 25.0),
        buyAngle20=cfg["tv"].get("buyAngle20", 10.0),
        exitAngle20=cfg["tv"].get("exitAngle20", 10.0),
        confirmClose=cfg["tv"].get("confirmClose", True),
        diff_5_13_threshold=cfg["tv"].get("diff_5_13_threshold", 4.0),
    )
    
    tp_pct = float(cfg.get("tv_exit", {}).get("profit_take_pct", 10.0))
    
    # Check cooldown
    cooldown_until = state.read().get("cooldown_until")
    if cooldown_until is not None:
        cooldown_until = pd.Timestamp(cooldown_until)
        if pd.Timestamp.now() < cooldown_until:
            remaining = cooldown_until - pd.Timestamp.now()
            log.info(f"COOLDOWN active - {remaining.total_seconds()/60:.1f} minutes remaining")
            return
        else:
            state_data = state.read()
            state_data.pop("cooldown_until", None)
            state.write(state_data)
            log.info("COOLDOWN expired - resuming trading")
    
    # EXIT-ONLY path if already in a trade
    if state.has_any_position():
        open_sym = state.first_open_symbol()
        log.info(f"Global lock: already in a trade ({open_sym}). Managing EXIT only.")
        
        pos = state.read().get("positions", {}).get(open_sym)
        if pos:
            # Get live price from WebSocket
            instrument_token = pos.get("instrument_token", 0)
            ltp = ws_data.get_latest_price(instrument_token)
            
            if ltp > 0:
                # Get bars for live calculation
                bars = ws_data.get_bars(instrument_token)
                if not bars.empty:
                    # Exit conditions
                    exit_reason = None
                    entry_avg = float(pos.get("avg", ltp))
                    
                    # 1) Profit target: 10%
                    profit_multiplier = 1.0 + (tp_pct / 100.0)
                    if ltp >= entry_avg * profit_multiplier:
                        exit_reason = f"{tp_pct}% profit"
                    else:
                        # 2) Safety exit: 15/30 EMA diff < 0.7%
                        live_diff_15_30 = _last_diff_15_30_with_ltp_websocket(bars, params, ltp)
                        safety_exit_15_30 = live_diff_15_30 < 0.7
                        if safety_exit_15_30:
                            exit_reason = f"diff_15_30<0.7%"
                    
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
                        if order_id:
                            # Get actual execution price for accurate profit calculation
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
                            
                            state.drop_position(open_sym)
                            
                            # Interactive cooldown AFTER exit order is placed
                            if exit_reason == f"{tp_pct}% profit":
                                cooldown_until = _prompt_cooldown_decision()
                                if cooldown_until:
                                    state_data = state.read()
                                    state_data["cooldown_until"] = cooldown_until.isoformat()
                                    state.write(state_data)
                                    log.info(f"COOLDOWN until {cooldown_until}")
                                else:
                                    log.info("No cooldown set - bot will continue scanning immediately")
        return
    
    # ENTRY logic - scan for fresh signals
    log.info("DEBUG: Starting WebSocket scan. Has position: False")
    
    candidates = []
    for s in pool:
        symbol = f'{s["exchange"]}:{s["tradingsymbol"]}'
        instrument_token = int(s.get("instrument_token", 0))
        
        # Get live price from WebSocket
        ltp = ws_data.get_latest_price(instrument_token)
        if ltp <= 0:
            continue
            
        log.info(f"Scanning {symbol} | LTP={ltp:.2f} strike={s['strike']} expiry={s['expiry']}")
        
        # Get bars for analysis
        bars = ws_data.get_bars(instrument_token)
        if bars.empty:
            # Fallback to historical data if no WebSocket bars
            if use_live and kite:
                bars = get_bars_3m_live(s, n=400, kite=kite)
            else:
                bars = get_bars_3m_dummy(symbol, n=400)
        
        # Compute strategy signals
        df = _compute_tv_edges_websocket(bars, params, cfg)
        last = df.iloc[-1]
        
        # Check for fresh entry signal
        if bool(last["BUY_EDGE"]):
            # Single condition: 15/30 EMA strategy
            trigger_condition = "15_30_EMA_STRATEGY"
            
            candidates.append({
                "symbol": symbol, 
                "meta": s, 
                "last": last, 
                "instrument_token": instrument_token,
                "ltp": ltp,
                "trigger_condition": trigger_condition
            })
        else:
            if not bool(last["BUY_RULE"]):
                log.info(f"Skip {symbol}: BUY_RULE not satisfied")
            else:
                log.info(f"Skip {symbol}: not a fresh up-cross")
    
    if not candidates:
        log.info("No BUY signals on WebSocket data for CE/PE pool.")
        return
    
    # Pick best candidate
    pick = candidates[0]  # Simple selection for now
    symbol = pick["symbol"]
    ltp = pick["ltp"]
    lot_sz = int(pick["meta"].get("lot_size", 50))
    budget = float(cfg["capital"].get("max_deploy", 70000))
    slip = float(cfg["capital"].get("slippage_pct", 0.10))
    
    lots = affordable_lots(budget, ltp, lot_sz, slippage_pct=slip)
    qty = lots * lot_sz
    if qty <= 0:
        log.info(f"Cannot size within budget <= Rs{budget:.0f} at LTP≈{ltp}.")
        return
    
    # Place order
    rl.wait()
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
        log.warning("Order placement failed after retries. Skipping this cycle.")
        return
    
    # Create position
    entry_ts = pd.Timestamp.now(tz=IST_TZ).isoformat()
    tp_px = ltp * (1.0 + tp_pct/100.0)
    
    pos = Position(
        symbol, qty, "LONG", avg=ltp, sl=0.0, target=0.0,
        trail_at=0.0, trail_by=0.0, entry_ts=entry_ts
    ).to_dict()
    pos["instrument_token"] = int(pick["instrument_token"])
    pos["max_diff_since"] = -1e9
    pos["seen_2pct"] = False
    pos["tp_px"] = float(tp_px)
    pos["trigger_condition"] = pick.get("trigger_condition", "15_30_EMA_STRATEGY")
    
    state.upsert_position(symbol, pos)
    trigger_condition = pick.get("trigger_condition", "15_30_EMA_STRATEGY")
    log.info(f"Opened LONG {symbol} @ {ltp} | qty={qty} [WebSocket entry] [trigger: {trigger_condition}]")

def _prompt_cooldown_decision() -> pd.Timestamp | None:
    """Interactive cooldown prompt with 60-second timeout"""
    import threading
    import time
    
    print("\n" + "="*60)
    print("🎯 10% PROFIT BOOKED! 🎯")
    print("="*60)
    print("Do you want a cooldown period?")
    print("• Y = Yes (9 minutes cooldown)")
    print("• N = No (continue scanning immediately)")
    print("• No response within 60 seconds = 9 minutes cooldown")
    print("="*60)
    
    result = [None]  # Use list to allow modification in nested function
    
    def get_input():
        try:
            response = input("Your choice (Y/N): ").strip().upper()
            if response in ['Y', 'YES']:
                result[0] = "Y"
            elif response in ['N', 'NO']:
                result[0] = "N"
            else:
                print("Invalid input. Defaulting to 9 minutes cooldown...")
                result[0] = "Y"
        except (EOFError, KeyboardInterrupt):
            print("\nInput interrupted. Defaulting to 9 minutes cooldown...")
            result[0] = "Y"
    
    # Start input thread
    input_thread = threading.Thread(target=get_input, daemon=True)
    input_thread.start()
    
    # Wait for 60 seconds or input
    for i in range(60):
        if result[0] is not None:
            break
        time.sleep(1)
        if i % 10 == 9:  # Show countdown every 10 seconds
            remaining = 60 - i - 1
            print(f"⏰ {remaining} seconds remaining...")
    
    # If no response, default to cooldown
    if result[0] is None:
        print("\n⏰ Timeout! Defaulting to 9 minutes cooldown...")
        result[0] = "Y"
    
    # Return cooldown timestamp or None
    if result[0] == "Y":
        cooldown_until = pd.Timestamp.now() + pd.Timedelta(minutes=9)
        print(f"✅ Cooldown set until {cooldown_until.strftime('%H:%M:%S')}")
        return cooldown_until
    else:
        print("✅ No cooldown - bot will continue scanning immediately")
        return None

# =========================
# Import functions from main file
# =========================
# Import necessary functions from main_tv_stateful.py
from main_tv_stateful import (
    _get_instruments_cached, live_option_chain_for_today, dummy_option_chain,
    get_bars_3m_live, get_bars_3m_dummy, _reconcile_state_with_broker
)

# =========================
# Entrypoint
# =========================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="simulate orders even in --live mode")
    ap.add_argument("--live", action="store_true", help="use KiteConnect live providers with WebSocket")
    ap.add_argument("--interval-sec", type=int, default=5, help="poll every N seconds (faster for WebSocket)")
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
            "profit_take_pct": 10.0,
            "ratchet_arm_pct": 2.0,
            "ratchet_unarmed_exit": 1.0,
            "ratchet_armed_exit": 2.0,
            "ema_6_30_entry_threshold": 1.0,
            "ema_6_30_exit_threshold": 0.8
        },
        "capital": {"total": 100000, "max_deploy": 14000, "slippage_pct": 0.10},
        "trade": {"scan_both": True, "tiebreak": "FIRST", "pool_strikes": 5},
        "limits": {"min_order_gap_sec": 1.0, "square_off_enable": True, "square_off_time": "15:20"}
    }
    
    print("🚀 Starting WebSocket-enabled trading bot...")
    print("📡 Real-time data streaming active")
    print("⚡ Faster exits with sub-second latency")
    
    try:
        while True:
            try:
                run_websocket(args.dry_run, cfg, use_live=args.live)
                time.sleep(args.interval_sec)
            except KeyboardInterrupt:
                print("\n🛑 WebSocket bot stopped by user")
                break
            except Exception as e:
                print(f"❌ Error in WebSocket bot: {e}")
                time.sleep(5)  # Wait before retry
    except KeyboardInterrupt:
        print("\n🛑 WebSocket bot stopped by user")
    finally:
        print("🔄 Cleaning up WebSocket connections...")



