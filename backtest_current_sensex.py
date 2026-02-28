# backtest_current_sensex.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import toml
import os
import sys

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from brokers.kite import KiteBroker
from strategies.tv_angles_strategy import compute_signals

def backtest_current_sensex_options():
    """Backtest on current SENSEX options"""
    
    # Load config
    cfg = toml.load("config.toml") if os.path.exists("config.toml") else {}
    api_key = cfg.get("account", {}).get("api_key", "demo")
    access = cfg.get("account", {}).get("access_token", "demo")
    
    if api_key == "demo" or access == "demo":
        print("Error: Please add your API credentials to config.toml")
        return
    
    try:
        # Initialize broker
        broker = KiteBroker(api_key, access)
        
        # Get current SENSEX options
        instruments = broker.kite.instruments()
        sensex_options = [
            inst for inst in instruments 
            if inst.get("name") == "SENSEX"
            and inst.get("instrument_type") in ("CE", "PE")
            and inst.get("exchange") == "BFO"
        ]
        
        print(f"Found {len(sensex_options)} current SENSEX options")
        
        # Show some options for selection
        print("\nCurrent SENSEX Options:")
        print("=" * 80)
        
        # Filter for options with reasonable strikes (around current SENSEX level)
        current_sensex = 82000  # Approximate current SENSEX level
        relevant_options = []
        
        for opt in sensex_options:
            strike = opt.get("strike", 0)
            if 80000 <= strike <= 85000:  # Around current level
                relevant_options.append(opt)
        
        # Show first 10 relevant options
        for i, opt in enumerate(relevant_options[:10]):
            print(f"{i+1}. Token: {opt['instrument_token']}")
            print(f"   Symbol: {opt['tradingsymbol']}")
            print(f"   Strike: {opt['strike']}")
            print(f"   Type: {opt['instrument_type']}")
            print(f"   Expiry: {opt['expiry']}")
            print("-" * 40)
        
        if not relevant_options:
            print("No relevant SENSEX options found around current level")
            return
        
        # Let user select an option
        try:
            choice = int(input(f"\nSelect option (1-{min(10, len(relevant_options))}): ")) - 1
            if 0 <= choice < len(relevant_options):
                selected_option = relevant_options[choice]
                print(f"\nSelected: {selected_option['tradingsymbol']}")
                
                # Get historical data for backtesting
                token = selected_option['instrument_token']
                symbol = selected_option['tradingsymbol']
                
                print(f"\nFetching historical data for {symbol}...")
                
                # Get last 30 days of data
                end_date = datetime.now().date()
                start_date = end_date - timedelta(days=30)
                
                df = broker.get_historical_data(
                    token=token,
                    from_date=start_date,
                    to_date=end_date,
                    interval="3minute"
                )
                
                if df is None or df.empty:
                    print("No historical data available")
                    return
                
                print(f"Got {len(df)} candles of data")
                
                # Run backtest
                print("\nRunning backtest...")
                run_backtest(df, symbol)
                
            else:
                print("Invalid selection")
                
        except (ValueError, KeyboardInterrupt):
            print("Backtest cancelled")
            
    except Exception as e:
        print(f"Error: {e}")

def run_backtest(df, symbol):
    """Run the 6/30 EMA strategy backtest"""
    
    # Calculate signals
    signals = compute_signals(df)
    
    if signals is None or signals.empty:
        print("No signals generated")
        return
    
    # Strategy parameters
    entry_threshold = 1.0  # 6/30 EMA diff > 1%
    exit_threshold = 0.8   # 6/30 EMA diff < 0.8%
    profit_target = 10.0   # 10% profit target
    
    # Initialize tracking variables
    position = None
    entry_price = 0
    trades = []
    cooldown_until = None
    
    print(f"\nBacktesting {symbol} with 6/30 EMA strategy...")
    print(f"Entry: 6/30 diff > {entry_threshold}%")
    print(f"Exit: 6/30 diff < {exit_threshold}% or {profit_target}% profit")
    print("=" * 60)
    
    for i, (idx, row) in enumerate(signals.iterrows()):
        current_time = row['datetime']
        current_price = float(row['close'])
        
        # Skip if no data
        if pd.isna(row.get('diff_6_30')):
            continue
        
        # Check cooldown
        if cooldown_until and current_time < cooldown_until:
            continue
        
        # Auto square-off at 15:20
        if current_time.time() >= pd.Timestamp('15:20').time():
            if position:
                exit_price = current_price
                pnl = (exit_price - entry_price) / entry_price * 100
                trades.append({
                    'entry_time': position['entry_time'],
                    'exit_time': current_time,
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'pnl': pnl,
                    'exit_reason': 'Auto square-off'
                })
                position = None
                print(f"Auto square-off at {current_time.time()}: PnL {pnl:.2f}%")
            continue
        
        # Trading hours filter (9:24 AM to 3:00 PM)
        if current_time.time() < pd.Timestamp('09:24').time() or current_time.time() > pd.Timestamp('15:00').time():
            continue
        
        # Entry logic
        if not position:
            diff_6_30 = row.get('diff_6_30', 0)
            prev_diff_cumulative = row.get('prev_diff_6_30_cumulative', False)
            
            if diff_6_30 > entry_threshold and prev_diff_cumulative:
                position = {
                    'entry_time': current_time,
                    'entry_price': current_price
                }
                entry_price = current_price
                print(f"ENTRY at {current_time.time()}: Price {current_price:.2f}, 6/30 diff {diff_6_30:.2f}%")
        
        # Exit logic
        elif position:
            diff_6_30 = row.get('diff_6_30', 0)
            
            # Profit target
            if current_price >= entry_price * (1 + profit_target / 100):
                exit_price = current_price
                pnl = (exit_price - entry_price) / entry_price * 100
                trades.append({
                    'entry_time': position['entry_time'],
                    'exit_time': current_time,
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'pnl': pnl,
                    'exit_reason': 'Profit target'
                })
                print(f"PROFIT EXIT at {current_time.time()}: Price {current_price:.2f}, PnL {pnl:.2f}%")
                position = None
                cooldown_until = current_time + timedelta(minutes=6)  # 2 candles cooldown
            
            # Safety exit
            elif diff_6_30 < exit_threshold:
                exit_price = current_price
                pnl = (exit_price - entry_price) / entry_price * 100
                trades.append({
                    'entry_time': position['entry_time'],
                    'exit_time': current_time,
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'pnl': pnl,
                    'exit_reason': 'Safety exit'
                })
                print(f"SAFETY EXIT at {current_time.time()}: Price {current_price:.2f}, 6/30 diff {diff_6_30:.2f}%, PnL {pnl:.2f}%")
                position = None
                cooldown_until = current_time + timedelta(minutes=6)  # 2 candles cooldown
    
    # Final square-off if position still open
    if position:
        final_price = signals.iloc[-1]['close']
        pnl = (final_price - entry_price) / entry_price * 100
        trades.append({
            'entry_time': position['entry_time'],
            'exit_time': signals.iloc[-1]['datetime'],
            'entry_price': entry_price,
            'exit_price': final_price,
            'pnl': pnl,
            'exit_reason': 'End of data'
        })
        print(f"Final square-off: PnL {pnl:.2f}%")
    
    # Summary
    if trades:
        total_trades = len(trades)
        winning_trades = len([t for t in trades if t['pnl'] > 0])
        total_pnl = sum(t['pnl'] for t in trades)
        avg_pnl = total_pnl / total_trades
        
        print(f"\nBacktest Results for {symbol}:")
        print("=" * 60)
        print(f"Total Trades: {total_trades}")
        print(f"Winning Trades: {winning_trades}")
        print(f"Win Rate: {winning_trades/total_trades*100:.1f}%")
        print(f"Total PnL: {total_pnl:.2f}%")
        print(f"Average PnL per Trade: {avg_pnl:.2f}%")
        
        # Show individual trades
        print(f"\nIndividual Trades:")
        for i, trade in enumerate(trades, 1):
            print(f"{i}. {trade['entry_time'].strftime('%H:%M')} -> {trade['exit_time'].strftime('%H:%M')}: "
                  f"{trade['pnl']:.2f}% ({trade['exit_reason']})")
    else:
        print("No trades executed")

if __name__ == "__main__":
    backtest_current_sensex_options()
















