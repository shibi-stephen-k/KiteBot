#!/usr/bin/env python3
"""
Comprehensive EMA Combination Backtest
Tests all EMA pairs from 2-3 to 29-30 with different threshold percentages
"""

import pandas as pd
import numpy as np
import argparse
import sys
from datetime import datetime, timedelta
import itertools
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# Add current directory to path for imports
sys.path.append('.')

from brokers.kite import KiteBroker
from strategies.tv_angles_strategy import compute_signals
from core.state import State
from core.ratelimit import RateLimiter

def _ema_pine(x: np.ndarray, length: int) -> np.ndarray:
    """Pine's ta.ema: EMA with alpha=2/(len+1), seeded with first valid value."""
    alpha = 2.0 / (length + 1.0)
    out = np.empty_like(x, dtype=float)
    out[:] = np.nan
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

def generate_ema_combinations() -> List[Tuple[int, int]]:
    """Generate all EMA combinations from 2-3 to 29-30"""
    combinations = []
    
    # Generate all pairs where first < second and both are between 2-30
    for first in range(2, 30):
        for second in range(first + 1, 31):
            combinations.append((first, second))
    
    return combinations

def test_ema_combination(df: pd.DataFrame, ema1: int, ema2: int, threshold: float) -> Dict[str, Any]:
    """Test a specific EMA combination with given threshold"""
    
    # Calculate EMAs
    close = df['close'].values
    ema_fast = _ema_pine(close, ema1)
    ema_slow = _ema_pine(close, ema2)
    
    # Calculate diff percentage
    diff_pct = (ema_fast - ema_slow) / ema_fast * 100.0
    
    # Create DataFrame with signals
    test_df = df.copy()
    test_df[f'ema{ema1}'] = ema_fast
    test_df[f'ema{ema2}'] = ema_slow
    test_df[f'diff_{ema1}_{ema2}'] = diff_pct
    
    # Buy conditions
    cond_diff = diff_pct > threshold
    prev_diff_cumulative = pd.Series(diff_pct < threshold).rolling(window=4, min_periods=1).apply(lambda x: x.any(), raw=True)
    
    # Price band condition (130-200)
    cond_priceband = (test_df['close'] >= 130) & (test_df['close'] <= 200)
    
    # Time filter (9:25 AM to 3:20 PM)
    time_condition = (test_df.index.time >= pd.Timestamp('09:25:00').time()) & (test_df.index.time <= pd.Timestamp('15:20:00').time())
    
    # Final buy rule
    buy_rule = cond_priceband & cond_diff & prev_diff_cumulative & time_condition
    
    # Simulate trades
    trades = []
    in_position = False
    entry_price = 0
    entry_time = None
    cooldown_until = None
    
    for i, (timestamp, row) in enumerate(test_df.iterrows()):
        current_time = pd.Timestamp(timestamp)
        
        # Check cooldown
        if cooldown_until and current_time < cooldown_until:
            continue
            
        # Reset cooldown if expired
        if cooldown_until and current_time >= cooldown_until:
            cooldown_until = None
        
        if not in_position and buy_rule.iloc[i]:
            # Enter position
            in_position = True
            entry_price = row['close']
            entry_time = timestamp
            
        elif in_position:
            # Check exit conditions
            current_price = row['close']
            
            # 10% profit target
            if current_price >= entry_price * 1.10:
                exit_price = entry_price * 1.10
                profit_pct = (exit_price - entry_price) / entry_price * 100
                trades.append({
                    'entry_time': entry_time,
                    'exit_time': timestamp,
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'profit_pct': profit_pct,
                    'exit_reason': '10% profit',
                    'duration_minutes': (timestamp - entry_time).total_seconds() / 60
                })
                in_position = False
                cooldown_until = current_time + pd.Timedelta(minutes=9)
                
            # Safety exit - diff drops below threshold
            elif not np.isnan(diff_pct[i]) and diff_pct[i] < threshold:
                exit_price = current_price
                profit_pct = (exit_price - entry_price) / entry_price * 100
                trades.append({
                    'entry_time': entry_time,
                    'exit_time': timestamp,
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'profit_pct': profit_pct,
                    'exit_reason': f'diff_{ema1}_{ema2}<{threshold}%',
                    'duration_minutes': (timestamp - entry_time).total_seconds() / 60
                })
                in_position = False
    
    # Calculate performance metrics
    if not trades:
        return {
            'ema_pair': f'{ema1}-{ema2}',
            'threshold': threshold,
            'total_trades': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'win_rate': 0,
            'avg_profit': 0,
            'avg_loss': 0,
            'total_return': 0,
            'max_profit': 0,
            'max_loss': 0,
            'avg_duration': 0,
            'profit_factor': 0
        }
    
    trades_df = pd.DataFrame(trades)
    winning_trades = trades_df[trades_df['profit_pct'] > 0]
    losing_trades = trades_df[trades_df['profit_pct'] <= 0]
    
    total_return = trades_df['profit_pct'].sum()
    win_rate = len(winning_trades) / len(trades_df) * 100 if len(trades_df) > 0 else 0
    
    avg_profit = winning_trades['profit_pct'].mean() if len(winning_trades) > 0 else 0
    avg_loss = losing_trades['profit_pct'].mean() if len(losing_trades) > 0 else 0
    
    max_profit = trades_df['profit_pct'].max()
    max_loss = trades_df['profit_pct'].min()
    
    avg_duration = trades_df['duration_minutes'].mean()
    
    # Profit factor (gross profit / gross loss)
    gross_profit = winning_trades['profit_pct'].sum() if len(winning_trades) > 0 else 0
    gross_loss = abs(losing_trades['profit_pct'].sum()) if len(losing_trades) > 0 else 0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf') if gross_profit > 0 else 0
    
    return {
        'ema_pair': f'{ema1}-{ema2}',
        'threshold': threshold,
        'total_trades': len(trades_df),
        'winning_trades': len(winning_trades),
        'losing_trades': len(losing_trades),
        'win_rate': win_rate,
        'avg_profit': avg_profit,
        'avg_loss': avg_loss,
        'total_return': total_return,
        'max_profit': max_profit,
        'max_loss': max_loss,
        'avg_duration': avg_duration,
        'profit_factor': profit_factor
    }

def run_comprehensive_backtest(symbol: str, days: int = 3, threshold_range: Tuple[float, float] = (0.5, 3.0), threshold_step: float = 0.5):
    """Run comprehensive backtest for all EMA combinations"""
    
    print(f"🚀 Starting Comprehensive EMA Combination Backtest")
    print(f"📊 Symbol: {symbol}")
    print(f"📅 Days: {days}")
    print(f"🎯 Threshold Range: {threshold_range[0]}% to {threshold_range[1]}% (step: {threshold_step}%)")
    print("=" * 80)
    
    # Generate EMA combinations
    ema_combinations = generate_ema_combinations()
    print(f"📈 Total EMA combinations to test: {len(ema_combinations)}")
    
    # Generate threshold values
    thresholds = np.arange(threshold_range[0], threshold_range[1] + threshold_step, threshold_step)
    print(f"🎯 Threshold values: {thresholds}")
    
    # Calculate total tests
    total_tests = len(ema_combinations) * len(thresholds)
    print(f"🧮 Total tests to run: {total_tests}")
    print("=" * 80)
    
    # Fetch data
    print("📡 Fetching market data...")
    try:
        broker = KiteBroker()
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        # Fetch data
        df = broker.get_historical_data(
            symbol=symbol,
            from_date=start_date,
            to_date=end_date,
            interval="3minute"
        )
        
        if df is None or len(df) < 100:
            print(f"❌ Error: Insufficient data for {symbol}")
            return None
            
        print(f"✅ Retrieved {len(df)} candles from {df.index[0]} to {df.index[-1]}")
        
    except Exception as e:
        print(f"❌ Error fetching data: {e}")
        return None
    
    # Run all tests
    results = []
    test_count = 0
    
    print("\n🔄 Running comprehensive tests...")
    print("=" * 80)
    
    for ema1, ema2 in ema_combinations:
        for threshold in thresholds:
            test_count += 1
            print(f"Test {test_count}/{total_tests}: EMA {ema1}-{ema2} @ {threshold}%", end=" ... ")
            
            try:
                result = test_ema_combination(df, ema1, ema2, threshold)
                results.append(result)
                print(f"✅ {result['total_trades']} trades, {result['win_rate']:.1f}% win rate")
                
            except Exception as e:
                print(f"❌ Error: {e}")
                continue
    
    # Convert results to DataFrame
    results_df = pd.DataFrame(results)
    
    if len(results_df) == 0:
        print("❌ No results generated")
        return None
    
    # Sort by total return (descending)
    results_df = results_df.sort_values('total_return', ascending=False)
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    excel_file = f"logs/ema_combination_analysis_{timestamp}.xlsx"
    csv_file = f"logs/ema_combination_analysis_{timestamp}.csv"
    
    # Save to Excel with multiple sheets
    with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
        # All results
        results_df.to_excel(writer, sheet_name='All_Results', index=False)
        
        # Top 50 by total return
        results_df.head(50).to_excel(writer, sheet_name='Top_50_Total_Return', index=False)
        
        # Top 50 by win rate (minimum 5 trades)
        top_winrate = results_df[results_df['total_trades'] >= 5].sort_values('win_rate', ascending=False).head(50)
        top_winrate.to_excel(writer, sheet_name='Top_50_Win_Rate', index=False)
        
        # Top 50 by profit factor (minimum 5 trades)
        top_pf = results_df[results_df['total_trades'] >= 5].sort_values('profit_factor', ascending=False).head(50)
        top_pf.to_excel(writer, sheet_name='Top_50_Profit_Factor', index=False)
        
        # Summary statistics
        summary_stats = {
            'Metric': [
                'Total Combinations Tested',
                'Total Thresholds Tested', 
                'Total Tests Run',
                'Best Total Return',
                'Best Win Rate',
                'Best Profit Factor',
                'Most Trades Generated'
            ],
            'Value': [
                len(ema_combinations),
                len(thresholds),
                len(results_df),
                f"{results_df['total_return'].max():.2f}%",
                f"{results_df['win_rate'].max():.1f}%",
                f"{results_df['profit_factor'].max():.2f}",
                f"{results_df['total_trades'].max()}"
            ]
        }
        pd.DataFrame(summary_stats).to_excel(writer, sheet_name='Summary', index=False)
    
    # Save to CSV
    results_df.to_csv(csv_file, index=False)
    
    print("\n" + "=" * 80)
    print("🎉 COMPREHENSIVE BACKTEST COMPLETE!")
    print("=" * 80)
    print(f"📊 Total tests completed: {len(results_df)}")
    print(f"📈 Best performing combination:")
    best = results_df.iloc[0]
    print(f"   EMA Pair: {best['ema_pair']}")
    print(f"   Threshold: {best['threshold']}%")
    print(f"   Total Return: {best['total_return']:.2f}%")
    print(f"   Win Rate: {best['win_rate']:.1f}%")
    print(f"   Total Trades: {best['total_trades']}")
    print(f"   Profit Factor: {best['profit_factor']:.2f}")
    
    print(f"\n📁 Results saved to:")
    print(f"   Excel: {excel_file}")
    print(f"   CSV: {csv_file}")
    
    # Show top 10 results
    print(f"\n🏆 TOP 10 PERFORMING COMBINATIONS:")
    print("-" * 80)
    top_10 = results_df.head(10)
    for i, (_, row) in enumerate(top_10.iterrows(), 1):
        print(f"{i:2d}. EMA {row['ema_pair']} @ {row['threshold']}% | "
              f"Return: {row['total_return']:6.2f}% | "
              f"Win: {row['win_rate']:5.1f}% | "
              f"Trades: {row['total_trades']:3d} | "
              f"PF: {row['profit_factor']:5.2f}")
    
    return results_df

def main():
    parser = argparse.ArgumentParser(description='Comprehensive EMA Combination Backtest')
    parser.add_argument('--symbol', required=True, help='Symbol to backtest (e.g., "NFO:NIFTY25O1425100CE")')
    parser.add_argument('--days', type=int, default=3, help='Number of days to backtest (default: 3)')
    parser.add_argument('--threshold-min', type=float, default=0.5, help='Minimum threshold percentage (default: 0.5)')
    parser.add_argument('--threshold-max', type=float, default=3.0, help='Maximum threshold percentage (default: 3.0)')
    parser.add_argument('--threshold-step', type=float, default=0.5, help='Threshold step size (default: 0.5)')
    
    args = parser.parse_args()
    
    # Run comprehensive backtest
    results = run_comprehensive_backtest(
        symbol=args.symbol,
        days=args.days,
        threshold_range=(args.threshold_min, args.threshold_max),
        threshold_step=args.threshold_step
    )
    
    if results is not None:
        print(f"\n✅ Backtest completed successfully!")
    else:
        print(f"\n❌ Backtest failed!")

if __name__ == "__main__":
    main()
