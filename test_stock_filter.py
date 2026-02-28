#!/usr/bin/env python3
"""
Test Stock Filter - Simple version without external dependencies
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time

def create_sample_data():
    """Create sample stock data for testing"""
    # Create 30 days of hourly data
    dates = pd.date_range(start='2024-01-01', periods=720, freq='H')  # 30 days * 24 hours
    
    # Generate sample price data with some 4%+ candles
    np.random.seed(42)
    base_price = 100
    prices = [base_price]
    
    for i in range(1, 720):
        # Random walk with occasional big moves
        change = np.random.normal(0, 0.02)  # 2% volatility
        if i == 100:  # Create a 4%+ candle at hour 100
            change = 0.05  # 5% move
        elif i == 200:  # Another 4%+ candle at hour 200
            change = 0.06  # 6% move
        elif i == 300:  # Another 4%+ candle at hour 300
            change = 0.04  # 4% move
            
        new_price = prices[-1] * (1 + change)
        prices.append(new_price)
    
    # Create OHLC data
    data = []
    for i, price in enumerate(prices):
        if i == 0:
            continue
            
        # Create realistic OHLC
        open_price = prices[i-1]
        close_price = price
        
        # Add some intraday volatility
        high = max(open_price, close_price) * (1 + abs(np.random.normal(0, 0.01)))
        low = min(open_price, close_price) * (1 - abs(np.random.normal(0, 0.01)))
        
        # Volume (higher on big moves)
        base_volume = 1000000
        if abs(close_price - open_price) / open_price > 0.03:  # Big move
            volume = base_volume * np.random.uniform(1.5, 3.0)
        else:
            volume = base_volume * np.random.uniform(0.5, 1.5)
        
        data.append({
            'Open': open_price,
            'High': high,
            'Low': low,
            'Close': close_price,
            'Volume': volume
        })
    
    df = pd.DataFrame(data, index=dates[1:])
    return df

def calculate_indicators(data):
    """Calculate EMAs and other indicators"""
    # EMAs
    data['ema10'] = data['Close'].ewm(span=10).mean()
    data['ema20'] = data['Close'].ewm(span=20).mean()
    data['ema50'] = data['Close'].ewm(span=50).mean()
    data['ema200'] = data['Close'].ewm(span=200).mean()
    
    # Volume indicators
    data['avg_vol_20'] = data['Volume'].rolling(20).mean()
    data['volume_ratio'] = data['Volume'] / data['avg_vol_20']
    
    # Price indicators
    data['body_pct'] = abs(data['Close'] - data['Open']) / data['Open'] * 100
    data['is_bullish'] = data['Close'] > data['Open']
    data['is_big_bull'] = data['is_bullish'] & (data['body_pct'] >= 4.0)
    
    # Signal conditions
    data['above_200ema'] = data['Close'] > data['ema200']
    data['volume_surge'] = data['volume_ratio'] >= 1.5
    data['signal'] = data['is_big_bull'] & data['volume_surge'] & data['above_200ema']
    
    return data

def get_ema_position(current_price, latest):
    """Get current price position relative to EMAs"""
    ema10 = latest['ema10']
    ema20 = latest['ema20']
    ema50 = latest['ema50']
    ema200 = latest['ema200']
    
    if pd.isna(ema10) or pd.isna(ema20) or pd.isna(ema50) or pd.isna(ema200):
        return "INSUFFICIENT_DATA"
    
    if current_price > ema20:
        return "ABOVE_20_EMA"
    elif current_price > ema50:
        return "BETWEEN_20_50_EMA"
    elif current_price > ema200:
        return "BETWEEN_50_200_EMA"
    else:
        return "BELOW_200_EMA"

def analyze_stock(symbol, data):
    """Analyze a single stock"""
    print(f"Analyzing {symbol}...")
    
    # Calculate indicators
    data = calculate_indicators(data)
    
    # Find signal candles
    signal_candles = data[data['signal']]
    if signal_candles.empty:
        return None
    
    # Get the most recent signal
    latest_signal = signal_candles.iloc[-1]
    signal_date = latest_signal.name
    signal_price = latest_signal['Close']
    
    # Get current data
    latest = data.iloc[-1]
    current_price = latest['Close']
    
    # Calculate price change
    price_change_pct = ((current_price - signal_price) / signal_price) * 100
    
    # Get EMA position
    ema_position = get_ema_position(current_price, latest)
    
    # Calculate days since signal
    days_since_signal = (datetime.now() - signal_date).days
    
    result = {
        'symbol': symbol,
        'signal_date': signal_date,
        'signal_price': signal_price,
        'signal_body_pct': latest_signal['body_pct'],
        'signal_volume_ratio': latest_signal['volume_ratio'],
        'current_price': current_price,
        'price_change_pct': price_change_pct,
        'ema_position': ema_position,
        'days_since_signal': days_since_signal,
        'ema10': latest['ema10'],
        'ema20': latest['ema20'],
        'ema50': latest['ema50'],
        'ema200': latest['ema200']
    }
    
    return result

def main():
    print("🔍 Test Stock Filter: 4%+ Candle Scanner")
    print("=" * 60)
    
    # Create sample data for multiple stocks
    symbols = ["RELIANCE", "TCS", "HDFCBANK", "INFY", "HINDUNILVR"]
    results = []
    
    for symbol in symbols:
        print(f"\nProcessing {symbol}...")
        
        # Create sample data
        data = create_sample_data()
        
        # Analyze stock
        result = analyze_stock(symbol, data)
        if result:
            results.append(result)
            print(f"✅ Signal found: {result['signal_body_pct']:.1f}% candle")
            print(f"   Position: {result['ema_position']}")
            print(f"   Change: {result['price_change_pct']:+.1f}%")
        else:
            print(f"❌ No signal found")
    
    # Save results
    if results:
        df = pd.DataFrame(results)
        df.to_csv("test_stock_filter_results.csv", index=False)
        print(f"\nResults saved to test_stock_filter_results.csv")
        
        # Print summary
        print(f"\n📊 SUMMARY:")
        print(f"Total stocks with signals: {len(results)}")
        
        print(f"\n📈 EMA POSITIONS:")
        ema_counts = df['ema_position'].value_counts()
        for position, count in ema_counts.items():
            print(f"  {position}: {count} stocks")
        
        print(f"\n📊 PERFORMANCE:")
        print(f"  Average price change: {df['price_change_pct'].mean():.1f}%")
        print(f"  Best performer: {df.loc[df['price_change_pct'].idxmax(), 'symbol']} ({df['price_change_pct'].max():.1f}%)")
        print(f"  Worst performer: {df.loc[df['price_change_pct'].idxmin(), 'symbol']} ({df['price_change_pct'].min():.1f}%)")
        
        # Show detailed results
        print(f"\n🔍 DETAILED RESULTS:")
        print("=" * 120)
        
        for _, row in df.iterrows():
            print(f"\n📈 {row['symbol']}")
            print(f"   Signal Date: {row['signal_date'].strftime('%Y-%m-%d %H:%M')}")
            print(f"   Signal Price: ₹{row['signal_price']:.2f} ({row['signal_body_pct']:.1f}% body)")
            print(f"   Current Price: ₹{row['current_price']:.2f} ({row['price_change_pct']:+.1f}%)")
            print(f"   EMA Position: {row['ema_position']}")
            print(f"   Days Since Signal: {row['days_since_signal']}")
            print(f"   EMAs: 10=₹{row['ema10']:.2f}, 20=₹{row['ema20']:.2f}, 50=₹{row['ema50']:.2f}, 200=₹{row['ema200']:.2f}")
    else:
        print("\n❌ No stocks found with 4%+ candles")

if __name__ == "__main__":
    main()

