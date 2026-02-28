#!/usr/bin/env python3
"""
Simple Stock Filter: Find stocks with 4%+ candles and categorize by EMA position
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import time
import warnings
warnings.filterwarnings('ignore')

def get_sample_symbols():
    """Get sample Indian stocks for testing"""
    return [
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "HINDUNILVR.NS",
        "ICICIBANK.NS", "KOTAKBANK.NS", "BHARTIARTL.NS", "ITC.NS", "SBIN.NS",
        "BAJFINANCE.NS", "ASIANPAINT.NS", "MARUTI.NS", "AXISBANK.NS", "NESTLEIND.NS",
        "ULTRACEMCO.NS", "SUNPHARMA.NS", "TITAN.NS", "POWERGRID.NS", "NTPC.NS",
        "WIPRO.NS", "TECHM.NS", "HCLTECH.NS", "ONGC.NS", "COALINDIA.NS"
    ]

def get_1h_data(symbol, days=30):
    """Get 1-hour data for the last 30 days"""
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period=f"{days}d", interval="1h")
        if data.empty or len(data) < 200:
            return None
        return data
    except Exception as e:
        return None

def calculate_indicators(data):
    """Calculate all required indicators"""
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
    data['is_big_bull'] = data['is_bullish'] & (data['body_pct'] >= 4.0)  # 4%+ body
    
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

def analyze_stock(symbol):
    """Analyze a single stock"""
    print(f"Analyzing {symbol}...")
    
    # Get data
    data = get_1h_data(symbol)
    if data is None:
        return None
    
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
    print("🔍 Simple Stock Filter: 4%+ Candle Scanner")
    print("=" * 60)
    
    # Get symbols
    symbols = get_sample_symbols()
    print(f"Scanning {len(symbols)} stocks...")
    
    results = []
    
    for i, symbol in enumerate(symbols, 1):
        print(f"\n[{i}/{len(symbols)}] Processing {symbol}")
        
        result = analyze_stock(symbol)
        if result:
            results.append(result)
            print(f"✅ Signal found: {result['signal_body_pct']:.1f}% candle")
            print(f"   Position: {result['ema_position']}")
            print(f"   Change: {result['price_change_pct']:+.1f}%")
        else:
            print(f"❌ No signal found")
        
        # Rate limiting
        time.sleep(0.5)
    
    # Save results
    if results:
        df = pd.DataFrame(results)
        df.to_csv("stock_filter_results.csv", index=False)
        print(f"\nResults saved to stock_filter_results.csv")
        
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

