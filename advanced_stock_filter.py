#!/usr/bin/env python3
"""
Advanced Stock Filter with EMA Consolidation Analysis
Finds stocks with 4%+ candles and analyzes consolidation patterns
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import time
import warnings
import requests
import json
warnings.filterwarnings('ignore')

class AdvancedStockFilter:
    def __init__(self):
        self.results = []
        self.consolidation_results = []
        
    def get_nifty_500_symbols(self):
        """Get Nifty 500 symbols from NSE"""
        try:
            # NSE API endpoint for Nifty 500
            url = "https://www.nseindia.com/api/equity-stockIndices?index=NIFTY%20500"
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            
            response = requests.get(url, headers=headers)
            if response.status_code == 200:
                data = response.json()
                symbols = []
                for item in data.get('data', []):
                    symbol = item.get('symbol', '')
                    if symbol:
                        symbols.append(f"{symbol}.NS")
                return symbols[:100]  # Limit to first 100 for testing
            else:
                print("Could not fetch Nifty 500, using sample symbols")
                return self.get_sample_symbols()
        except Exception as e:
            print(f"Error fetching symbols: {e}")
            return self.get_sample_symbols()
    
    def get_sample_symbols(self):
        """Get sample symbols for testing"""
        return [
            "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "HINDUNILVR.NS",
            "ICICIBANK.NS", "KOTAKBANK.NS", "BHARTIARTL.NS", "ITC.NS", "SBIN.NS",
            "BAJFINANCE.NS", "ASIANPAINT.NS", "MARUTI.NS", "AXISBANK.NS", "NESTLEIND.NS",
            "ULTRACEMCO.NS", "SUNPHARMA.NS", "TITAN.NS", "POWERGRID.NS", "NTPC.NS"
        ]
    
    def get_1h_data(self, symbol, days=30):
        """Get 1-hour data for the last 30 days"""
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=f"{days}d", interval="1h")
            if data.empty or len(data) < 200:
                return None
            return data
        except Exception as e:
            return None
    
    def calculate_indicators(self, data):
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
        data['is_big_bull'] = data['is_bullish'] & (data['body_pct'] >= 4.0)
        
        # Signal conditions
        data['above_200ema'] = data['Close'] > data['ema200']
        data['volume_surge'] = data['volume_ratio'] >= 1.5
        data['signal'] = data['is_big_bull'] & data['volume_surge'] & data['above_200ema']
        
        return data
    
    def find_signal_candles(self, data):
        """Find all signal candles in the data"""
        signal_candles = data[data['signal']].copy()
        if signal_candles.empty:
            return []
        
        signals = []
        for idx, candle in signal_candles.iterrows():
            signals.append({
                'date': idx,
                'price': candle['Close'],
                'body_pct': candle['body_pct'],
                'volume_ratio': candle['volume_ratio'],
                'ema200': candle['ema200']
            })
        
        return signals
    
    def analyze_consolidation(self, data, signal_date, signal_price):
        """Analyze consolidation pattern after signal"""
        # Get data after signal
        post_signal_data = data[data.index > signal_date].copy()
        if post_signal_data.empty:
            return None
        
        latest = post_signal_data.iloc[-1]
        current_price = latest['Close']
        
        # Calculate consolidation metrics
        high_after_signal = post_signal_data['High'].max()
        low_after_signal = post_signal_data['Low'].min()
        
        # Price movement from signal
        price_change_pct = ((current_price - signal_price) / signal_price) * 100
        max_gain_pct = ((high_after_signal - signal_price) / signal_price) * 100
        max_loss_pct = ((signal_price - low_after_signal) / signal_price) * 100
        
        # EMA position analysis
        ema_position = self.get_ema_position(current_price, latest)
        
        # Consolidation pattern
        consolidation_pattern = self.identify_consolidation_pattern(post_signal_data, signal_price)
        
        return {
            'current_price': current_price,
            'price_change_pct': price_change_pct,
            'max_gain_pct': max_gain_pct,
            'max_loss_pct': max_loss_pct,
            'ema_position': ema_position,
            'consolidation_pattern': consolidation_pattern,
            'days_since_signal': (datetime.now() - signal_date).days,
            'high_after_signal': high_after_signal,
            'low_after_signal': low_after_signal
        }
    
    def get_ema_position(self, current_price, latest):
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
    
    def identify_consolidation_pattern(self, data, signal_price):
        """Identify the type of consolidation pattern"""
        if len(data) < 5:
            return "INSUFFICIENT_DATA"
        
        # Calculate price range
        price_range = data['High'].max() - data['Low'].min()
        signal_price_pct = (price_range / signal_price) * 100
        
        # Check for tight consolidation (less than 5% range)
        if signal_price_pct < 5:
            return "TIGHT_CONSOLIDATION"
        
        # Check for pullback to EMAs
        latest = data.iloc[-1]
        if latest['Close'] <= latest['ema20']:
            return "PULLBACK_TO_EMA20"
        elif latest['Close'] <= latest['ema50']:
            return "PULLBACK_TO_EMA50"
        
        # Check for continuation
        if latest['Close'] > signal_price:
            return "CONTINUATION"
        else:
            return "CONSOLIDATION"
    
    def analyze_stock(self, symbol):
        """Analyze a single stock"""
        print(f"Analyzing {symbol}...")
        
        # Get data
        data = self.get_1h_data(symbol)
        if data is None:
            return None
        
        # Calculate indicators
        data = self.calculate_indicators(data)
        
        # Find signal candles
        signals = self.find_signal_candles(data)
        if not signals:
            return None
        
        # Analyze the most recent signal
        latest_signal = signals[-1]
        
        # Analyze consolidation
        consolidation = self.analyze_consolidation(
            data, 
            latest_signal['date'], 
            latest_signal['price']
        )
        
        if consolidation is None:
            return None
        
        # Get current data
        latest = data.iloc[-1]
        
        result = {
            'symbol': symbol,
            'signal_date': latest_signal['date'],
            'signal_price': latest_signal['price'],
            'signal_body_pct': latest_signal['body_pct'],
            'signal_volume_ratio': latest_signal['volume_ratio'],
            'current_price': latest['Close'],
            'ema_position': consolidation['ema_position'],
            'price_change_pct': consolidation['price_change_pct'],
            'max_gain_pct': consolidation['max_gain_pct'],
            'max_loss_pct': consolidation['max_loss_pct'],
            'consolidation_pattern': consolidation['consolidation_pattern'],
            'days_since_signal': consolidation['days_since_signal'],
            'ema10': latest['ema10'],
            'ema20': latest['ema20'],
            'ema50': latest['ema50'],
            'ema200': latest['ema200']
        }
        
        return result
    
    def scan_stocks(self, symbols, max_stocks=None):
        """Scan multiple stocks"""
        if max_stocks:
            symbols = symbols[:max_stocks]
            
        print(f"Scanning {len(symbols)} stocks...")
        
        for i, symbol in enumerate(symbols, 1):
            print(f"\n[{i}/{len(symbols)}] Processing {symbol}")
            
            result = self.analyze_stock(symbol)
            if result:
                self.results.append(result)
                print(f"✅ Signal found: {result['signal_body_pct']:.1f}% candle")
                print(f"   Position: {result['ema_position']}")
                print(f"   Pattern: {result['consolidation_pattern']}")
                print(f"   Change: {result['price_change_pct']:.1f}%")
            else:
                print(f"❌ No signal found")
            
            # Rate limiting
            time.sleep(0.3)
    
    def save_results(self, filename="advanced_stock_filter_results.csv"):
        """Save results to CSV"""
        if not self.results:
            print("No results to save")
            return
            
        df = pd.DataFrame(self.results)
        df.to_csv(filename, index=False)
        print(f"\nResults saved to {filename}")
        
        # Print summary
        self.print_summary(df)
    
    def print_summary(self, df):
        """Print analysis summary"""
        print(f"\n📊 ANALYSIS SUMMARY:")
        print(f"Total stocks with signals: {len(df)}")
        
        print(f"\n📈 EMA POSITIONS:")
        ema_counts = df['ema_position'].value_counts()
        for position, count in ema_counts.items():
            print(f"  {position}: {count} stocks")
        
        print(f"\n🔄 CONSOLIDATION PATTERNS:")
        pattern_counts = df['consolidation_pattern'].value_counts()
        for pattern, count in pattern_counts.items():
            print(f"  {pattern}: {count} stocks")
        
        print(f"\n📊 PERFORMANCE:")
        print(f"  Average price change: {df['price_change_pct'].mean():.1f}%")
        print(f"  Average max gain: {df['max_gain_pct'].mean():.1f}%")
        print(f"  Average max loss: {df['max_loss_pct'].mean():.1f}%")
        
        # Best performers
        best_performers = df.nlargest(5, 'price_change_pct')
        print(f"\n🏆 TOP 5 PERFORMERS:")
        for _, row in best_performers.iterrows():
            print(f"  {row['symbol']}: {row['price_change_pct']:.1f}% ({row['ema_position']})")
    
    def print_detailed_results(self):
        """Print detailed results"""
        if not self.results:
            print("No results to display")
            return
            
        df = pd.DataFrame(self.results)
        
        print(f"\n🔍 DETAILED RESULTS:")
        print("=" * 150)
        
        for _, row in df.iterrows():
            print(f"\n📈 {row['symbol']}")
            print(f"   Signal Date: {row['signal_date'].strftime('%Y-%m-%d %H:%M')}")
            print(f"   Signal Price: ${row['signal_price']:.2f} ({row['signal_body_pct']:.1f}% body)")
            print(f"   Current Price: ${row['current_price']:.2f} ({row['price_change_pct']:+.1f}%)")
            print(f"   EMA Position: {row['ema_position']}")
            print(f"   Pattern: {row['consolidation_pattern']}")
            print(f"   Max Gain: {row['max_gain_pct']:.1f}% | Max Loss: {row['max_loss_pct']:.1f}%")
            print(f"   Days Since Signal: {row['days_since_signal']}")
            print(f"   EMAs: 10=${row['ema10']:.2f}, 20=${row['ema20']:.2f}, 50=${row['ema50']:.2f}, 200=${row['ema200']:.2f}")

def main():
    print("🔍 Advanced Stock Filter: 4%+ Candle Scanner with Consolidation Analysis")
    print("=" * 80)
    
    # Initialize filter
    filter_tool = AdvancedStockFilter()
    
    # Get symbols
    print("Fetching stock symbols...")
    symbols = filter_tool.get_nifty_500_symbols()
    
    print(f"Found {len(symbols)} symbols to scan")
    print("\nScanning criteria:")
    print("  ✅ 4%+ bullish candle body")
    print("  ✅ 1.5x+ volume surge") 
    print("  ✅ Above 200 EMA")
    print("  ✅ Consolidation pattern analysis")
    print("  ✅ EMA position categorization")
    
    # Scan stocks (limit to 50 for demo)
    filter_tool.scan_stocks(symbols, max_stocks=50)
    
    # Save and display results
    filter_tool.save_results()
    filter_tool.print_detailed_results()

if __name__ == "__main__":
    main()

