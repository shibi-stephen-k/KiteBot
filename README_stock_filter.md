# Stock Filter: 4%+ Candle Scanner

This program finds stocks that had a 4%+ bullish candle with volume surge and categorizes them by their current position relative to EMAs.

## Features

### Signal Detection
- **4%+ bullish candle body** (close > open, body >= 4%)
- **1.5x+ volume surge** (current volume >= 1.5x 20-period average)
- **Above 200 EMA** (close > 200 EMA)

### EMA Position Categorization
- **ABOVE_20_EMA**: Price > 20 EMA (strongest)
- **BETWEEN_20_50_EMA**: Price between 20-50 EMA (good)
- **BETWEEN_50_200_EMA**: Price between 50-200 EMA (consolidating)
- **BELOW_200_EMA**: Price < 200 EMA (weakest)

## Files

1. **`simple_stock_filter.py`** - Basic version with sample stocks
2. **`advanced_stock_filter.py`** - Advanced version with Nifty 500 integration
3. **`stock_filter.py`** - Original version

## Usage

### Simple Version (Recommended)
```bash
python simple_stock_filter.py
```

### Advanced Version
```bash
python advanced_stock_filter.py
```

## Installation

```bash
pip install -r requirements_stock_filter.txt
```

## Output

The program will:
1. Scan stocks for 4%+ candles with volume surge
2. Categorize by EMA position
3. Save results to CSV
4. Display summary and detailed results

## Sample Output

```
📊 SUMMARY:
Total stocks with signals: 5

📈 EMA POSITIONS:
  ABOVE_20_EMA: 2 stocks
  BETWEEN_20_50_EMA: 2 stocks
  BETWEEN_50_200_EMA: 1 stock

📊 PERFORMANCE:
  Average price change: 2.3%
  Best performer: RELIANCE.NS (8.5%)
```

## Strategy Logic

Based on your PineScript indicator:
- Find stocks with strong 4%+ candles
- Check if they're consolidating near EMAs
- Categorize by current EMA position
- Identify consolidation patterns for potential entries

## Customization

You can modify:
- **Signal threshold**: Change `body_pct >= 4.0` to different percentage
- **Volume ratio**: Change `volume_ratio >= 1.5` to different multiplier
- **EMA periods**: Modify EMA spans (10, 20, 50, 200)
- **Stock list**: Add your preferred symbols

## Notes

- Uses 1-hour timeframe data
- Requires at least 200 candles for 200 EMA calculation
- Rate limited to avoid API restrictions
- Results saved to CSV for further analysis

