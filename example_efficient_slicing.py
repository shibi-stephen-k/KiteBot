#!/usr/bin/env python3
"""
Example of efficient order slicing using your logic.
No unnecessary delays - only delays when approaching 9 orders/second limit.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from brokers.kite import KiteBroker
import logging

def example_efficient_slicing():
    """Demonstrate the new efficient slicing logic."""
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("efficient_slicing")
    
    # Create broker
    broker = KiteBroker(
        api_key="test_key",
        access_token="test_token", 
        dry_run=True,
        logger=log
    )
    
    print("=== Efficient Order Slicing Example ===\n")
    
    # Test cases
    test_cases = [
        {"symbol": "NFO:NIFTY24123400CE", "qty": 5000, "description": "NIFTY 5K qty (3 slices)"},
        {"symbol": "BFO:SENSEX24123400CE", "qty": 3000, "description": "SENSEX 3K qty (3 slices)"},
        {"symbol": "NFO:NIFTY24123400CE", "qty": 1500, "description": "NIFTY 1.5K qty (1 slice)"},
    ]
    
    for case in test_cases:
        symbol = case["symbol"]
        qty = case["qty"]
        description = case["description"]
        
        print(f"Testing: {description}")
        print(f"Symbol: {symbol}")
        print(f"Quantity: {qty:,}")
        
        # Use the new efficient slicing method
        result = broker.place_market_sliced(
            exch_colon_symbol=symbol,
            total_qty=qty,
            side="BUY",
            product="NRML",
            variety="regular"
        )
        
        if result:
            print(f"✅ Success: {len(result)} orders placed")
            print(f"Order IDs: {result}")
        else:
            print("❌ Failed")
        
        print("-" * 50)

if __name__ == "__main__":
    example_efficient_slicing()
