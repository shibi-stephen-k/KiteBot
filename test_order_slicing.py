#!/usr/bin/env python3
"""
Test script for order slicing functionality.
This demonstrates how the new manual order slicing works.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from brokers.kite import KiteBroker
from core.utils import get_slicing_config, validate_order_size
import logging

def test_order_slicing():
    """Test the order slicing functionality with various scenarios."""
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("test_slicing")
    
    # Test configuration
    test_config = {
        "orders": {
            "max_order_size": 1800,  # NIFTY freeze limit
            "slice_delay_sec": 2.0,
            "max_slices": 10,
            "manual_slice": True
        }
    }
    
    # Extract configuration
    max_order_size, slice_delay_sec, max_slices, manual_slice = get_slicing_config(test_config)
    
    # Create broker with test configuration
    broker = KiteBroker(
        api_key="test_key",
        access_token="test_token", 
        dry_run=True,
        logger=log,
        max_order_size=max_order_size,
        slice_delay_sec=slice_delay_sec,
        max_slices=max_slices
    )
    
    print("=== Order Slicing Test ===\n")
    
    # Test cases
    test_cases = [
        {"qty": 1000, "description": "Small order (no slicing needed)"},
        {"qty": 2500, "description": "Medium order (requires 2 slices)"},
        {"qty": 5000, "description": "Large order (requires 3 slices)"},
        {"qty": 20000, "description": "Very large order (requires 12 slices - should fail)"},
    ]
    
    for i, case in enumerate(test_cases, 1):
        qty = case["qty"]
        description = case["description"]
        
        print(f"Test {i}: {description}")
        print(f"  Order quantity: {qty:,}")
        
        # Validate order size
        can_handle = validate_order_size(qty, max_order_size, max_slices)
        print(f"  Can handle: {can_handle}")
        
        if can_handle:
            # Calculate slices
            slices = broker._calculate_slices(qty)
            print(f"  Slices: {slices}")
            print(f"  Total slices: {len(slices)}")
            print(f"  Total quantity: {sum(slices):,}")
        else:
            print(f"  ERROR: Order too large! Requires {(qty + max_order_size - 1) // max_order_size} slices (max: {max_slices})")
        
        print()
    
    # Test actual order placement (dry run)
    print("=== Dry Run Order Placement Test ===")
    
    # Test both BUY and SELL orders
    test_symbols = [
        ("NFO:NIFTY24123400CE", "NIFTY options"),
        ("BFO:SENSEX24123400CE", "SENSEX options")
    ]
    
    for symbol, description in test_symbols:
        print(f"\n--- Testing {description} ---")
        
        for case in test_cases[:3]:  # Test first 3 cases
            qty = case["qty"]
            print(f"\nTesting {case['description']} (qty: {qty:,})")
            
            # Test BUY order
            print(f"  BUY Order:")
            result = broker.place_market(
                exch_colon_symbol=symbol,
                qty=qty,
                side="BUY",
                product="NRML",
                variety="regular",
                autoslice=False,  # Disable Kite's autoslice
                manual_slice=True  # Use our manual slicing
            )
            
            print(f"    Result: {result}")
            if isinstance(result, list):
                print(f"    Order IDs: {result}")
            elif result:
                print(f"    Single Order ID: {result}")
            
            # Test SELL order
            print(f"  SELL Order:")
            result = broker.place_market(
                exch_colon_symbol=symbol,
                qty=qty,
                side="SELL",
                product="NRML",
                variety="regular",
                autoslice=False,  # Disable Kite's autoslice
                manual_slice=True  # Use our manual slicing
            )
            
            print(f"    Result: {result}")
            if isinstance(result, list):
                print(f"    Order IDs: {result}")
            elif result:
                print(f"    Single Order ID: {result}")

if __name__ == "__main__":
    test_order_slicing()
