# find_expired_option.py
import pandas as pd
from datetime import datetime, timedelta
import toml
import os

def find_expired_sensex_options():
    """Find expired SENSEX options from last Tuesday (14th)"""
    
    # Load config
    cfg = toml.load("config.toml") if os.path.exists("config.toml") else {}
    api_key = cfg.get("account", {}).get("api_key", "demo")
    access = cfg.get("account", {}).get("access_token", "demo")
    
    if api_key == "demo" or access == "demo":
        print("Error: Please add your API credentials to config.toml")
        return
    
    from kiteconnect import KiteConnect
    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(access)
    
    try:
        # Get all instruments
        instruments = kite.instruments()
        
        # Filter for SENSEX options
        sensex_options = [
            inst for inst in instruments 
            if inst.get("name") == "SENSEX"
            and inst.get("instrument_type") in ("CE", "PE")
            and inst.get("exchange") == "BFO"
        ]
        
        print(f"Found {len(sensex_options)} SENSEX options")
        
        # Show unique expiry dates
        unique_expiries = set()
        for inst in sensex_options:
            expiry = inst.get("expiry")
            if expiry:
                unique_expiries.add(expiry)
        
        print(f"\nUnique expiry dates found:")
        for expiry in sorted(unique_expiries)[:10]:  # Show first 10
            print(f"  {expiry}")
        
        if len(unique_expiries) > 10:
            print(f"  ... and {len(unique_expiries) - 10} more")
        
        # Find options expiring on 16th (last Thursday)
        target_date = datetime(2025, 1, 16).date()  # Last Thursday
        
        expired_options = []
        for inst in sensex_options:
            expiry = inst.get("expiry")
            if expiry and expiry == target_date:  # Exact match for 16th
                expired_options.append(inst)
        
        # Also show some recent expired options
        print(f"\nRecent SENSEX options (last 30 days):")
        print("=" * 80)
        
        recent_options = []
        for inst in sensex_options:
            expiry = inst.get("expiry")
            if expiry and (datetime.now().date() - expiry).days <= 30 and expiry < datetime.now().date():
                recent_options.append(inst)
        
        # Show first 20 recent options
        for opt in sorted(recent_options, key=lambda x: x.get("expiry"), reverse=True)[:20]:
            print(f"Token: {opt['instrument_token']}")
            print(f"Symbol: {opt['tradingsymbol']}")
            print(f"Strike: {opt['strike']}")
            print(f"Type: {opt['instrument_type']}")
            print(f"Expiry: {opt['expiry']}")
            print(f"Days since expiry: {(datetime.now().date() - opt['expiry']).days}")
            print("-" * 40)
        
        print(f"\nOptions expiring around {target_date}:")
        print("=" * 80)
        
        for opt in sorted(expired_options, key=lambda x: (x.get("expiry"), x.get("strike"))):
            print(f"Token: {opt['instrument_token']}")
            print(f"Symbol: {opt['tradingsymbol']}")
            print(f"Strike: {opt['strike']}")
            print(f"Type: {opt['instrument_type']}")
            print(f"Expiry: {opt['expiry']}")
            print(f"Exchange: {opt['exchange']}")
            print("-" * 40)
        
        return expired_options
        
    except Exception as e:
        print(f"Error: {e}")
        return []

if __name__ == "__main__":
    find_expired_sensex_options()
