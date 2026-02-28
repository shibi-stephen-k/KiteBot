# clean_dashboard.py - Clean table format like TradingView
import tkinter as tk
from tkinter import ttk
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import threading
import time
import toml
import os
import sys

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from brokers.kite import KiteBroker
from strategies.tv_angles_strategy import compute_signals

class CleanDashboard:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Options Dashboard - EMA Analysis")
        self.root.geometry("1400x800")
        
        # Load config
        self.cfg = toml.load("config.toml") if os.path.exists("config.toml") else {}
        self.api_key = self.cfg.get("account", {}).get("api_key", "demo")
        self.access = self.cfg.get("account", {}).get("access_token", "demo")
        
        if self.api_key == "demo" or self.access == "demo":
            print("Error: Please add your API credentials to config.toml")
            return
        
        # Initialize broker
        self.broker = KiteBroker(self.api_key, self.access)
        
        # Data storage
        self.options_data = {}
        self.instruments = []
        
        self.setup_ui()
        self.load_instruments()
        self.start_data_updates()
    
    def setup_ui(self):
        """Setup the clean table UI"""
        # Main frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Title
        title_label = ttk.Label(main_frame, text="Options Dashboard - EMA Analysis", 
                               font=("Arial", 16, "bold"))
        title_label.pack(pady=(0, 10))
        
        # Status label
        self.status_label = ttk.Label(main_frame, text="Loading...", font=("Arial", 10))
        self.status_label.pack(pady=(0, 10))
        
        # Create treeview for the table
        columns = ('Symbol', 'Price', '6-30%', '7-30%', '10-20%', '5-13%', '5-15%', '2-10%')
        
        self.tree = ttk.Treeview(main_frame, columns=columns, show='headings', height=20)
        
        # Configure columns
        self.tree.heading('Symbol', text='Symbol')
        self.tree.heading('Price', text='Price')
        self.tree.heading('6-30%', text='6-30%')
        self.tree.heading('7-30%', text='7-30%')
        self.tree.heading('10-20%', text='10-20%')
        self.tree.heading('5-13%', text='5-13%')
        self.tree.heading('5-15%', text='5-15%')
        self.tree.heading('2-10%', text='2-10%')
        
        # Column widths
        self.tree.column('Symbol', width=200)
        self.tree.column('Price', width=80)
        self.tree.column('6-30%', width=80)
        self.tree.column('7-30%', width=80)
        self.tree.column('10-20%', width=80)
        self.tree.column('5-13%', width=80)
        self.tree.column('5-15%', width=80)
        self.tree.column('2-10%', width=80)
        
        # Scrollbar
        scrollbar = ttk.Scrollbar(main_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        
        # Pack tree and scrollbar
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Configure tags for coloring
        self.tree.tag_configure('positive', background='#d4edda', foreground='#155724')
        self.tree.tag_configure('negative', background='#f8d7da', foreground='#721c24')
        self.tree.tag_configure('neutral', background='white', foreground='black')
    
    def load_instruments(self):
        """Load NIFTY options within price range"""
        try:
            instruments = self.broker.kite.instruments()
            
            # Get price band from config
            price_min = self.cfg.get("trade", {}).get("price_band_min", 80.0)
            price_max = self.cfg.get("trade", {}).get("price_band_max", 300.0)
            
            # Filter for NIFTY options in configured price range
            nifty_options = []
            for inst in instruments:
                if (inst.get("name") == "NIFTY" and 
                    inst.get("instrument_type") in ("CE", "PE") and 
                    inst.get("exchange") == "NFO"):
                    
                    # Get current price to filter by range
                    try:
                        ltp = self.broker.kite.ltp([f"NFO:{inst['tradingsymbol']}"])
                        price = ltp[f"NFO:{inst['tradingsymbol']}"]['last_price']
                        
                        if price_min <= price <= price_max:
                            nifty_options.append({
                                'token': inst['instrument_token'],
                                'symbol': inst['tradingsymbol'],
                                'strike': inst['strike'],
                                'type': inst['instrument_type'],
                                'expiry': inst['expiry'],
                                'price': price
                            })
                    except:
                        continue
            
            # Sort by strike price
            self.instruments = sorted(nifty_options, key=lambda x: x['strike'])
            self.status_label.config(text=f"Loaded {len(self.instruments)} options")
            
        except Exception as e:
            self.status_label.config(text=f"Error loading instruments: {e}")
    
    def calculate_ema_diffs(self, symbol, token):
        """Calculate EMA diffs for a symbol"""
        try:
            # Get last 50 candles (3-minute data)
            end_date = datetime.now().date()
            start_date = end_date - timedelta(days=5)
            
            df = self.broker.get_historical_data(
                token=token,
                from_date=start_date,
                to_date=end_date,
                interval="3minute"
            )
            
            if df is None or df.empty or len(df) < 30:
                return None
            
            # Calculate signals
            signals = compute_signals(df)
            if signals is None or signals.empty:
                return None
            
            # Get latest values
            latest = signals.iloc[-1]
            
            # Calculate EMA diffs
            ema_diffs = {}
            
            # 6-30 EMA diff
            if 'ema6' in latest and 'ema30' in latest:
                ema6 = latest['ema6']
                ema30 = latest['ema30']
                if not pd.isna(ema6) and not pd.isna(ema30) and ema30 != 0:
                    ema_diffs['6_30'] = ((ema6 - ema30) / ema30) * 100
                else:
                    ema_diffs['6_30'] = 0
            else:
                ema_diffs['6_30'] = 0
            
            # 7-30 EMA diff
            if 'ema7' in latest and 'ema30' in latest:
                ema7 = latest['ema7']
                ema30 = latest['ema30']
                if not pd.isna(ema7) and not pd.isna(ema30) and ema30 != 0:
                    ema_diffs['7_30'] = ((ema7 - ema30) / ema30) * 100
                else:
                    ema_diffs['7_30'] = 0
            else:
                ema_diffs['7_30'] = 0
            
            # 10-20 EMA diff
            if 'ema10' in latest and 'ema20' in latest:
                ema10 = latest['ema10']
                ema20 = latest['ema20']
                if not pd.isna(ema10) and not pd.isna(ema20) and ema20 != 0:
                    ema_diffs['10_20'] = ((ema10 - ema20) / ema20) * 100
                else:
                    ema_diffs['10_20'] = 0
            else:
                ema_diffs['10_20'] = 0
            
            # 5-13 EMA diff
            if 'ema5' in latest and 'ema13' in latest:
                ema5 = latest['ema5']
                ema13 = latest['ema13']
                if not pd.isna(ema5) and not pd.isna(ema13) and ema13 != 0:
                    ema_diffs['5_13'] = ((ema5 - ema13) / ema13) * 100
                else:
                    ema_diffs['5_13'] = 0
            else:
                ema_diffs['5_13'] = 0
            
            # 5-15 EMA diff
            if 'ema5' in latest and 'ema15' in latest:
                ema5 = latest['ema5']
                ema15 = latest['ema15']
                if not pd.isna(ema5) and not pd.isna(ema15) and ema15 != 0:
                    ema_diffs['5_15'] = ((ema5 - ema15) / ema15) * 100
                else:
                    ema_diffs['5_15'] = 0
            else:
                ema_diffs['5_15'] = 0
            
            # 2-10 EMA diff
            if 'ema2' in latest and 'ema10' in latest:
                ema2 = latest['ema2']
                ema10 = latest['ema10']
                if not pd.isna(ema2) and not pd.isna(ema10) and ema10 != 0:
                    ema_diffs['2_10'] = ((ema2 - ema10) / ema10) * 100
                else:
                    ema_diffs['2_10'] = 0
            else:
                ema_diffs['2_10'] = 0
            
            return ema_diffs
            
        except Exception as e:
            print(f"Error calculating EMA diffs for {symbol}: {e}")
            return None
    
    def update_table(self):
        """Update the table with current data"""
        try:
            # Clear existing items
            for item in self.tree.get_children():
                self.tree.delete(item)
            
            # Update each option
            for inst in self.instruments:
                symbol = inst['symbol']
                token = inst['token']
                price = inst['price']
                
                # Calculate EMA diffs
                ema_diffs = self.calculate_ema_diffs(symbol, token)
                
                if ema_diffs is None:
                    # No data available
                    values = (
                        symbol,
                        f"{price:.2f}",
                        "N/A", "N/A", "N/A", "N/A", "N/A", "N/A"
                    )
                    self.tree.insert('', 'end', values=values, tags=('neutral',))
                else:
                    # Format values
                    values = (
                        symbol,
                        f"{price:.2f}",
                        f"{ema_diffs['6_30']:.2f}",
                        f"{ema_diffs['7_30']:.2f}",
                        f"{ema_diffs['10_20']:.2f}",
                        f"{ema_diffs['5_13']:.2f}",
                        f"{ema_diffs['5_15']:.2f}",
                        f"{ema_diffs['2_10']:.2f}"
                    )
                    
                    # Determine row color based on 6-30 EMA diff (our main strategy)
                    if ema_diffs['6_30'] > 1.0:
                        tag = 'positive'
                    elif ema_diffs['6_30'] < 0:
                        tag = 'negative'
                    else:
                        tag = 'neutral'
                    
                    self.tree.insert('', 'end', values=values, tags=(tag,))
            
            # Update status
            self.status_label.config(text=f"Updated at {datetime.now().strftime('%H:%M:%S')} - {len(self.instruments)} options")
            
        except Exception as e:
            self.status_label.config(text=f"Update error: {e}")
    
    def start_data_updates(self):
        """Start the data update thread"""
        def update_loop():
            while True:
                try:
                    # Update prices
                    if self.instruments:
                        symbols = [f"NFO:{inst['symbol']}" for inst in self.instruments]
                        ltp_data = self.broker.kite.ltp(symbols)
                        
                        for inst in self.instruments:
                            symbol = f"NFO:{inst['symbol']}"
                            if symbol in ltp_data:
                                inst['price'] = ltp_data[symbol]['last_price']
                    
                    # Update table
                    self.root.after(0, self.update_table)
                    
                except Exception as e:
                    print(f"Update error: {e}")
                
                time.sleep(10)  # Update every 10 seconds
        
        # Start update thread
        update_thread = threading.Thread(target=update_loop, daemon=True)
        update_thread.start()
    
    def run(self):
        """Start the dashboard"""
        self.root.mainloop()

if __name__ == "__main__":
    dashboard = CleanDashboard()
    dashboard.run()










