# simple_dashboard.py
import tkinter as tk
from tkinter import ttk
import pandas as pd
import numpy as np
import threading
import time
from datetime import datetime
import os
import toml

from core.utils import setup_logger
from strategies.tv_angles_strategy import TvAnglesParams, compute_signals
from main_tv_stateful import (
    live_option_chain_for_today, dummy_option_chain,
    get_bars_3m_live, get_bars_3m_dummy, _normalize_index_naive_ist
)

IST_TZ = "Asia/Kolkata"

class SimpleTradingDashboard:
    def __init__(self, root, cfg, use_live=True):
        self.root = root
        self.cfg = cfg
        self.use_live = use_live
        self.log = setup_logger("logs")
        
        # Data storage
        self.instruments_data = {}
        self.ema_data = {}
        self.running = True
        
        # Initialize broker if live
        self.kite = None
        if use_live:
            from kiteconnect import KiteConnect
            api_key = cfg.get("account", {}).get("api_key", "demo")
            access = cfg.get("account", {}).get("access_token", "demo")
            self.kite = KiteConnect(api_key=api_key)
            self.kite.set_access_token(access)
        
        # Strategy parameters
        self.params = TvAnglesParams(
            slopeBars=cfg["tv"].get("slopeBars", 5),
            pctScale=cfg["tv"].get("pctScale", 100.0),
            rsiLen=cfg["tv"].get("rsiLen", 14),
            rsiPtsAt45=cfg["tv"].get("rsiPtsAt45", 1.0),
            buyAngle10=cfg["tv"].get("buyAngle10", 25.0),
            buyAngle20=cfg["tv"].get("buyAngle20", 10.0),
            exitAngle20=cfg["tv"].get("exitAngle20", 10.0),
            confirmClose=cfg["tv"].get("confirmClose", True),
            diff_5_13_threshold=cfg["tv"].get("diff_5_13_threshold", 4.0),
        )
        
        self.setup_ui()
        self.load_instruments()
        self.start_data_thread()
    
    def setup_ui(self):
        """Setup the dashboard UI"""
        self.root.title("📊 Simple EMA Diff Dashboard")
        self.root.geometry("1200x600")
        self.root.configure(bg='#1a1a1a')
        
        # Main frame
        main_frame = tk.Frame(self.root, bg='#1a1a1a')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Title
        title_label = tk.Label(main_frame, text="📊 EMA Diff Monitor", 
                              font=('Arial', 16, 'bold'), fg='#00ff00', bg='#1a1a1a')
        title_label.pack(pady=(0, 10))
        
        # Status frame
        status_frame = tk.Frame(main_frame, bg='#2a2a2a', relief=tk.RAISED, bd=1)
        status_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.status_label = tk.Label(status_frame, text="🔄 Loading instruments...", 
                                    font=('Arial', 10), fg='#ffff00', bg='#2a2a2a')
        self.status_label.pack(pady=5)
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # EMA Diff Table Tab
        self.ema_frame = tk.Frame(self.notebook, bg='#1a1a1a')
        self.notebook.add(self.ema_frame, text="📈 EMA Diff Table")
        
        # Options Monitor Tab
        self.options_frame = tk.Frame(self.notebook, bg='#1a1a1a')
        self.notebook.add(self.options_frame, text="🎯 Options Monitor")
        
        self.setup_ema_table()
        self.setup_options_table()
    
    def setup_ema_table(self):
        """Setup EMA diff table"""
        # Title
        ema_title = tk.Label(self.ema_frame, text="EMA % Diff Table", 
                            font=('Arial', 14, 'bold'), fg='#00ff00', bg='#1a1a1a')
        ema_title.pack(pady=10)
        
        # Create treeview for EMA table
        columns = ('Pair', 'Diff%', 'State', 'Price', 'Time')
        self.ema_tree = ttk.Treeview(self.ema_frame, columns=columns, show='headings', height=10)
        
        # Configure columns
        for col in columns:
            self.ema_tree.heading(col, text=col)
            if col == 'Pair':
                self.ema_tree.column(col, width=80)
            elif col == 'Diff%':
                self.ema_tree.column(col, width=100)
            elif col == 'State':
                self.ema_tree.column(col, width=80)
            elif col == 'Price':
                self.ema_tree.column(col, width=100)
            else:
                self.ema_tree.column(col, width=120)
        
        # Scrollbar
        ema_scrollbar = ttk.Scrollbar(self.ema_frame, orient=tk.VERTICAL, command=self.ema_tree.yview)
        self.ema_tree.configure(yscrollcommand=ema_scrollbar.set)
        
        # Pack
        self.ema_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0))
        ema_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Configure tags for colors
        self.ema_tree.tag_configure('up', foreground='#00ff00', background='#1a3d1a')
        self.ema_tree.tag_configure('flat', foreground='#808080', background='#2a2a2a')
        self.ema_tree.tag_configure('down', foreground='#ff0000', background='#3d1a1a')
    
    def setup_options_table(self):
        """Setup options monitoring table"""
        # Title
        options_title = tk.Label(self.options_frame, text="🎯 Live Options Monitor", 
                               font=('Arial', 14, 'bold'), fg='#00ff00', bg='#1a1a1a')
        options_title.pack(pady=10)
        
        # Create treeview for options - EXACTLY as you want
        columns = ('Symbol', 'Price', '6-30%', '7-30%', '10-20%', '5-13%', '5-15%', '2-10%')
        self.options_tree = ttk.Treeview(self.options_frame, columns=columns, show='headings', height=20)
        
        # Configure columns
        for col in columns:
            self.options_tree.heading(col, text=col)
            if col == 'Symbol':
                self.options_tree.column(col, width=150)
            elif col == 'Price':
                self.options_tree.column(col, width=80)
            else:
                self.options_tree.column(col, width=80)  # All EMA diff columns same width
        
        # Scrollbar
        options_scrollbar = ttk.Scrollbar(self.options_frame, orient=tk.VERTICAL, command=self.options_tree.yview)
        self.options_tree.configure(yscrollcommand=options_scrollbar.set)
        
        # Pack
        self.options_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0))
        options_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Configure tags for EMA diff colors
        self.options_tree.tag_configure('up', foreground='#00ff00', background='#1a3d1a')
        self.options_tree.tag_configure('flat', foreground='#808080', background='#2a2a2a')
        self.options_tree.tag_configure('down', foreground='#ff0000', background='#3d1a1a')
    
    def load_instruments(self):
        """Load trading instruments - including expired options"""
        try:
            from selection.picker import which_index_for_today, build_pool, PickConfig
            from datetime import datetime, timedelta
            
            index_name = which_index_for_today()
            if self.use_live and self.kite:
                # Get instruments for current and past expiries
                instruments = self.kite.instruments()
                
                # Filter for options
                option_instruments = [
                    inst for inst in instruments 
                    if inst.get("instrument_type") in ("CE", "PE") 
                    and inst.get("name") == index_name
                    and inst.get("exchange") in ("NFO", "BFO")
                ]
                
                # Get expiries (current + last 2 expired)
                today = datetime.now().date()
                all_expiries = sorted(set(inst["expiry"] for inst in option_instruments if inst.get("expiry")))
                
                # Include current + last 2 expired expiries
                relevant_expiries = [exp for exp in all_expiries if exp >= today - timedelta(days=30)]
                
                # Filter instruments by relevant expiries
                filtered_instruments = [
                    inst for inst in option_instruments 
                    if inst.get("expiry") in relevant_expiries
                ]
                
                # Get LTP for all instruments
                symbols = []
                for inst in filtered_instruments:
                    try:
                        symbol = f'{inst["exchange"]}:{inst["tradingsymbol"]}'
                        ltp_data = self.kite.ltp([symbol])
                        ltp = float(ltp_data[symbol]["last_price"])
                        
                        # Include if price is reasonable (not 0 or very high)
                        if 10 <= ltp <= 1000:
                            symbols.append({
                                "tradingsymbol": inst["tradingsymbol"],
                                "strike": float(inst["strike"]),
                                "expiry": inst["expiry"],
                                "instrument_type": inst["instrument_type"],
                                "exchange": inst["exchange"],
                                "ltp": ltp,
                                "lot_size": int(inst.get("lot_size", 1)),
                                "instrument_token": int(inst["instrument_token"]),
                            })
                    except:
                        continue
                
                underlying = None
                expiries = relevant_expiries
                
            else:
                symbols, underlying, expiries = dummy_option_chain(index_name)
            
            # Build pool with relaxed criteria to include expired options
            pool = build_pool(
                symbols, underlying, expiries,
                self.cfg["trade"].get("pool_strikes", 10),  # More strikes
                PickConfig(ltp_min=10, ltp_max=1000)  # Wider price range
            )
            
            self.instruments_data = {f'{s["exchange"]}:{s["tradingsymbol"]}': s for s in pool}
            self.status_label.config(text=f"✅ Loaded {len(self.instruments_data)} instruments (including expired)")
            
        except Exception as e:
            self.status_label.config(text=f"❌ Error loading instruments: {str(e)}")
    
    def start_data_thread(self):
        """Start data update thread"""
        def update_data():
            while self.running:
                try:
                    self.update_ema_data()
                    self.update_options_data()
                    self.root.after(0, self.refresh_tables)
                    time.sleep(3)  # Update every 3 seconds
                except Exception as e:
                    print(f"Error in data thread: {e}")
                    time.sleep(5)
        
        self.data_thread = threading.Thread(target=update_data, daemon=True)
        self.data_thread.start()
    
    def update_ema_data(self):
        """Update EMA diff calculations"""
        try:
            # Get current instrument for EMA calculation
            if not self.instruments_data:
                return
            
            # Use first instrument for EMA calculation
            symbol = list(self.instruments_data.keys())[0]
            instrument_data = self.instruments_data[symbol]
            
            # Get bars
            if self.use_live and self.kite:
                bars = get_bars_3m_live(instrument_data, n=400, kite=self.kite)
            else:
                bars = get_bars_3m_dummy(symbol, n=400)
            
            if bars.empty:
                return
            
            # Calculate signals
            df = compute_signals(bars, self.params)
            last = df.iloc[-1]
            
            # Calculate EMA diffs - ONLY the pairs you want
            ema_diffs = {}
            ema_pairs = [
                ('6-30', 6, 30),
                ('7-30', 7, 30),
                ('5-9', 5, 9),
                ('5-13', 5, 13),
                ('5-15', 5, 15),
                ('2-10', 2, 10)
            ]
            
            for pair_name, fast, slow in ema_pairs:
                if f'ema{fast}' in last and f'ema{slow}' in last:
                    ema_fast = last[f'ema{fast}']
                    ema_slow = last[f'ema{slow}']
                    if pd.notna(ema_fast) and ema_fast != 0:
                        diff_pct = (ema_fast - ema_slow) / ema_fast * 100.0
                        ema_diffs[pair_name] = diff_pct
            
            # Store data
            self.ema_data = {
                'diffs': ema_diffs,
                'price': float(last['close']) if pd.notna(last['close']) else 0.0,
                'timestamp': datetime.now().strftime('%H:%M:%S')
            }
            
        except Exception as e:
            print(f"Error updating EMA data: {e}")
    
    def update_options_data(self):
        """Update options data - calculate ALL EMA diffs for each option"""
        try:
            for symbol, instrument_data in self.instruments_data.items():
                # Get current price
                if self.use_live and self.kite:
                    try:
                        ltp_data = self.kite.ltp([symbol])
                        ltp = float(ltp_data[symbol]["last_price"])
                    except:
                        ltp = 150.0  # Fallback
                else:
                    ltp = 150.0  # Dummy price
                
                # Get bars for EMA calculation
                if self.use_live and self.kite:
                    bars = get_bars_3m_live(instrument_data, n=400, kite=self.kite)
                else:
                    bars = get_bars_3m_dummy(symbol, n=400)
                
                if not bars.empty:
                    # Calculate signals
                    df = compute_signals(bars, self.params)
                    last = df.iloc[-1]
                    
                    # Calculate ALL EMA diffs for this option
                    ema_diffs = {}
                    ema_pairs = [
                        ('6-30', 6, 30),
                        ('7-30', 7, 30),
                        ('10-20', 10, 20),
                        ('5-13', 5, 13),
                        ('5-15', 5, 15),
                        ('2-10', 2, 10)
                    ]
                    
                    for pair_name, fast, slow in ema_pairs:
                        if f'ema{fast}' in last and f'ema{slow}' in last:
                            ema_fast = last[f'ema{fast}']
                            ema_slow = last[f'ema{slow}']
                            if pd.notna(ema_fast) and ema_fast != 0:
                                diff_pct = (ema_fast - ema_slow) / ema_fast * 100.0
                                ema_diffs[pair_name] = diff_pct
                            else:
                                ema_diffs[pair_name] = 0.0
                        else:
                            ema_diffs[pair_name] = 0.0
                    
                    # Store data with ALL EMA diffs
                    self.latest_prices = getattr(self, 'latest_prices', {})
                    self.latest_prices[symbol] = {
                        'ltp': ltp,
                        'ema_diffs': ema_diffs,
                        'strike': instrument_data.get('strike', 0),
                        'expiry': instrument_data.get('expiry', ''),
                        'timestamp': datetime.now().strftime('%H:%M:%S')
                    }
        
        except Exception as e:
            print(f"Error updating options data: {e}")
    
    def refresh_tables(self):
        """Refresh the UI tables"""
        try:
            # Update EMA table
            self.update_ema_table()
            
            # Update options table
            self.update_options_table()
            
            # Update status
            self.status_label.config(text=f"🔄 Last update: {datetime.now().strftime('%H:%M:%S')}")
            
        except Exception as e:
            print(f"Error refreshing tables: {e}")
    
    def update_ema_table(self):
        """Update EMA diff table"""
        try:
            # Clear existing items
            for item in self.ema_tree.get_children():
                self.ema_tree.delete(item)
            
            if not self.ema_data:
                return
            
            ema_diffs = self.ema_data.get('diffs', {})
            price = self.ema_data.get('price', 0.0)
            timestamp = self.ema_data.get('timestamp', '')
            
            # EMA pairs to display - ONLY the ones you want
            pairs = [
                ('6-30', '#00ff80'),
                ('7-30', '#ff00ff'),
                ('5-9', '#ffff00'),
                ('5-13', '#ff8000'),
                ('5-15', '#00ffff'),
                ('2-10', '#80ff00')
            ]
            
            for pair_name, color in pairs:
                diff_pct = ema_diffs.get(pair_name, 0.0)
                
                # Determine state and color
                if diff_pct > 1:
                    state = "UP"
                    tag = 'up'
                elif diff_pct >= 0:
                    state = "FLAT"
                    tag = 'flat'
                else:
                    state = "DOWN"
                    tag = 'down'
                
                # Insert row
                self.ema_tree.insert('', 'end', values=(
                    pair_name,
                    f"{diff_pct:.2f}%",
                    state,
                    f"₹{price:.2f}",
                    timestamp
                ), tags=(tag,))
        
        except Exception as e:
            print(f"Error updating EMA table: {e}")
    
    def update_options_table(self):
        """Update options table - show ALL EMA diffs for each option"""
        try:
            # Clear existing items
            for item in self.options_tree.get_children():
                self.options_tree.delete(item)
            
            latest_prices = getattr(self, 'latest_prices', {})
            for symbol, data in latest_prices.items():
                ltp = data.get('ltp', 0.0)
                ema_diffs = data.get('ema_diffs', {})
                strike = data.get('strike', 0)
                expiry = data.get('expiry', '')
                timestamp = data.get('timestamp', '')
                
                # Get all EMA diff values
                diff_6_30 = ema_diffs.get('6-30', 0.0)
                diff_7_30 = ema_diffs.get('7-30', 0.0)
                diff_10_20 = ema_diffs.get('10-20', 0.0)
                diff_5_13 = ema_diffs.get('5-13', 0.0)
                diff_5_15 = ema_diffs.get('5-15', 0.0)
                diff_2_10 = ema_diffs.get('2-10', 0.0)
                
                # Insert row with ALL EMA diffs
                self.options_tree.insert('', 'end', values=(
                    symbol.split(':')[-1],  # Just the symbol name
                    f"₹{ltp:.2f}",
                    f"{diff_6_30:.2f}%",
                    f"{diff_7_30:.2f}%",
                    f"{diff_10_20:.2f}%",
                    f"{diff_5_13:.2f}%",
                    f"{diff_5_15:.2f}%",
                    f"{diff_2_10:.2f}%"
                ))
        
        except Exception as e:
            print(f"Error updating options table: {e}")
    
    def on_closing(self):
        """Handle window closing"""
        self.running = False
        self.root.destroy()

def main():
    """Main function to run the dashboard"""
    # Load config
    cfg = toml.load("config.toml") if os.path.exists("config.toml") else {
        "bot": {"log_dir": "logs", "state_path": "state.json", "dry_run": True},
        "tv": {
            "slopeBars": 5, "pctScale": 100.0, "rsiLen": 14, "rsiPtsAt45": 1.0,
            "buyAngle10": 25.0, "buyAngle20": 10.0, "buyAngleRSI": 45.0,
            "exitAngle20": 10.0, "confirmClose": True,
            "minBuyDiffPct": 2.0
        },
        "tv_exit": {
            "profit_take_pct": 10.0,
            "ema_6_30_entry_threshold": 1.0,
            "ema_6_30_exit_threshold": 0.8
        },
        "capital": {"total": 100000, "max_deploy": 14000, "slippage_pct": 0.10},
        "trade": {"scan_both": True, "tiebreak": "FIRST", "pool_strikes": 5},
        "limits": {"min_order_gap_sec": 1.0, "square_off_enable": True, "square_off_time": "15:20"}
    }
    
    # Create root window
    root = tk.Tk()
    
    # Create dashboard
    dashboard = SimpleTradingDashboard(root, cfg, use_live=True)
    
    # Handle window closing
    root.protocol("WM_DELETE_WINDOW", dashboard.on_closing)
    
    # Start the GUI
    print("🚀 Starting Simple EMA Dashboard...")
    print("📊 Monitoring: 6-30, 7-30, 5-9, 5-13, 5-15, 2-10")
    print("🎯 Options scanner running")
    
    root.mainloop()

if __name__ == "__main__":
    main()
