# dashboard_ui.py
import tkinter as tk
from tkinter import ttk
import pandas as pd
import numpy as np
import threading
import time
from datetime import datetime
import json
import os
import toml

from core.utils import setup_logger
from strategies.tv_angles_strategy import TvAnglesParams, compute_signals
from main_tv_stateful import (
    _get_instruments_cached, live_option_chain_for_today, dummy_option_chain,
    get_bars_3m_live, get_bars_3m_dummy, _normalize_index_naive_ist
)

IST_TZ = "Asia/Kolkata"

class TradingDashboard:
    def __init__(self, root, cfg, use_live=True):
        self.root = root
        self.cfg = cfg
        self.use_live = use_live
        self.log = setup_logger("logs")
        
        # Data storage
        self.instruments_data = {}
        self.latest_prices = {}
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
        self.root.title("🚀 Live Trading Dashboard - EMA Diff Monitor")
        self.root.geometry("1400x800")
        self.root.configure(bg='#1a1a1a')
        
        # Main frame
        main_frame = tk.Frame(self.root, bg='#1a1a1a')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Title
        title_label = tk.Label(main_frame, text="📊 Live EMA Diff Dashboard", 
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
        """Setup EMA diff table like TradingView"""
        # Title
        ema_title = tk.Label(self.ema_frame, text="EMA % Diff Table + Stoch RSI", 
                            font=('Arial', 14, 'bold'), fg='#00ff00', bg='#1a1a1a')
        ema_title.pack(pady=10)
        
        # Create treeview for EMA table
        columns = ('Pair', 'Diff%', 'State', 'K-D%', 'Price', 'Time')
        self.ema_tree = ttk.Treeview(self.ema_frame, columns=columns, show='headings', height=15)
        
        # Configure columns
        for col in columns:
            self.ema_tree.heading(col, text=col)
            if col == 'Pair':
                self.ema_tree.column(col, width=80)
            elif col == 'Diff%':
                self.ema_tree.column(col, width=100)
            elif col == 'State':
                self.ema_tree.column(col, width=80)
            elif col == 'K-D%':
                self.ema_tree.column(col, width=100)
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
        
        # Create treeview for options
        columns = ('Symbol', 'LTP', '6-30%', 'State', 'Signal', 'Strike', 'Expiry')
        self.options_tree = ttk.Treeview(self.options_frame, columns=columns, show='headings', height=20)
        
        # Configure columns
        for col in columns:
            self.options_tree.heading(col, text=col)
            if col == 'Symbol':
                self.options_tree.column(col, width=120)
            elif col == 'LTP':
                self.options_tree.column(col, width=80)
            elif col == '6-30%':
                self.options_tree.column(col, width=80)
            elif col == 'State':
                self.options_tree.column(col, width=80)
            elif col == 'Signal':
                self.options_tree.column(col, width=100)
            elif col == 'Strike':
                self.options_tree.column(col, width=80)
            else:
                self.options_tree.column(col, width=100)
        
        # Scrollbar
        options_scrollbar = ttk.Scrollbar(self.options_frame, orient=tk.VERTICAL, command=self.options_tree.yview)
        self.options_tree.configure(yscrollcommand=options_scrollbar.set)
        
        # Pack
        self.options_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0))
        options_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Configure tags
        self.options_tree.tag_configure('buy_signal', foreground='#00ff00', background='#1a3d1a')
        self.options_tree.tag_configure('sell_signal', foreground='#ff0000', background='#3d1a1a')
        self.options_tree.tag_configure('neutral', foreground='#808080', background='#2a2a2a')
    
    def load_instruments(self):
        """Load trading instruments"""
        try:
            from selection.picker import which_index_for_today, build_pool, PickConfig
            
            index_name = which_index_for_today()
            if self.use_live and self.kite:
                symbols, underlying, expiries = live_option_chain_for_today(index_name, kite=self.kite, log=self.log)
            else:
                symbols, underlying, expiries = dummy_option_chain(index_name)
            
            pool = build_pool(
                symbols, underlying, expiries,
                self.cfg["trade"].get("pool_strikes", 5),
                PickConfig(
                    ltp_min=self.cfg["trade"].get("price_band_min", 80.0),
                    ltp_max=self.cfg["trade"].get("price_band_max", 300.0)
                )
            )
            
            self.instruments_data = {f'{s["exchange"]}:{s["tradingsymbol"]}': s for s in pool}
            self.status_label.config(text=f"✅ Loaded {len(self.instruments_data)} instruments")
            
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
                    time.sleep(2)  # Update every 2 seconds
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
            
            # Calculate EMA diffs
            ema_diffs = {}
            ema_pairs = [
                ('5-9', 5, 9), ('5-13', 5, 13), ('5-15', 5, 15),
                ('6-30', 6, 30), ('7-30', 7, 30), ('10-20', 10, 20)
            ]
            
            for pair_name, fast, slow in ema_pairs:
                if f'ema{fast}' in last and f'ema{slow}' in last:
                    ema_fast = last[f'ema{fast}']
                    ema_slow = last[f'ema{slow}']
                    if pd.notna(ema_fast) and ema_fast != 0:
                        diff_pct = (ema_fast - ema_slow) / ema_fast * 100.0
                        ema_diffs[pair_name] = diff_pct
            
            # Calculate Stoch RSI
            stoch_rsi = self.calculate_stoch_rsi(df)
            
            # Store data
            self.ema_data = {
                'diffs': ema_diffs,
                'stoch_rsi': stoch_rsi,
                'price': float(last['close']) if pd.notna(last['close']) else 0.0,
                'timestamp': datetime.now().strftime('%H:%M:%S')
            }
            
        except Exception as e:
            print(f"Error updating EMA data: {e}")
    
    def calculate_stoch_rsi(self, df):
        """Calculate Stochastic RSI"""
        try:
            # RSI calculation
            rsi_len = 14
            delta = df['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=rsi_len).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=rsi_len).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            
            # Stochastic RSI
            stoch_len = 14
            lowest_rsi = rsi.rolling(window=stoch_len).min()
            highest_rsi = rsi.rolling(window=stoch_len).max()
            stoch_rsi = 100 * (rsi - lowest_rsi) / (highest_rsi - lowest_rsi)
            
            # K and D
            k = stoch_rsi.rolling(window=3).mean()
            d = k.rolling(window=3).mean()
            
            # K-D diff
            if pd.notna(k.iloc[-1]) and pd.notna(d.iloc[-1]) and k.iloc[-1] != 0:
                kd_diff = (k.iloc[-1] - d.iloc[-1]) / k.iloc[-1] * 100.0
                return kd_diff
            return 0.0
            
        except Exception:
            return 0.0
    
    def update_options_data(self):
        """Update options data"""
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
                    # Calculate 6-30 EMA diff
                    df = compute_signals(bars, self.params)
                    last = df.iloc[-1]
                    
                    if 'ema6' in last and 'ema30' in last:
                        ema6 = last['ema6']
                        ema30 = last['ema30']
                        if pd.notna(ema6) and ema6 != 0:
                            diff_6_30 = (ema6 - ema30) / ema6 * 100.0
                            
                            # Determine signal
                            entry_threshold = self.cfg.get("tv_exit", {}).get("ema_6_30_entry_threshold", 1.0)
                            exit_threshold = self.cfg.get("tv_exit", {}).get("ema_6_30_exit_threshold", 0.8)
                            
                            if diff_6_30 > entry_threshold:
                                signal = "BUY"
                                signal_color = "buy_signal"
                            elif diff_6_30 < exit_threshold:
                                signal = "SELL"
                                signal_color = "sell_signal"
                            else:
                                signal = "HOLD"
                                signal_color = "neutral"
                            
                            # Store data
                            self.latest_prices[symbol] = {
                                'ltp': ltp,
                                'diff_6_30': diff_6_30,
                                'signal': signal,
                                'signal_color': signal_color,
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
            stoch_rsi = self.ema_data.get('stoch_rsi', 0.0)
            price = self.ema_data.get('price', 0.0)
            timestamp = self.ema_data.get('timestamp', '')
            
            # EMA pairs to display
            pairs = [
                ('5-9', '#ffff00'),
                ('5-13', '#ff8000'),
                ('5-15', '#00ffff'),
                ('6-30', '#00ff80'),
                ('7-30', '#ff00ff'),
                ('10-20', '#80ff00')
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
                    f"{stoch_rsi:.2f}%",
                    f"₹{price:.2f}",
                    timestamp
                ), tags=(tag,))
        
        except Exception as e:
            print(f"Error updating EMA table: {e}")
    
    def update_options_table(self):
        """Update options table"""
        try:
            # Clear existing items
            for item in self.options_tree.get_children():
                self.options_tree.delete(item)
            
            for symbol, data in self.latest_prices.items():
                ltp = data.get('ltp', 0.0)
                diff_6_30 = data.get('diff_6_30', 0.0)
                signal = data.get('signal', 'HOLD')
                signal_color = data.get('signal_color', 'neutral')
                strike = data.get('strike', 0)
                expiry = data.get('expiry', '')
                timestamp = data.get('timestamp', '')
                
                # Determine state
                if diff_6_30 > 1:
                    state = "UP"
                elif diff_6_30 >= 0:
                    state = "FLAT"
                else:
                    state = "DOWN"
                
                # Insert row
                self.options_tree.insert('', 'end', values=(
                    symbol.split(':')[-1],  # Just the symbol name
                    f"₹{ltp:.2f}",
                    f"{diff_6_30:.2f}%",
                    state,
                    signal,
                    f"{strike}",
                    str(expiry)
                ), tags=(signal_color,))
        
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
    dashboard = TradingDashboard(root, cfg, use_live=True)
    
    # Handle window closing
    root.protocol("WM_DELETE_WINDOW", dashboard.on_closing)
    
    # Start the GUI
    print("🚀 Starting Trading Dashboard...")
    print("📊 Real-time EMA diff monitoring active")
    print("🎯 Options scanner running")
    
    root.mainloop()

if __name__ == "__main__":
    main()



