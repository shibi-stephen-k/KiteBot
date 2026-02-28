# brokers/kite.py
import time
from typing import List, Optional, Dict, Any
from kiteconnect import KiteConnect, exceptions as kex

class KiteBroker:
    def __init__(self, api_key: str, access_token: str, dry_run: bool = True, logger=None, 
                 max_order_size: int = 1800, slice_delay_sec: float = 2.0, max_slices: int = 10):
        self.log = logger
        self.dry = bool(dry_run)
        self.kite = KiteConnect(api_key=api_key)
        self.kite.set_access_token(access_token)
        
        # Order slicing configuration
        self.max_order_size = max_order_size
        self.slice_delay_sec = slice_delay_sec
        self.max_slices = max_slices

    # --- helpers ------------------------------------------------------------
    def _sleep(self, attempt):
        wait = 0.8 * (attempt + 1)  # 0.8s, 1.6s, 2.4s, ...
        if self.log: self.log.warning(f"Retrying in {wait:.1f}s...")
        time.sleep(wait)

    def _should_retry(self, e: Exception) -> bool:
        return isinstance(e, (kex.NetworkException, kex.DataException, kex.InternalException))
    
    def _get_freeze_limit(self, exch_colon_symbol: str) -> int:
        """
        Get the appropriate freeze limit based on the instrument.
        NIFTY options (NFO): 1800 quantity (24 lots × 75)
        SENSEX options (BFO): 1000 quantity (50 lots × 20)
        BANKNIFTY options (NFO): 1000 quantity (50 lots × 20)
        Default: use configured max_order_size
        """
        if ":" not in exch_colon_symbol:
            return self.max_order_size
        
        exch, symbol = exch_colon_symbol.split(":", 1)
        
        # Check exchange and symbol combination
        if exch.upper() == "NFO" and "NIFTY" in symbol.upper() and "BANKNIFTY" not in symbol.upper():
            return 1800  # NIFTY on NFO freeze limit (but not BANKNIFTY)
        elif exch.upper() == "BFO" and "SENSEX" in symbol.upper():
            return 1000  # SENSEX on BFO freeze limit
        elif exch.upper() == "NFO" and "BANKNIFTY" in symbol.upper():
            return 1000  # BANKNIFTY on NFO freeze limit
        else:
            return self.max_order_size
    
    def _calculate_slices(self, total_qty: int, exch_colon_symbol: str) -> List[int]:
        """
        Calculate how to slice a large order into smaller chunks.
        Uses instrument-specific freeze limits.
        Returns a list of quantities for each slice.
        """
        freeze_limit = self._get_freeze_limit(exch_colon_symbol)
        
        if total_qty <= freeze_limit:
            return [total_qty]
        
        num_slices = (total_qty + freeze_limit - 1) // freeze_limit
        if num_slices > self.max_slices:
            if self.log:
                self.log.warning(f"Order too large: {total_qty} requires {num_slices} slices (max: {self.max_slices}) for {exch_colon_symbol}")
            return []
        
        slices = []
        remaining = total_qty
        
        for i in range(num_slices):
            if i == num_slices - 1:  # Last slice gets remaining quantity
                slice_qty = remaining
            else:
                slice_qty = min(freeze_limit, remaining)
            
            slices.append(slice_qty)
            remaining -= slice_qty
        
        return slices
    
    def _place_single_order(self, exch_colon_symbol: str, qty: int, side: str, 
                           product: str, variety: str, rate_limiter=None) -> Optional[str]:
        """
        Place a single order with retries. Returns order_id or None on failure.
        """
        side = side.upper()
        if self.dry:
            if self.log: 
                self.log.info(f"[DRY] {side} {exch_colon_symbol} x{qty} @ MARKET")
            return f"DRY_ORDER_{qty}"
        
        exch, ts = exch_colon_symbol.split(":", 1)
        params = dict(
            variety=variety,
            exchange=exch,
            tradingsymbol=ts,
            transaction_type=self.kite.TRANSACTION_TYPE_BUY if side == "BUY" else self.kite.TRANSACTION_TYPE_SELL,
            quantity=int(qty),
            product=product,
            order_type=self.kite.ORDER_TYPE_MARKET,
            validity=self.kite.VALIDITY_DAY,
        )
        
        for attempt in range(6):
            try:
                order_id = self.kite.place_order(**params)
                if self.log: 
                    self.log.info(f"Order placed: id={order_id}, qty={qty}")
                return order_id
            except kex.TokenException as e:
                if self.log: 
                    self.log.error(f"Token error on place_order: {e}")
                raise
            except Exception as e:
                if self.log: 
                    self.log.warning(f"place_order failed (attempt {attempt + 1}): {e}")
                if not self._should_retry(e) or attempt == 5:
                    if self.log: 
                        self.log.error(f"place_order: giving up after retries for qty={qty}")
                    return None
                self._sleep(attempt)
        
        return None

    # --- public API used by main -------------------------------------------
    def ltp(self, exch_colon_symbol: str) -> float:
        if self.dry:
            return 150.0  # stub in dry-run

        for attempt in range(6):
            try:
                data = self.kite.ltp([exch_colon_symbol])
                return float(data[exch_colon_symbol]["last_price"])
            except Exception as e:
                if self.log: self.log.warning(f"ltp() failed: {e}")
                if not self._should_retry(e) or attempt == 5:
                    raise
                self._sleep(attempt)

    def place_market(self, exch_colon_symbol: str, qty: int, side: str,
                     product: str = "MIS", variety: str = "regular", autoslice: bool = False, 
                     rate_limiter=None, manual_slice: bool = True):
        """
        Robust market order with manual slicing support.
        Returns order_id(s) or None on final failure.
        For sliced orders, returns a list of order IDs or None if any slice fails.
        """
        side = side.upper()
        
        # Calculate slices if manual slicing is enabled and order is large
        freeze_limit = self._get_freeze_limit(exch_colon_symbol)
        if manual_slice and qty > freeze_limit:
            slices = self._calculate_slices(qty, exch_colon_symbol)
            if not slices:
                if self.log:
                    self.log.error(f"Order too large to slice: {qty} (max allowed: {freeze_limit * self.max_slices}) for {exch_colon_symbol}")
                return None
            
            if self.log:
                self.log.info(f"Slicing order: {qty} -> {slices} (total slices: {len(slices)}, freeze limit: {freeze_limit})")
            
            return self._place_sliced_order(exch_colon_symbol, slices, side, product, variety, rate_limiter)
        else:
            # Single order - use existing logic but with improved error handling
            if rate_limiter:
                rate_limiter.wait_for_rate_limit(1)
            
            return self._place_single_order(exch_colon_symbol, qty, side, product, variety, rate_limiter)
    
    def _place_sliced_order(self, exch_colon_symbol: str, slices: List[int], side: str,
                           product: str, variety: str, rate_limiter=None) -> Optional[List[str]]:
        """
        Place a sliced order by executing multiple smaller orders.
        Uses smart rate limiting - only delays if approaching 9 orders/second limit.
        Returns list of order IDs or None if any slice fails.
        """
        order_ids = []
        orders_this_second = 0
        current_second = int(time.time())
        
        for i, slice_qty in enumerate(slices):
            if self.log:
                self.log.info(f"Placing slice {i+1}/{len(slices)}: qty={slice_qty}")
            
            # Smart rate limiting - only delay if approaching 9 orders/second
            now_second = int(time.time())
            if now_second == current_second:
                orders_this_second += 1
                if orders_this_second >= 9:  # Approaching limit
                    if self.log:
                        self.log.info(f"Rate limit approaching ({orders_this_second}/9), waiting 1 second...")
                    time.sleep(1.1)  # Wait for next second
                    current_second = int(time.time())
                    orders_this_second = 0
            else:
                current_second = now_second
                orders_this_second = 1
            
            # Handle rate limiting for each slice
            if rate_limiter:
                rate_limiter.wait_for_rate_limit(1)
            
            order_id = self._place_single_order(exch_colon_symbol, slice_qty, side, product, variety, rate_limiter)
            
            if order_id is None:
                if self.log:
                    self.log.error(f"Slice {i+1} failed, stopping execution. Completed: {len(order_ids)} slices")
                return None
            
            order_ids.append(order_id)
        
        if self.log:
            self.log.info(f"All slices completed: {len(order_ids)} orders placed")
        
        return order_ids
    
    def place_market_sliced(self, exch_colon_symbol: str, total_qty: int, side: str,
                           product: str = "NRML", variety: str = "regular", 
                           rate_limiter=None) -> Optional[List[str]]:
        """
        Efficient order slicing using your logic - no unnecessary delays.
        Only delays when approaching 9 orders/second limit.
        """
        side = side.upper()
        freeze_limit = self._get_freeze_limit(exch_colon_symbol)
        
        if total_qty <= freeze_limit:
            # Single order - no slicing needed
            if rate_limiter:
                rate_limiter.wait_for_rate_limit(1)
            order_id = self._place_single_order(exch_colon_symbol, total_qty, side, product, variety, rate_limiter)
            return [order_id] if order_id else None
        
        # Slicing logic
        order_ids = []
        remaining_qty = total_qty
        orders_this_second = 0
        current_second = int(time.time())
        
        if self.log:
            self.log.info(f"Slicing order: {total_qty} -> freeze limit: {freeze_limit}")
        
        while remaining_qty > 0:
            slice_qty = min(freeze_limit, remaining_qty)
            
            # Smart rate limiting - only delay if approaching 9 orders/second
            now_second = int(time.time())
            if now_second == current_second:
                orders_this_second += 1
                if orders_this_second >= 9:  # Approaching limit
                    if self.log:
                        self.log.info(f"Rate limit approaching ({orders_this_second}/9), waiting 1 second...")
                    time.sleep(1.1)  # Wait for next second
                    current_second = int(time.time())
                    orders_this_second = 0
            else:
                current_second = now_second
                orders_this_second = 1
            
            # Handle rate limiting for each slice
            if rate_limiter:
                rate_limiter.wait_for_rate_limit(1)
            
            if self.log:
                self.log.info(f"Placing slice: qty={slice_qty}, remaining={remaining_qty-slice_qty}")
            
            order_id = self._place_single_order(exch_colon_symbol, slice_qty, side, product, variety, rate_limiter)
            
            if order_id is None:
                if self.log:
                    self.log.error(f"Slice failed, stopping execution. Completed: {len(order_ids)} slices")
                return None
            
            order_ids.append(order_id)
            remaining_qty -= slice_qty
        
        if self.log:
            self.log.info(f"All slices completed: {len(order_ids)} orders placed")
        
        return order_ids