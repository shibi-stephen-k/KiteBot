import time
from typing import Optional
from collections import deque

class OrderRateLimiter:
    def __init__(self, min_gap_sec: float = 1.0, max_orders_per_minute: int = 180, max_orders_per_second: int = 8):
        self.min_gap = float(min_gap_sec)
        self.max_per_minute = max_orders_per_minute
        self.max_per_second = max_orders_per_second
        self._last_ts: Optional[float] = None
        self._order_timestamps = deque()  # Track order timestamps for rate limiting
        
    def wait(self):
        """Wait for minimum gap between orders"""
        now = time.time()
        if self._last_ts is None:
            self._last_ts = now
            return
        elapsed = now - self._last_ts
        if elapsed < self.min_gap:
            time.sleep(self.min_gap - elapsed)
        self._last_ts = time.time()
    
    def wait_for_rate_limit(self, expected_slices: int = 1):
        """Wait if we're approaching rate limits, especially for auto-sliced orders"""
        now = time.time()
        
        # Clean old timestamps (older than 1 minute)
        while self._order_timestamps and now - self._order_timestamps[0] > 60:
            self._order_timestamps.popleft()
        
        # Check if we can place the expected number of orders
        if len(self._order_timestamps) + expected_slices > self.max_per_minute:
            # We're approaching the minute limit
            wait_time = 60 - (now - self._order_timestamps[0]) if self._order_timestamps else 0
            if wait_time > 0:
                time.sleep(wait_time + 1)  # Wait a bit more to be safe
                # Clean timestamps after waiting
                now = time.time()
                while self._order_timestamps and now - self._order_timestamps[0] > 60:
                    self._order_timestamps.popleft()
        
        # Check second-level rate limit
        recent_orders = sum(1 for ts in self._order_timestamps if now - ts < 1.0)
        if recent_orders + expected_slices > self.max_per_second:
            time.sleep(1.1)  # Wait for second to reset
        
        # Record this order
        self._order_timestamps.append(now)
    
    def get_rate_status(self):
        """Get current rate limit status"""
        now = time.time()
        # Clean old timestamps
        while self._order_timestamps and now - self._order_timestamps[0] > 60:
            self._order_timestamps.popleft()
        
        recent_orders = sum(1 for ts in self._order_timestamps if now - ts < 1.0)
        return {
            "orders_last_minute": len(self._order_timestamps),
            "orders_last_second": recent_orders,
            "minute_limit_remaining": self.max_per_minute - len(self._order_timestamps),
            "second_limit_remaining": self.max_per_second - recent_orders
        }
