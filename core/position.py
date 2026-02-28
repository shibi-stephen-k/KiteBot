from dataclasses import dataclass, asdict
from typing import Optional

@dataclass
class Position:
    symbol: str
    qty: int
    side: str          # "LONG" or "SHORT"
    avg: float
    sl: Optional[float] = None
    target: Optional[float] = None
    trail_at: Optional[float] = None
    trail_by: Optional[float] = None
    entry_ts: Optional[str] = None  # ISO timestamp of bar when we entered

    def to_dict(self): return asdict(self)
