from dataclasses import dataclass
from datetime import datetime, date
from typing import Optional, List, Dict, Union
import pandas as pd

DateLike = Union[date, datetime, pd.Timestamp]

@dataclass
class PickConfig:
    ltp_min: float = 80.0
    ltp_max: float = 300.0

def which_index_for_today(dt: Optional[datetime] = None) -> str:
    """
    Index selection schedule:
    - Monday (0), Tuesday (1) -> NIFTY
    - Wednesday (2), Thursday (3), Friday (4) -> SENSEX
    - Saturday (5), Sunday (6) -> SENSEX (fallback)
    """
    dt = dt or datetime.now()
    wd = dt.weekday()
    if wd in [0, 1]:  # Monday, Tuesday -> NIFTY
        return "NIFTY"
    # Wednesday, Thursday, Friday (and weekend fallback) -> SENSEX
    return "SENSEX"

# --- helpers ---
def _to_date(x: DateLike) -> date:
    if isinstance(x, pd.Timestamp):
        return x.date()
    if isinstance(x, datetime):
        return x.date()
    return x  # assume it's already a date

def nearest_expiry(expiries: List[DateLike], today: Optional[date] = None) -> Optional[date]:
    if not expiries:
        return None
    exps = [_to_date(e) for e in expiries]
    today = today or date.today()
    fut = [e for e in exps if e >= today]
    return min(fut) if fut else min(exps)

def build_pool(
    symbols: List[Dict],
    underlying_ltp: Optional[float],
    expiries: List[DateLike],
    pool_strikes: int,
    cfg: PickConfig
) -> List[Dict]:
    """
    Returns CE+PE contracts on the nearest expiry, filtered to the [ltp_min, ltp_max] band,
    and ordered by closeness to the underlying (ATM first). Limits total to ~pool_strikes*2.
    """
    tgt_exp = nearest_expiry(expiries)
    if not tgt_exp:
        return []

    # Only nearest-expiry options; coerce each symbol's expiry to date before comparing
    def sym_exp_date(s: Dict) -> date:
        return _to_date(s.get("expiry"))

    pool = [s for s in symbols if sym_exp_date(s) == tgt_exp]
    if not pool:
        return []

    # If underlying LTP is missing, approximate from strikes in pool
    if underlying_ltp is None:
        try:
            underlying_ltp = float(pd.Series([p.get("strike", 0.0) for p in pool]).median())
        except Exception:
            underlying_ltp = 0.0

    # Sort by ABS(strike - underlying)
    pool.sort(key=lambda s: abs(float(s.get("strike", 0.0)) - float(underlying_ltp)))

    # Keep contracts within price band; take up to pool_strikes on each side (CE/PE)
    # But first, collect ALL contracts in price range for logging
    all_in_range = []
    for s in pool:
        ltp = float(s.get("ltp", 0.0))
        if cfg.ltp_min <= ltp <= cfg.ltp_max:
            all_in_range.append(s)
    
    # Now limit to pool_strikes * 2 (sorted by ATM first)
    band: List[Dict] = []
    seen = set()
    for s in all_in_range:
        if len(seen) >= pool_strikes * 2:
            break
        key = (float(s.get("strike", 0.0)), s.get("instrument_type"))
        if key not in seen:
            band.append(s)
            seen.add(key)

    return band
