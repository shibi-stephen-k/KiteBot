import logging, os, sys
from logging.handlers import RotatingFileHandler
from typing import Dict, Any, Tuple

def setup_logger(log_dir: str, name: str="kitebot"):
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Avoid adding multiple handlers if setup_logger is called again
    if logger.handlers:
        return logger

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    # File handler in UTF-8 so logs on disk keep unicode safely
    fh = RotatingFileHandler(os.path.join(log_dir, f"{name}.log"),
                             maxBytes=2_000_000, backupCount=5, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Console handler (keep whatever encoding the console supports)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # Try to switch stdout to UTF-8 if supported (Windows 3.7+)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    return logger

def get_slicing_config(cfg: Dict[str, Any]) -> Tuple[int, float, int, bool]:
    """
    Extract order slicing configuration from config dict.
    Returns: (max_order_size, slice_delay_sec, max_slices, manual_slice_enabled)
    """
    order_config = cfg.get("orders", {})
    max_order_size = order_config.get("max_order_size", 1800)  # Default to NIFTY freeze limit
    slice_delay_sec = order_config.get("slice_delay_sec", 2.0)
    max_slices = order_config.get("max_slices", 10)
    manual_slice_enabled = order_config.get("manual_slice", True)
    
    return max_order_size, slice_delay_sec, max_slices, manual_slice_enabled

def validate_order_size(qty: int, max_order_size: int, max_slices: int) -> bool:
    """
    Validate if an order size can be handled with current slicing configuration.
    Returns True if order can be sliced, False if too large.
    """
    if qty <= max_order_size:
        return True
    
    required_slices = (qty + max_order_size - 1) // max_order_size
    return required_slices <= max_slices
