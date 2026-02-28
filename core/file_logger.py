import json
import os
import traceback
import uuid
from datetime import datetime

# === LOG DIRECTORY ===
# Stores logs inside the project's own /logs folder
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
STATE_FILE = os.path.join(LOG_DIR, "active_trades.json")

# In-memory map for linking ENTRY ↔ EXIT
_active_trades = {}

# Ensure logs directory exists
os.makedirs(LOG_DIR, exist_ok=True)


def _load_active_trades():
    """Load active trade mappings from disk (if present)."""
    global _active_trades
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                _active_trades = json.load(f)
        except Exception:
            _active_trades = {}
    else:
        _active_trades = {}


def _save_active_trades():
    """Persist current active trades to disk."""
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(_active_trades, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[STATE_SAVE_ERROR] {e}")
        print(traceback.format_exc())


def log_trade(
    data: dict
):
    """
    Log ENTRY/EXIT trades safely to a JSONL file inside ./logs.
    Automatically assigns trade_id and calculates days_to_expiry for ENTRY.
    Restores and persists trade mapping so EXIT logs always match even after restart.
    """

    try:
        now = datetime.now()
        log = {
            "event": data.get("event"),
            "symbol": data.get("symbol"),
            "ltp": data.get("ltp"),
            "timestamp": now.isoformat(),
        }

        # --- ENTRY LOG ---
        if data.get("event").upper() == "ENTRY":
            trade_id = str(uuid.uuid4())
            log["trade_id"] = trade_id
            log["qty"] = data.get("qty")
            log["ema10"] = data.get("ema10")
            log["ema20"] = data.get("ema20")
            log["rsi"] = data.get("rsi")
            log["diff_pct"] = data.get("diff_pct")
            log["config_snapshot"] = data.get("config_snapshot") or {}

            # Calculate days_to_expiry if expiry_date is provided
            if data.get("expiry_date"):
                try:
                    expiry_dt = datetime.strptime(data.get("expiry_date"), "%Y-%m-%d")
                    log["days_to_expiry"] = (expiry_dt - now).days
                except Exception:
                    log["days_to_expiry"] = None

            _active_trades[data.get("symbol")] = trade_id
            _save_active_trades()

        # --- EXIT LOG ---
        elif data.get("event").upper() == "EXIT":
            trade_id = _active_trades.get(data.get("symbol"))
            if trade_id:
                log["trade_id"] = trade_id
                _active_trades.pop(data.get("symbol"), None)
                _save_active_trades()
            else:
                # No matching entry found
                log["trade_id"] = f"unlinked-{uuid.uuid4()}"

            log["pnl"] = data.get("pnl")
            log["exit_reason"] = data.get("exit_reason")

        else:
            log["note"] = "Unknown event type"

        # Save log to daily file
        filename = os.path.join(LOG_DIR, f"trades_{now.date()}.jsonl")
        with open(filename, "a", encoding="utf-8") as f:
            f.write(json.dumps(log, ensure_ascii=False) + "\n")

    except Exception as e:
        print(f"[FILE_LOG_ERROR] {e}")
        print(traceback.format_exc())


# Load previous active trades on startup
_load_active_trades()
