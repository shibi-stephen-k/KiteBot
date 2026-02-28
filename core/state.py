import json, os, threading
from typing import Any, Dict

class State:
    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()
        # create empty state file if missing
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"positions": {}}, f)

    def read(self) -> Dict[str, Any]:
        with self.lock:
            # if file got deleted, recreate
            if not os.path.exists(self.path):
                with open(self.path, "w", encoding="utf-8") as f:
                    json.dump({"positions": {}}, f)
            with open(self.path, "r", encoding="utf-8") as f:
                return json.load(f)

    def write(self, data: Dict[str, Any]):
        with self.lock, open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def upsert_position(self, symbol: str, payload: Dict[str, Any]):
        data = self.read()
        data.setdefault("positions", {})[symbol] = payload
        self.write(data)

    def drop_position(self, symbol: str):
        data = self.read()
        data.setdefault("positions", {}).pop(symbol, None)
        self.write(data)

    # --- helpers the runner expects ---
    def has_any_position(self) -> bool:
        data = self.read()
        return bool(data.get("positions"))

    def first_open_symbol(self):
        data = self.read()
        pos = data.get("positions", {})
        # return first key or None
        for k in pos.keys():
            return k
        return None
