import json
import os
from datetime import datetime

TIMING_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_timings.json")


def record_timing(section, model, **fields):
    """Merge one model's timing into the shared JSON file."""
    data = {}
    if os.path.exists(TIMING_FILE):
        try:
            with open(TIMING_FILE, encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError:
            data = {}
    data.setdefault(section, {})[model] = {
        **fields,
    }
    tmp = TIMING_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, TIMING_FILE)  # atomic, so a crash can't leave a half-written file
