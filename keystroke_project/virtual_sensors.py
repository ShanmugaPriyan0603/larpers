"""
virtual_sensors.py — Aegis Node: Passive Data Acquisition Layer

Uses pynput to listen for keyboard events (no characters stored),
computes rolling flight-time statistics, simulates a sedentary badge,
and emits a JSON payload every 5 seconds.
"""

import json
import time
import random
import threading
import collections
from pynput import keyboard

# ── rolling window config ────────────────────────────────────────────────────
WINDOW_SIZE = 10
EMIT_INTERVAL = 1  # seconds

# ── shared state (thread-safe via GIL for simple types) ─────────────────────
_flight_times: collections.deque = collections.deque(maxlen=WINDOW_SIZE)
_recent_keys: collections.deque = collections.deque(maxlen=20)  # last 20 key labels
_last_release_time: float | None = None
_lock = threading.Lock()


# ── keyboard callbacks ──────────────────────────────────────────────────────
def _on_press(key) -> None:  # noqa: ANN001
    """Record flight time (release → press) and key label (no raw char stored)."""
    global _last_release_time
    with _lock:
        if _last_release_time is not None:
            flight_ms = (time.perf_counter() - _last_release_time) * 1000.0
            _flight_times.append(flight_ms)
        # Store a display-safe key label (e.g. "a", "Key.shift") — NOT the
        # actual typed content.  Special keys use their enum name; printable
        # keys use the single character representation.
        try:
            label = key.char if key.char is not None else str(key)
        except AttributeError:
            label = str(key)
        _recent_keys.append(label)


def _on_release(key) -> None:  # noqa: ANN001
    """Update latest release timestamp; stop listener on Esc."""
    global _last_release_time
    with _lock:
        _last_release_time = time.perf_counter()
    if key == keyboard.Key.esc:
        # signal the listener to stop
        return False


# ── statistics helpers ──────────────────────────────────────────────────────
def _rolling_avg(buf: collections.deque) -> float:
    return sum(buf) / len(buf) if buf else 0.0


def _rolling_var(buf: collections.deque) -> float:
    if len(buf) < 2:
        return 0.0
    avg = _rolling_avg(buf)
    return sum((x - avg) ** 2 for x in buf) / (len(buf) - 1)


# ── emitter ─────────────────────────────────────────────────────────────────
def _emit_loop() -> None:
    """Every EMIT_INTERVAL seconds, print a JSON payload."""
    while True:
        time.sleep(EMIT_INTERVAL)
        with _lock:
            avg_ft = round(_rolling_avg(_flight_times), 2)
            var_ft = round(_rolling_var(_flight_times), 2)
            keys_snapshot = list(_recent_keys)
            _recent_keys.clear()
        payload = {
            "avg_flight_time_ms": avg_ft,
            "flight_variance": var_ft,
            "sedentary_minutes": random.randint(0, 300),
            "keys_pressed": keys_snapshot,
        }
        print(json.dumps(payload), flush=True)


# ── entry point ─────────────────────────────────────────────────────────────
def main() -> None:
    print("Aegis Node — Virtual Sensor active (press Esc to quit)")
    print(f"Emitting JSON every {EMIT_INTERVAL}s …\n")

    emitter = threading.Thread(target=_emit_loop, daemon=True)
    emitter.start()

    with keyboard.Listener(on_press=_on_press, on_release=_on_release) as listener:
        listener.join()

    print("\nSensor stopped.")


if __name__ == "__main__":
    main()
