"""Timestamp-align two BNO055 streams and resample them to the model's 25 Hz grid.

The TCP protocol accepts either one nine-axis packet per unit or one already
combined 18-channel frame. For input rates above 25 Hz, each incoming vector is
causally low-pass filtered at 10 Hz before timestamp interpolation/downsampling.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from collections import deque
from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi


TARGET_HZ = 25.0
GRID_MS = 1000.0 / TARGET_HZ
ANTI_ALIAS_HZ = 10.0  # below the 12.5 Hz Nyquist limit of the model input
MAX_BRACKET_GAP_MS = 160.0


class SensorGatewayReceiver:
    """Accept line-delimited JSON over TCP and emit synchronized 18-channel frames."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.server: socket.socket | None = None
        self.thread: threading.Thread | None = None
        self.port: int | None = None
        self.input_hz = TARGET_HZ
        self.started = False
        self.error = ""
        self.mode: str | None = None
        self.units: dict[str, deque] = {"u1": deque(maxlen=3000), "u2": deque(maxlen=3000)}
        self.combined: deque = deque(maxlen=3000)
        self.last_unit_seen: dict[str, float] = {}
        self.frames: deque = deque(maxlen=20000)
        self.frame_id = 0
        self.next_grid_ms: float | None = None
        self.dropped_grid_points = 0
        self.sos: np.ndarray | None = None
        self.filter_state: dict[str, np.ndarray] = {}

    def start(self, port: int, input_hz: float = TARGET_HZ) -> None:
        if input_hz < TARGET_HZ:
            raise ValueError(f"Input rate must be at least {TARGET_HZ:g} Hz; got {input_hz:g} Hz")
        if self.started:
            return
        with self.lock:
            self.input_hz = float(input_hz)
            self.mode = None
            self.units = {"u1": deque(maxlen=3000), "u2": deque(maxlen=3000)}
            self.combined = deque(maxlen=3000)
            self.last_unit_seen.clear()
            self.frames.clear()
            self.frame_id = 0
            self.next_grid_ms = None
            self.dropped_grid_points = 0
            self.filter_state.clear()
            if self.input_hz > TARGET_HZ:
                self.sos = butter(4, ANTI_ALIAS_HZ, btype="low", fs=self.input_hz, output="sos")
            else:
                self.sos = None
        self.stop_event.clear()
        self.error = ""
        self.port = int(port)
        self.thread = threading.Thread(target=self._serve, daemon=True, name="smartrehab-tcp")
        self.thread.start()
        self.started = True

    def stop(self) -> None:
        self.stop_event.set()
        with self.lock:
            server = self.server
            self.server = None
        if server is not None:
            try:
                server.close()
            except OSError:
                pass
        self.started = False

    def _serve(self) -> None:
        try:
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind(("0.0.0.0", self.port or 8765))
            server.listen(2)
            server.settimeout(0.5)
            with self.lock:
                self.server = server
            while not self.stop_event.is_set():
                try:
                    conn, _ = server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                threading.Thread(target=self._read_client, args=(conn,), daemon=True).start()
        except OSError as exc:
            with self.lock:
                self.error = str(exc)
            self.started = False

    def _read_client(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(1.0)
            buffer = b""
            while not self.stop_event.is_set():
                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    return
                if not chunk:
                    return
                buffer += chunk
                if len(buffer) > 65536:
                    buffer = b""
                    with self.lock:
                        self.error = "Gateway packet exceeded 64 KB; discarded."
                    continue
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    if not line.strip():
                        continue
                    try:
                        self.ingest(json.loads(line.decode("utf-8")))
                    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError, KeyError) as exc:
                        with self.lock:
                            self.error = f"Bad gateway sample: {exc}"

    def _causal_filter(self, key: str, values: np.ndarray) -> np.ndarray:
        """Anti-alias before lowering the rate; bypass when source is already 25 Hz."""
        if self.sos is None:
            return values
        if key not in self.filter_state:
            zi = sosfilt_zi(self.sos)
            self.filter_state[key] = zi[:, :, None] * values[None, None, :]
        filtered, state = sosfilt(
            self.sos,
            values[None, :],
            axis=0,
            zi=self.filter_state[key],
        )
        self.filter_state[key] = state
        return filtered[0].astype(np.float32)

    def ingest(self, packet: dict[str, Any]) -> None:
        timestamp = float(packet["timestamp_ms"])
        values = np.asarray(packet["values"], dtype=np.float32)
        unit = packet.get("unit")
        now = time.monotonic()
        if not np.isfinite(timestamp) or not np.isfinite(values).all():
            raise ValueError("timestamp and sensor values must be finite numbers")

        if values.shape == (18,) and unit is None:
            mode, key = "combined", "combined"
        elif values.shape == (9,) and unit in self.units:
            mode, key = "paired", str(unit)
        else:
            raise ValueError("send 9 values with unit u1/u2, or one combined 18-value frame without unit")

        with self.lock:
            if self.mode is None:
                self.mode = mode
            elif self.mode != mode:
                raise ValueError("do not mix per-unit packets and combined 18-value frames in one session")

            q = self.combined if mode == "combined" else self.units[key]
            if q and timestamp <= q[-1][0]:
                raise ValueError(f"{key} timestamps must increase")
            filtered = self._causal_filter(key, values)
            q.append((timestamp, filtered))
            if mode == "paired":
                self.last_unit_seen[key] = now
            else:
                self.last_unit_seen["u1"] = now
                self.last_unit_seen["u2"] = now
            self._make_ready_frames()

    @staticmethod
    def _interpolate(samples: deque, target_ms: float) -> np.ndarray | None:
        if len(samples) < 2 or target_ms < samples[0][0] or target_ms > samples[-1][0]:
            return None
        times = np.fromiter((item[0] for item in samples), dtype=np.float64)
        right = int(np.searchsorted(times, target_ms, side="left"))
        if right == 0:
            return samples[0][1]
        if right >= len(samples):
            return None
        left = right - 1
        gap = times[right] - times[left]
        if gap <= 0 or gap > MAX_BRACKET_GAP_MS:
            return None
        ratio = (target_ms - times[left]) / gap
        return (samples[left][1] * (1.0 - ratio) + samples[right][1] * ratio).astype(np.float32)

    def _emit_frame(self, timestamp_ms: float, values: np.ndarray) -> None:
        self.frame_id += 1
        self.frames.append((self.frame_id, timestamp_ms, values.astype(np.float32)))

    def _make_ready_frames(self) -> None:
        if self.mode == "combined":
            samples = self.combined
            if len(samples) < 2:
                return
            if self.next_grid_ms is None:
                self.next_grid_ms = np.ceil(samples[0][0] / GRID_MS) * GRID_MS
            while self.next_grid_ms <= samples[-1][0]:
                value = self._interpolate(samples, self.next_grid_ms)
                if value is None:
                    self.dropped_grid_points += 1
                else:
                    self._emit_frame(self.next_grid_ms, value)
                self.next_grid_ms += GRID_MS
            return

        if self.mode != "paired" or len(self.units["u1"]) < 2 or len(self.units["u2"]) < 2:
            return
        first_common = max(self.units["u1"][0][0], self.units["u2"][0][0])
        if self.next_grid_ms is None:
            self.next_grid_ms = np.ceil(first_common / GRID_MS) * GRID_MS
        safe_until = min(self.units["u1"][-1][0], self.units["u2"][-1][0])
        while self.next_grid_ms <= safe_until:
            one = self._interpolate(self.units["u1"], self.next_grid_ms)
            two = self._interpolate(self.units["u2"], self.next_grid_ms)
            if one is None or two is None:
                self.dropped_grid_points += 1
            else:
                self._emit_frame(self.next_grid_ms, np.concatenate([one, two]))
            self.next_grid_ms += GRID_MS

    def snapshot(self, after_id: int = 0) -> dict[str, Any]:
        now = time.monotonic()
        with self.lock:
            return {
                "started": self.started,
                "port": self.port,
                "input_hz": self.input_hz,
                "anti_alias": self.sos is not None,
                "mode": self.mode,
                "error": self.error,
                "frames": [item for item in self.frames if item[0] > after_id],
                "latest_id": self.frame_id,
                "u1_online": now - self.last_unit_seen.get("u1", -1e12) < 2.0,
                "u2_online": now - self.last_unit_seen.get("u2", -1e12) < 2.0,
                "dropped_grid_points": self.dropped_grid_points,
            }
