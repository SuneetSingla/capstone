#!/usr/bin/env python3
"""Receive newline-delimited sensor JSON over TCP, display it, and append CSV."""
import argparse
import csv
import json
import socket
from datetime import datetime, timezone
from pathlib import Path

FIELDS = [
    "board0_euler_heading_deg", "board0_euler_roll_deg", "board0_euler_pitch_deg",
    "board0_accel_x_m_s2", "board0_accel_y_m_s2", "board0_accel_z_m_s2",
    "board0_gyro_x_rad_s", "board0_gyro_y_rad_s", "board0_gyro_z_rad_s",
    "board1_euler_heading_deg", "board1_euler_roll_deg", "board1_euler_pitch_deg",
    "board1_accel_x_m_s2", "board1_accel_y_m_s2", "board1_accel_z_m_s2",
    "board1_gyro_x_rad_s", "board1_gyro_y_rad_s", "board1_gyro_z_rad_s",
]
HEADER = ["received_utc", "receiver_millis", *FIELDS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="0.0.0.0", help="Laptop interface to listen on (default: all)")
    parser.add_argument("--port", type=int, default=4210)
    parser.add_argument("--csv", default="sensor_data.csv", help="CSV output path")
    args = parser.parse_args()
    csv_path = Path(args.csv)
    need_header = not csv_path.exists() or csv_path.stat().st_size == 0

    with csv_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if need_header:
            writer.writerow(HEADER)
            file.flush()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((args.bind, args.port))
            server.listen(1)
            print(f"Listening on {args.bind}:{args.port}; appending to {csv_path.resolve()}", flush=True)
            while True:
                conn, address = server.accept()
                print(f"Receiver connected from {address[0]}:{address[1]}", flush=True)
                with conn:
                    buffer = b""
                    while True:
                        chunk = conn.recv(4096)
                        if not chunk:
                            break
                        buffer += chunk
                        while b"\n" in buffer:
                            raw, buffer = buffer.split(b"\n", 1)
                            if not raw.strip():
                                continue
                            try:
                                record = json.loads(raw.decode("utf-8"))
                                values = record["values"]
                                if len(values) != len(FIELDS):
                                    raise ValueError(f"expected {len(FIELDS)} values, got {len(values)}")
                                timestamp = record["timestamp_ms"]
                                writer.writerow([datetime.now(timezone.utc).isoformat(), timestamp, *values])
                                file.flush()
                                print(f"t={timestamp} ms | " + ",".join(f"{float(v):.3f}" for v in values), flush=True)
                            except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                                print(f"Skipping malformed row: {exc}", flush=True)
                print("Receiver disconnected; waiting for reconnect", flush=True)


if __name__ == "__main__":
    main()
