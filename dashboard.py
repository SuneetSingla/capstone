"""Live local SmartRehab dashboard for the repository's existing models."""

from __future__ import annotations

from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd
import scipy.signal as signal
import streamlit as st

from live_receiver import SensorGatewayReceiver
from rep_counter import CHANNEL_NAMES, REP_CONFIG
from train_quality import QualityPredictor
from train_recognition import Predictor


ROOT = Path(__file__).resolve().parent
RECOG_DEFAULT = ROOT / "outputs/deeptcn_mlp_group/checkpoints/deeptcn_mlp_group_fold_1.pt"
QUALITY_DEFAULT = ROOT / "outputs/quality/quality_tcn_group/checkpoints/seed42_fold1.pt"
FS_HZ = 25
WINDOW = 128
STRIDE = 32
MIN_CONFIDENCE = 0.65
CONFIRM_COUNT = 3


@st.cache_resource
def gateway() -> SensorGatewayReceiver:
    return SensorGatewayReceiver()


@st.cache_resource(show_spinner="Loading recognition checkpoint and scaler...")
def recognizer(path: str) -> Predictor:
    return Predictor(path, device="cpu")


@st.cache_resource(show_spinner="Loading quality checkpoint and scaler...")
def quality_model(path: str) -> QualityPredictor:
    return QualityPredictor(path, device="cpu")


class LiveSet:
    """Incremental exercise inference and delayed per-rep quality updates."""

    def __init__(self, clf: Predictor, quality: QualityPredictor, ref_channel: str) -> None:
        self.clf = clf
        self.quality = quality
        self.ref_index = CHANNEL_NAMES.index(ref_channel)
        self.raw: list[np.ndarray] = []
        self.filtered: list[np.ndarray] = []
        self.times: list[float] = []
        self.predictions: deque = deque(maxlen=30)
        self.quality_events: deque = deque(maxlen=30)
        self.exercise = ""
        self.pending = ""
        self.pending_count = 0
        self.confidence = 0.0
        self.rep_count = 0
        self.last_quality = "Waiting for a completed rep"
        self.last_quality_conf = 0.0
        self.last_valley = -1
        self.since_peak = -1
        self.rep_error = ""

        cutoff = float(REP_CONFIG["lowpass_cutoff_hz"])
        self.sos = signal.butter(
            int(REP_CONFIG["filter_order"]), cutoff, btype="low", fs=FS_HZ, output="sos"
        )
        self.zi: np.ndarray | None = None
        self.next_recognition_at = WINDOW

    def add(self, timestamp_ms: float, raw_row: np.ndarray) -> None:
        row = np.asarray(raw_row, dtype=np.float32)
        self.raw.append(row)
        if self.zi is None:
            zi = signal.sosfilt_zi(self.sos)
            self.zi = zi[:, :, None] * row[None, None, :]
        y, self.zi = signal.sosfilt(self.sos, row[None, :], axis=0, zi=self.zi)
        self.filtered.append(y[0].astype(np.float32))
        self.times.append(timestamp_ms / 1000.0)

        n = len(self.raw)
        if n >= self.next_recognition_at:
            window = np.asarray(self.raw[-WINDOW:], dtype=np.float32)
            label, conf = self.clf.predict(window)
            self.confidence = conf
            self.predictions.append({
                "Time": round(self.times[-1], 2),
                "Candidate": label,
                "Confidence": round(conf, 3),
            })
            self._confirm_exercise(label, conf)
            self.next_recognition_at += STRIDE

        # Detect cycle-boundary valleys on a rolling 10-second causal-filtered
        # history. Hold each valley back by 200 ms so it can become stable.
        if n % 5 == 0 and n >= 100:
            self._detect_completed_reps()

    def _confirm_exercise(self, label: str, confidence: float) -> None:
        if confidence < MIN_CONFIDENCE:
            self.pending = ""
            self.pending_count = 0
            return
        if label == self.exercise:
            self.pending = ""
            self.pending_count = 0
            return
        if label == self.pending:
            self.pending_count += 1
        else:
            self.pending = label
            self.pending_count = 1
        if self.pending_count >= CONFIRM_COUNT:
            self.exercise = label
            self.pending = ""
            self.pending_count = 0

    def _detect_completed_reps(self) -> None:
        start = max(0, len(self.filtered) - 250)
        reference = np.asarray([row[self.ref_index] for row in self.filtered[start:]], dtype=np.float64)
        amplitude = float(np.ptp(reference))
        if amplitude <= 1e-6:
            return
        distance = max(1, int(round(float(REP_CONFIG["min_rep_period_s"]) * FS_HZ)))
        prominence = max(float(REP_CONFIG["min_prominence_frac"]) * amplitude, 1e-6)
        valleys, _ = signal.find_peaks(-reference, distance=distance, prominence=prominence)
        mature = [start + int(v) for v in valleys if v < len(reference) - 5]
        for valley in mature:
            if valley <= self.last_valley:
                continue
            previous = self.last_valley
            self.last_valley = valley
            if previous < 0 or valley - previous < distance:
                continue
            self.rep_count += 1
            if self.exercise:
                try:
                    seg = np.asarray(self.filtered[previous : valley + 1], dtype=np.float32)
                    if len(seg) >= 2:
                        src = np.linspace(0.0, 1.0, len(seg))
                        dst = np.linspace(0.0, 1.0, 128)
                        segment = np.stack(
                            [np.interp(dst, src, seg[:, c]) for c in range(seg.shape[1])], axis=1
                        ).astype(np.float32)
                        label, conf = self.quality.predict(segment, self.exercise)
                        self.last_quality = label
                        self.last_quality_conf = conf
                        self.quality_events.append({
                            "Rep": self.rep_count,
                            "Exercise": self.exercise,
                            "Quality": label,
                            "Confidence": round(conf, 3),
                        })
                except Exception as exc:
                    self.rep_error = str(exc)
            else:
                self.last_quality = "Waiting for confirmed exercise"


st.set_page_config(page_title="SmartRehab Live", page_icon="🩺", layout="wide")
st.title("SmartRehab | Live session")
st.caption("Local inference · 25 Hz · 2 bands · existing PTED-trained checkpoints")

receiver = gateway()
with st.sidebar:
    st.header("Models")
    recognition_path = st.text_input("Recognition checkpoint", str(RECOG_DEFAULT))
    quality_path = st.text_input("Quality checkpoint", str(QUALITY_DEFAULT))
    ref_channel = st.selectbox("Rep motion channel", CHANNEL_NAMES, index=CHANNEL_NAMES.index("u2_acc_x"))
    port = st.number_input("Gateway TCP port", min_value=1024, max_value=65535, value=8765, step=1)
    input_hz = st.number_input(
        "Sensor output rate (Hz)", min_value=25, max_value=1000, value=25, step=1,
        help="Set this to the actual firmware output rate before 25 Hz resampling.",
    )
    if not st.session_state.get("live_running", False):
        if st.button("Start live session", type="primary", use_container_width=True):
            if not Path(recognition_path).is_file() or not Path(quality_path).is_file():
                st.error("Select existing checkpoint files from this repository.")
            else:
                try:
                    clf = recognizer(recognition_path)
                    qclf = quality_model(quality_path)
                    receiver.start(int(port), float(input_hz))
                    st.session_state.live_processor = LiveSet(clf, qclf, ref_channel)
                    st.session_state.live_cursor = receiver.snapshot()["latest_id"]
                    st.session_state.live_running = True
                    st.rerun()
                except (OSError, ValueError) as exc:
                    st.error(f"Could not start receiver: {exc}")
    else:
        if st.button("Stop session", use_container_width=True):
            receiver.stop()
            st.session_state.live_running = False
            st.rerun()
    st.divider()
    st.caption(
        f"Input: u1 then u2 · acc/gyr/mag xyz · {input_hz:g} Hz → 25 Hz · "
        f"{ref_channel} for rep peaks"
    )


@st.fragment(run_every="300ms")
def live_view() -> None:
    if not st.session_state.get("live_running", False):
        st.info("Start a session, then connect the gateway to this laptop's TCP port.")
        return
    processor: LiveSet = st.session_state.live_processor
    snap = receiver.snapshot(st.session_state.get("live_cursor", 0))
    for frame_id, timestamp_ms, values in snap["frames"]:
        processor.add(timestamp_ms, values)
        st.session_state.live_cursor = frame_id

    if snap["error"]:
        st.error(snap["error"])
    status1, status2, status3 = st.columns(3)
    status1.metric("Band u1", "Connected" if snap["u1_online"] else "Waiting for data")
    status2.metric("Band u2", "Connected" if snap["u2_online"] else "Waiting for data")
    status3.metric("Aligned samples", f"{snap['latest_id']:,}")

    ex, reps, quality, conf = st.columns(4)
    ex.metric("Detected exercise", processor.exercise or "Detecting…")
    reps.metric("Completed reps", processor.rep_count)
    quality.metric("Last rep quality", processor.last_quality)
    conf.metric("Recognition confidence", f"{processor.confidence:.0%}" if processor.confidence else "—")
    st.caption(
        f"Recognition starts after a 128-sample window (5.12 s), then updates every 32 samples (~1.28 s). "
        f"Exercise changes require {CONFIRM_COUNT} consecutive confident windows. Rep count and quality update when a full rep cycle is detected."
    )

    left, right = st.columns(2)
    with left:
        st.markdown("#### Recent exercise predictions")
        if processor.predictions:
            st.dataframe(pd.DataFrame(list(processor.predictions)[-8:]), use_container_width=True, hide_index=True)
        else:
            st.write("Waiting for the first full recognition window…")
    with right:
        st.markdown("#### Completed rep quality")
        if processor.quality_events:
            st.dataframe(pd.DataFrame(list(processor.quality_events)[-8:]), use_container_width=True, hide_index=True)
        else:
            st.write("Quality appears after exercise confirmation and a completed rep cycle.")
    if processor.rep_error:
        st.warning(f"Quality inference issue: {processor.rep_error}")
    if snap["dropped_grid_points"]:
        st.warning(f"Skipped {snap['dropped_grid_points']} grid points due to stream gaps; check gateway timing/packet loss.")


live_view()

with st.expander("Gateway message format"):
    st.write("Send one newline-delimited JSON object per sensor sample to the laptop on the selected TCP port. The gateway timestamp must be a shared millisecond clock for both units.")
    st.code(
        '{"unit":"u1","timestamp_ms":1000,"values":[ax,ay,az,gx,gy,gz,mx,my,mz]}\n'
        '{"unit":"u2","timestamp_ms":1000,"values":[ax,ay,az,gx,gy,gz,mx,my,mz]}',
        language="json",
    )
    st.caption(
        "The bridge sends raw BNO055 axes in acc xyz, gyro xyz, mag xyz order. "
        "For input above 25 Hz, the receiver applies a causal 10 Hz anti-alias low-pass "
        "filter and interpolates onto the shared 40 ms grid. At exactly 25 Hz, filtering is skipped."
    )
