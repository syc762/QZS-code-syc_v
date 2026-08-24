"""Coordinate Arduino actuator motion with a Yokogawa acquisition.

The Yokogawa is the authoritative clock. It starts first, records a stationary
pre-roll, captures force and displacement while the Arduino moves, and records
a post-roll. Arduino text telemetry is drained continuously so it cannot fill
the host receive buffer, but it is diagnostic rather than the source used to
pair force and displacement.
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import serial

from sync_yk import (
    Calibration,
    DEFAULT_YOKOGAWA_ADDRESS,
    YokogawaSyncAcquisition,
    detect_motion_onset,
    save_synchronized_csv,
)


LOGGER = logging.getLogger("sync_actuator")


def parse_optional_channel(value: str) -> int | None:
    """Parse a positive channel number or an explicit disabled value."""
    normalized = value.strip().lower()
    if normalized in {"off", "none", "disabled"}:
        return None
    try:
        channel = int(normalized)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "channel must be a positive integer or 'off'"
        ) from exc
    if channel < 1:
        raise argparse.ArgumentTypeError(
            "channel must be a positive integer or 'off'"
        )
    return channel


@dataclass(frozen=True)
class ArduinoTelemetry:
    arduino_time_ms: int
    position_mm: float
    host_receive_time_s: float


class ArduinoController:
    """Minimal safe controller for actuator_limits_1ms.ino."""

    COMPLETION_MESSAGES = (
        "Target reached.",
        "Warning: Stall detected / limit reached. Motor stopped.",
        "Forward limit switch triggered. Motor stopped.",
        "Reverse limit switch triggered. Motor stopped.",
    )

    def __init__(self, port: str = "COM3", baud: int = 115200) -> None:
        self.port = port
        self.baud = baud
        self.ser: serial.Serial | None = None
        self._running = threading.Event()
        self._telemetry_ready = threading.Event()
        self._move_acknowledged = threading.Event()
        self._completed = threading.Event()
        self._write_lock = threading.Lock()
        self._reader: threading.Thread | None = None
        self._telemetry: list[ArduinoTelemetry] = []
        self._telemetry_lock = threading.Lock()
        self._scope_origin: float | None = None
        self.last_completion_message: str | None = None

    def open(self) -> None:
        connection = serial.Serial()
        connection.port = self.port
        connection.baudrate = self.baud
        connection.timeout = 0.1
        # Avoid an Arduino reset caused by a DTR/RTS transition where supported.
        connection.dtr = False
        connection.rts = False
        connection.open()
        self.ser = connection
        self._running.set()
        self._reader = threading.Thread(
            target=self._read_loop, name="arduino-serial-reader", daemon=True
        )
        self._reader.start()
        if not self._telemetry_ready.wait(timeout=3.0):
            self.close()
            raise RuntimeError(
                "Arduino did not produce valid P,<time_ms>,<position_mm> "
                "telemetry within 3 seconds. Confirm actuator_limits_1ms.ino "
                "is loaded and the baud rate is correct."
            )
        # Let any partial boot/reset line clear before accepting commands.
        time.sleep(0.2)
        LOGGER.info("Opened Arduino on %s at %d baud", self.port, self.baud)

    def set_scope_origin(self, host_perf_counter: float) -> None:
        self._scope_origin = host_perf_counter
        with self._telemetry_lock:
            self._telemetry.clear()

    def _read_loop(self) -> None:
        assert self.ser is not None
        while self._running.is_set():
            try:
                raw = self.ser.readline()
            except serial.SerialException as exc:
                if self._running.is_set():
                    LOGGER.error("Arduino serial read failed: %s", exc)
                break
            if not raw:
                continue
            line = raw.decode("utf-8", errors="ignore").strip()
            if line.startswith("P,"):
                parts = line.split(",")
                if len(parts) != 3:
                    continue
                try:
                    sample = ArduinoTelemetry(
                        arduino_time_ms=int(parts[1]),
                        position_mm=float(parts[2]),
                        host_receive_time_s=(
                            time.perf_counter() - self._scope_origin
                            if self._scope_origin is not None
                            else float("nan")
                        ),
                    )
                except ValueError:
                    continue
                self._telemetry_ready.set()
                with self._telemetry_lock:
                    self._telemetry.append(sample)
                continue

            if line:
                LOGGER.info("Arduino: %s", line)
            if line.startswith("Moving to:"):
                self._move_acknowledged.set()
            if (
                self._move_acknowledged.is_set()
                and any(message in line for message in self.COMPLETION_MESSAGES)
            ):
                self.last_completion_message = line
                self._completed.set()

    def send(self, command: str) -> None:
        if self.ser is None or not self.ser.is_open:
            raise RuntimeError("Arduino serial connection is not open")
        with self._write_lock:
            self.ser.write((command.strip() + "\n").encode("ascii"))
            self.ser.flush()
        LOGGER.info("Sent Arduino command: %s", command)

    def move_to(self, target_mm: float) -> None:
        self._move_acknowledged.clear()
        self._completed.clear()
        self.last_completion_message = None
        self.send(f"M{target_mm:.6f}")

    @property
    def move_acknowledged(self) -> bool:
        return self._move_acknowledged.is_set()

    def wait_for_completion(self, timeout_s: float) -> bool:
        return self._completed.wait(timeout_s)

    def stop(self) -> None:
        self.send("S")

    def telemetry_frame(self) -> pd.DataFrame:
        with self._telemetry_lock:
            samples = list(self._telemetry)
        return pd.DataFrame(
            [asdict(sample) for sample in samples],
            columns=("arduino_time_ms", "position_mm", "host_receive_time_s"),
        )

    def close(self) -> None:
        if self.ser is None:
            return
        try:
            if self.ser.is_open:
                try:
                    self.stop()
                except (RuntimeError, serial.SerialException):
                    pass
        finally:
            self._running.clear()
            if self._reader is not None:
                self._reader.join(timeout=0.5)
            if self.ser.is_open:
                self.ser.close()
            self.ser = None
            LOGGER.info("Closed Arduino connection")

    def __enter__(self) -> "ArduinoController":
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def sleep_until(deadline: float) -> None:
    """Sleep against a monotonic deadline without accumulating phase error."""
    remaining = deadline - time.perf_counter()
    if remaining > 0:
        time.sleep(remaining)


def run_synchronized_acquisition(args: argparse.Namespace) -> tuple[Path, Path]:
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    synchronized_path = output_dir / f"{run_stamp}_synchronized_measurements.csv"
    telemetry_path = output_dir / f"{run_stamp}_arduino_telemetry_diagnostic.csv"
    metadata_path = output_dir / f"{run_stamp}_sync_metadata.json"

    calibration = Calibration(force_zero_v=args.force_zero_v)
    scope = YokogawaSyncAcquisition(
        address=args.yokogawa_address,
        sampling_rate=args.sampling_rate,
        record_length=args.record_length,
        time_div=args.time_div,
        force_channel=args.force_channel,
        displacement_channel=args.displacement_channel,
        calibration=calibration,
    )
    arduino = ArduinoController(port=args.port, baud=args.baud)

    scope_started = False
    command_time_s: float | None = None
    movement_completed = False
    try:
        scope.open()
        actual_rate_hz, actual_length = scope.configure()
        duration_s = actual_length / actual_rate_hz
        if args.pre_roll + args.post_roll >= duration_s:
            raise ValueError(
                "pre-roll plus post-roll must be shorter than the scope record "
                f"({duration_s:.3f} s)"
            )
        movement_window_s = duration_s - args.pre_roll - args.post_roll

        arduino.open()
        host_start = scope.start()
        scope_started = True
        arduino.set_scope_origin(host_start)
        sleep_until(host_start + args.pre_roll)

        command_time_s = time.perf_counter() - host_start
        arduino.move_to(args.target_mm)
        LOGGER.info(
            "Actuator commanded at t=%.6f s; movement window is %.3f s",
            command_time_s,
            movement_window_s,
        )
        movement_completed = arduino.wait_for_completion(movement_window_s)
        if not movement_completed:
            LOGGER.warning("Movement window expired; commanding actuator stop")
            arduino.stop()

        # Keep the scope running for the full configured record duration. This
        # preserves the stationary post-roll and avoids a partial waveform.
        sleep_until(host_start + duration_s)
        scope.stop()
        scope_started = False
        frame = scope.download()
    finally:
        try:
            if arduino.ser is not None:
                arduino.stop()
        except Exception as exc:
            LOGGER.warning("Could not send final Arduino stop: %s", exc)
        if scope_started:
            try:
                scope.stop()
            except Exception as exc:
                LOGGER.warning("Could not stop Yokogawa: %s", exc)
        # Close on failures during configuration, acquisition, or download.
        # The later calls are intentionally idempotent after a successful run.
        arduino.close()
        scope.close()

    try:
        frame["motion_detected"] = False
        if "displacement_mm" in frame:
            onset_index = detect_motion_onset(
                frame["displacement_mm"],
                actual_rate_hz,
                baseline_duration_s=min(0.3, args.pre_roll * 0.8),
                minimum_threshold_mm=args.motion_threshold_mm,
                consecutive_samples=args.motion_samples,
            )
            if onset_index is not None:
                frame.loc[onset_index:, "motion_detected"] = True
                onset_time_s = onset_index / actual_rate_hz
                frame["time_from_motion_onset_s"] = (
                    frame["time_s"] - onset_time_s
                )
                LOGGER.info(
                    "Detected motion onset at sample %d (t=%.6f s)",
                    onset_index,
                    onset_time_s,
                )
            else:
                onset_time_s = None
                frame["time_from_motion_onset_s"] = float("nan")
                LOGGER.warning("No sustained displacement motion was detected")
        else:
            onset_index = None
            onset_time_s = None
            frame["time_from_motion_onset_s"] = float("nan")
            LOGGER.info("Displacement channel is disabled; motion detection skipped")

        save_synchronized_csv(frame, synchronized_path)
        telemetry = arduino.telemetry_frame()
        telemetry.to_csv(telemetry_path, index=False)
        metadata = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "yokogawa_address": args.yokogawa_address,
            "arduino_port": args.port,
            "arduino_baud": args.baud,
            "requested_sampling_rate": args.sampling_rate,
            "actual_sampling_rate_hz": actual_rate_hz,
            "actual_record_length": actual_length,
            "force_channel": args.force_channel,
            "displacement_channel": args.displacement_channel,
            "record_duration_s": actual_length / actual_rate_hz,
            "pre_roll_s": args.pre_roll,
            "post_roll_s": args.post_roll,
            "actuator_target_mm": args.target_mm,
            "actuator_command_time_s": command_time_s,
            "actuator_move_acknowledged": arduino.move_acknowledged,
            "actuator_completion_received": movement_completed,
            "actuator_completion_message": arduino.last_completion_message,
            "motion_onset_index": onset_index,
            "motion_onset_time_s": onset_time_s,
            "calibration": asdict(calibration),
            "note": (
                "Yokogawa channels are time-matched. Arduino telemetry host times "
                "are diagnostic only because USB serial is not a shared clock."
            ),
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    finally:
        arduino.close()
        scope.close()

    return synchronized_path, metadata_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Acquire synchronized Yokogawa force/displacement while Arduino moves"
    )
    parser.add_argument("--target-mm", type=float, default=1.0)
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--sampling-rate", default="1000Hz")
    parser.add_argument("--record-length", type=int, default=5000)
    parser.add_argument("--time-div", default="500ms")
    parser.add_argument("--pre-roll", type=float, default=0.5)
    parser.add_argument("--post-roll", type=float, default=0.5)
    parser.add_argument(
        "--force-channel",
        type=parse_optional_channel,
        default=2,
        metavar="CHANNEL|off",
        help="Yokogawa force/load-cell channel; default: 2",
    )
    parser.add_argument(
        "--displacement-channel",
        type=parse_optional_channel,
        default=None,
        metavar="CHANNEL|off",
        help="Yokogawa displacement channel; default: off",
    )
    parser.add_argument("--force-zero-v", type=float, default=0.680)
    parser.add_argument("--motion-threshold-mm", type=float, default=0.001)
    parser.add_argument("--motion-samples", type=int, default=10)
    parser.add_argument("--yokogawa-address", default=DEFAULT_YOKOGAWA_ADDRESS)
    parser.add_argument(
        "--output-dir",
        default=str(Path.home() / "Desktop" / "SoyeonChoi" / "QZS" / "sync_runs"),
    )
    return parser


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    args = build_parser().parse_args()
    if args.target_mm < 0:
        raise SystemExit("--target-mm must be non-negative")
    if args.pre_roll < 0 or args.post_roll < 0:
        raise SystemExit("--pre-roll and --post-roll must be non-negative")
    if args.motion_samples < 1:
        raise SystemExit("--motion-samples must be at least 1")
    if args.force_channel is None and args.displacement_channel is None:
        raise SystemExit("At least one measurement channel must be enabled")
    if (
        args.force_channel is not None
        and args.force_channel == args.displacement_channel
    ):
        raise SystemExit("Force and displacement cannot use the same channel")

    synchronized_path, metadata_path = run_synchronized_acquisition(args)
    print(f"Synchronized data: {synchronized_path}")
    print(f"Run metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
