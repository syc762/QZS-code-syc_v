"""Synchronized two-channel acquisition for the Yokogawa DL850E.

This module deliberately separates scope configuration, acquisition, and
waveform download.  A coordinator can therefore start the scope, command an
actuator during the acquisition window, and stop/download the scope afterward.

Force and displacement roles are configurable and either role may be disabled.
When both are enabled, they use the same Yokogawa sampling clock, so samples
with the same index are matched in time.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import pyvisa


LOGGER = logging.getLogger(__name__)

DEFAULT_YOKOGAWA_ADDRESS = (
    "USB0::0x0B21::0x003F::39314B373135373833::INSTR"
)


def extract_number(value: Any) -> float:
    """Return the first number in a Yokogawa response."""
    match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(value))
    if not match:
        raise ValueError(f"No numeric value in response: {value!r}")
    return float(match.group(0))


def parse_rate_hz(value: str | float | int) -> float:
    """Parse Hz strings without losing k/M/G prefixes."""
    if isinstance(value, (float, int)):
        rate = float(value)
    else:
        match = re.fullmatch(
            r"\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*([kKmMgG]?)\s*(?:[hH][zZ])?\s*",
            value,
        )
        if not match:
            raise ValueError(f"Invalid sampling rate: {value!r}")
        scale = {"": 1.0, "k": 1e3, "m": 1e6, "g": 1e9}
        rate = float(match.group(1)) * scale[match.group(2).lower()]
    if rate <= 0:
        raise ValueError("Sampling rate must be positive")
    return rate


@dataclass(frozen=True)
class Calibration:
    """Force and displacement conversion constants from the existing yk.py."""

    force_zero_v: float = 0.680
    force_mass_per_v: float = 1.2066
    gravity_m_s2: float = 9.81
    displacement_zero_v: float = 1.999588675
    displacement_span_mm: float = 38.1
    displacement_endpoint_v: float = 2e-5
    sensor_spring_n_per_mm: float = 0.101


class YokogawaSyncAcquisition:
    """Control a two-channel Yokogawa acquisition without owning actuator timing."""

    def __init__(
        self,
        address: str = DEFAULT_YOKOGAWA_ADDRESS,
        sampling_rate: str = "1000Hz",
        record_length: int = 5000,
        time_div: str = "500ms",
        force_channel: int | None = 2,
        displacement_channel: int | None = None,
        calibration: Calibration | None = None,
        timeout_ms: int = 5000,
        resource_manager: Any | None = None,
    ) -> None:
        if record_length <= 0:
            raise ValueError("record_length must be positive")
        if force_channel is None and displacement_channel is None:
            raise ValueError("At least one measurement channel must be enabled")
        for role, channel in (
            ("force", force_channel),
            ("displacement", displacement_channel),
        ):
            if channel is not None and channel < 1:
                raise ValueError(f"{role}_channel must be a positive channel number")
        if force_channel is not None and force_channel == displacement_channel:
            raise ValueError("Force and displacement cannot use the same channel")
        self.address = address
        self.requested_rate_text = sampling_rate
        self.requested_rate_hz = parse_rate_hz(sampling_rate)
        self.record_length = int(record_length)
        self.time_div = time_div
        self.force_channel = force_channel
        self.displacement_channel = displacement_channel
        self.calibration = calibration or Calibration()
        self.timeout_ms = timeout_ms
        self._resource_manager = resource_manager
        self.yk: Any | None = None
        self.actual_rate_hz: float | None = None
        self.actual_record_length: int | None = None
        self._acquiring = False

    @property
    def enabled_channels(self) -> tuple[int, ...]:
        """Return enabled physical channels without duplicates."""
        return tuple(
            channel
            for channel in (self.force_channel, self.displacement_channel)
            if channel is not None
        )

    @property
    def acquisition_duration_s(self) -> float:
        rate = self.actual_rate_hz or self.requested_rate_hz
        length = self.actual_record_length or self.record_length
        return length / rate

    def open(self) -> None:
        rm = self._resource_manager or pyvisa.ResourceManager()
        resources = rm.list_resources()
        if self.address not in resources:
            raise RuntimeError(
                f"Yokogawa not found at {self.address}. "
                f"Available VISA resources: {resources}"
            )
        self.yk = rm.open_resource(self.address, timeout=self.timeout_ms)
        LOGGER.info("Opened Yokogawa at %s", self.address)

    def _require_open(self) -> Any:
        if self.yk is None:
            raise RuntimeError("Yokogawa connection is not open")
        return self.yk

    def configure(self) -> tuple[float, int]:
        yk = self._require_open()
        yk.write(":STOP")
        yk.write(":CALibrate:MODE OFF")
        yk.write(":COMMunicate:REMote ON")
        yk.write(":ACQuire:MODE NORMal")
        yk.write(":WAVeform:FORMat WORD")
        yk.write(":WAVeform:BYTeorder LSBFIRST")

        for channel in self.enabled_channels:
            yk.write(f":CHANnel{channel}:DISPlay ON")
            yk.write(f":CHANnel{channel}:PROBe 1")
            yk.write(f":CHANnel{channel}:VOLTage:COUPling DC")

        # Set coupled timebase values, then query what the instrument accepted.
        yk.write(f":TIMebase:TDIV {self.time_div}")
        yk.write(f":ACQuire:RLENgth {self.record_length}")
        yk.write(f":TIMebase:SRATe {self.requested_rate_text}")
        time.sleep(0.5)

        self.actual_rate_hz = extract_number(yk.query(":TIMebase:SRATe?"))
        self.actual_record_length = int(
            extract_number(yk.query(":ACQuire:RLENgth?"))
        )
        if not np.isclose(self.actual_rate_hz, self.requested_rate_hz):
            LOGGER.warning(
                "Sampling rate adjusted by scope: requested %.6g Hz, actual %.6g Hz",
                self.requested_rate_hz,
                self.actual_rate_hz,
            )
        if self.actual_record_length != self.record_length:
            LOGGER.warning(
                "Record length adjusted by scope: requested %d, actual %d",
                self.record_length,
                self.actual_record_length,
            )
        LOGGER.info(
            "Configured %.6g Hz, %d points (%.3f s)",
            self.actual_rate_hz,
            self.actual_record_length,
            self.acquisition_duration_s,
        )
        return self.actual_rate_hz, self.actual_record_length

    def start(self) -> float:
        """Start acquisition and return the host monotonic timestamp."""
        yk = self._require_open()
        if self.actual_rate_hz is None:
            raise RuntimeError("Configure the Yokogawa before starting")
        if self._acquiring:
            raise RuntimeError("Yokogawa acquisition is already running")
        host_start = time.perf_counter()
        yk.write(":START")
        self._acquiring = True
        LOGGER.info("Yokogawa acquisition started")
        return host_start

    def stop(self) -> float:
        """Stop acquisition and return the host monotonic timestamp."""
        yk = self._require_open()
        host_stop = time.perf_counter()
        yk.write(":STOP")
        self._acquiring = False
        LOGGER.info("Yokogawa acquisition stopped")
        return host_stop

    def _download_channel(self, channel: int) -> np.ndarray:
        yk = self._require_open()
        length = self.actual_record_length or self.record_length
        yk.write(f":WAVeform:TRACe {channel}")
        yk.write(f":WAVeform:START 0;:WAVeform:END {length - 1}")
        raw = yk.query_binary_values(
            "WAVeform:SEND?", datatype="h", container=np.array
        )
        offset = extract_number(yk.query(":WAVeform:OFFSet?"))
        waveform_range = extract_number(yk.query(":WAVeform:RANGe?"))
        volts = waveform_range * np.asarray(raw, dtype=float) * 10.0 / 24000.0
        volts += offset
        LOGGER.info("Downloaded %d samples from channel %d", len(volts), channel)
        return volts

    def download(self) -> pd.DataFrame:
        """Download both channels and return calibrated, time-matched rows."""
        if self._acquiring:
            raise RuntimeError("Stop acquisition before downloading waveforms")
        if self.actual_rate_hz is None:
            raise RuntimeError("No configured acquisition to download")

        channel_data: dict[str, np.ndarray] = {}
        if self.force_channel is not None:
            channel_data["force"] = self._download_channel(self.force_channel)
        if self.displacement_channel is not None:
            channel_data["displacement"] = self._download_channel(
                self.displacement_channel
            )

        sample_count = min(len(values) for values in channel_data.values())
        lengths = {role: len(values) for role, values in channel_data.items()}
        if any(length != sample_count for length in lengths.values()):
            LOGGER.warning(
                "Channel lengths differ (%s); trimming to %d",
                lengths,
                sample_count,
            )
        channel_data = {
            role: values[:sample_count] for role, values in channel_data.items()
        }
        cal = self.calibration
        output: dict[str, np.ndarray] = {
            "sample_index": np.arange(sample_count, dtype=int),
            "time_s": np.arange(sample_count) / self.actual_rate_hz,
        }

        measured_force_n: np.ndarray | None = None
        displacement_mm: np.ndarray | None = None
        sensor_spring_force_n: np.ndarray | None = None
        if "force" in channel_data:
            force_v = channel_data["force"]
            measured_force_n = (
                cal.gravity_m_s2
                * cal.force_mass_per_v
                * (force_v - cal.force_zero_v)
            )
            output["force_voltage_V"] = force_v
            output["measured_force_N"] = measured_force_n

        if "displacement" in channel_data:
            displacement_v = channel_data["displacement"]
            displacement_scale = cal.displacement_span_mm / (
                cal.displacement_endpoint_v - cal.displacement_zero_v
            )
            displacement_mm = displacement_scale * (
                displacement_v - cal.displacement_zero_v
            )
            sensor_spring_force_n = cal.sensor_spring_n_per_mm * displacement_mm
            output["displacement_voltage_V"] = displacement_v
            output["displacement_mm"] = displacement_mm
            output["sensor_spring_force_N"] = sensor_spring_force_n

        if measured_force_n is not None and sensor_spring_force_n is not None:
            output["corrected_force_N"] = (
                measured_force_n - sensor_spring_force_n
            )

        return pd.DataFrame(output)

    def close(self) -> None:
        if self.yk is None:
            return
        try:
            if self._acquiring:
                self.yk.write(":STOP")
            self.yk.write(":CALibrate:MODE OFF")
            self.yk.write(":COMMunicate:REMote OFF")
        finally:
            self.yk.close()
            self.yk = None
            self._acquiring = False
            LOGGER.info("Closed Yokogawa connection")

    def __enter__(self) -> "YokogawaSyncAcquisition":
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def detect_motion_onset(
    displacement_mm: Iterable[float],
    sampling_rate_hz: float,
    baseline_duration_s: float = 0.3,
    minimum_threshold_mm: float = 0.001,
    sigma_multiplier: float = 5.0,
    consecutive_samples: int = 10,
) -> int | None:
    """Return the first sustained displacement-change index, or None."""
    values = np.asarray(list(displacement_mm), dtype=float)
    baseline_count = min(
        len(values), max(2, int(round(baseline_duration_s * sampling_rate_hz)))
    )
    if baseline_count < 2 or consecutive_samples < 1:
        return None
    baseline = values[:baseline_count]
    threshold = max(
        sigma_multiplier * float(np.std(baseline)), minimum_threshold_mm
    )
    moving = np.abs(values - float(np.mean(baseline))) > threshold
    window = np.convolve(
        moving.astype(np.int16), np.ones(consecutive_samples, dtype=np.int16), mode="valid"
    )
    matches = np.flatnonzero(window == consecutive_samples)
    return int(matches[0]) if len(matches) else None


def save_synchronized_csv(data: pd.DataFrame, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(destination, index=False)
    LOGGER.info("Saved synchronized data to %s", destination)
    return destination
