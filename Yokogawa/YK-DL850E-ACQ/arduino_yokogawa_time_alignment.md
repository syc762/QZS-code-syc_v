# Arduino and Yokogawa Time Alignment

The two programs both target a 1 ms interval, but they do not currently create synchronized 1 ms measurements.

## Current Arduino timing

`actuator_limits_1ms.ino` schedules position telemetry with:

```cpp
const unsigned long POSITION_SAMPLE_INTERVAL_US = 1000;
```

The loop checks `micros()` and emits:

```text
P,<Arduino millis>,<position mm>
```

This is a software schedule, not a hardware sampling clock. Loop work, encoder interrupts, command processing, and blocking `Serial.print()` calls affect the actual interval.

At 115,200 baud, the serial link carries roughly 11,520 bytes/s after serial framing. A line such as `P,12345678,12.3456` is about 22 bytes. Sending 1,000 lines/s would require approximately 22,000 bytes/s, so the current text format cannot reliably sustain 1 kHz. When the transmit buffer fills, `Serial.print()` blocks and slows the loop. The `lastPositionSampleUs += 1000` logic may subsequently produce catch-up bursts rather than independently measured 1 ms samples.

The host program `P_E_updated_1ms.py` correctly uses Arduino timestamps instead of Python receipt times. However, it starts recording after detecting movement, independently of the Yokogawa acquisition start.

## Current Yokogawa timing

The synchronized workflow configures:

```python
desired_sample_rate = "1000Hz"
desired_record_length = 5000
force_channel = 2
displacement_channel = None
```

The Yokogawa uses a hardware sampling clock, producing one sample per
millisecond for five seconds. When both measurement roles are enabled, their
channels share that clock, so force sample `i` and displacement sample `i` are
matched in time. Sequential waveform download does not change this relationship
because the channels were acquired together.

The current start/stop sequence is:

```python
self.yk.write(':START')
time.sleep(acquisition_time)
self.yk.write(':STOP')
```

It does not establish a shared time origin with the Arduino.

## Recommended architecture

Use one Python program as experiment coordinator and a hardware signal to establish the common start:

```text
Python arms Yokogawa
        ↓
Python sends actuator command
        ↓
Arduino changes a SYNC output pin
        ├──→ Yokogawa external trigger
        └──→ Arduino records t = 0
        ↓
Yokogawa acquires force and displacement together
Arduino optionally records encoder position
        ↓
Python downloads and aligns the datasets
```

## Configurable measurement roles

The coordinator accepts `--force-channel` and `--displacement-channel`. Each
value can be a positive channel number or `off`. At least one role must remain
enabled, and the same physical channel cannot serve both roles.

The default is load-cell/force-only on Yokogawa channel 2. The Arduino still
reports actuator displacement as diagnostic telemetry:

```text
--force-channel 2 --displacement-channel off
```

Enable traditional paired acquisition with:

```text
--force-channel 2 --displacement-channel 1
```

## If displacement comes from Yokogawa channel 2

This is the simplest and best arrangement:

- Keep the load cell on channel 2. If Yokogawa displacement is also required,
  assign it to a separate channel such as channel 1.
- Arm the Yokogawa for external-triggered, single-shot acquisition.
- Make the Arduino emit a rising-edge synchronization pulse when movement begins.
- Connect that pulse to the Yokogawa external trigger.
- Save a time column using the verified sampling rate:

  ```python
  time_s = np.arange(number_of_samples) / actual_sampling_rate
  ```

The output is directly synchronized:

```text
time_s, force_N, displacement_mm
0.000,  ..., ...
0.001,  ..., ...
0.002,  ..., ...
```

Arduino telemetry is not needed to build the force–displacement curve, though encoder data can remain as a diagnostic.

## If displacement must come from the Arduino encoder

The Arduino and Yokogawa clocks are independent and will drift even if both nominally run at 1 kHz. Use a shared trigger and resample encoder positions onto the Yokogawa time grid:

```python
t_yk = np.arange(N) / actual_scope_rate
t_arduino = (arduino_us - arduino_t0_us) / 1e6

position_at_scope_samples = np.interp(
    t_yk,
    t_arduino,
    encoder_position_mm,
)
```

For longer acquisitions, use a second synchronization pulse at the end to estimate and correct clock drift.

## Arduino telemetry improvements

For genuine 1 kHz telemetry, use compact binary packets and a higher baud rate:

```cpp
struct PositionPacket {
    uint32_t time_us;
    int32_t encoder_ticks;
};
```

Recommended changes:

- Timestamp with `micros()` rather than `millis()`.
- Capture samples on a timer-driven schedule.
- Buffer samples in a ring buffer.
- Transmit separately from sampling.
- Transmit integer encoder ticks and convert them in Python.
- Add a sequence number to detect dropped packets.
- Prefer 230,400 or 500,000 baud for additional margin.

## Practical recommendation

Treat the Yokogawa as the authoritative measurement clock:

- Yokogawa: 1,000 Hz, load-cell force on channel 2 by default, with Yokogawa
  displacement disabled.
- Arduino: actuator control and a synchronization pulse.
- One Python coordinator: configure and arm the scope, command motion, wait for completion, download waveforms, and write one synchronized CSV.
- Arduino encoder: optional secondary position verification.

When both roles are enabled, this guarantees that every reported force value
has a displacement value captured by the same instrument at the same sample
index. Single-channel modes save only the applicable voltage and calibration.
