# Acquiring Yokogawa Data While the Actuator Moves

The simplest reliable approach is to start the Yokogawa first, collect a short stationary baseline, and then command the Arduino to move. Motion onset can be detected afterward from the displacement signal.

Do not rely on starting the scope only a few milliseconds early through Python. USB/VISA and USB serial timing can vary by several milliseconds or more. Use a pre-roll of approximately 250–500 ms.

## Recommended sequence

1. Configure the Yokogawa for 1,000 Hz.
2. Verify the actual sampling rate and record length.
3. Start Yokogawa acquisition.
4. Wait 0.5 seconds.
5. Send the Arduino movement command.
6. Allow the actuator to complete its movement.
7. Wait another 0.25–0.5 seconds.
8. Stop the Yokogawa and download both channels.
9. Find motion onset from channel-2 displacement.

At 1,000 Hz, a possible five-second record is:

```text
0.0–0.5 s      stationary baseline
0.5–4.5 s      actuator movement
4.5–5.0 s      final stationary baseline
```

A 5,000-point record covers five seconds.

## Why this works

The synchronized workflow defaults to load-cell force on Yokogawa channel 2,
with Yokogawa displacement disabled and an actuator target of 1.0 mm. The
Arduino separately reports actuator displacement. Enable paired Yokogawa
acquisition with distinct physical channels, for example:

```powershell
--force-channel 2 --displacement-channel 1
```

When both roles are enabled, the Yokogawa samples force and displacement
together. Each output row is already a synchronized pair:

```text
time, force, displacement
```

Arduino timestamps are not needed to associate force with displacement. The
exact physical onset can be detected from measured displacement rather than
inferred from when Python sent the command. If displacement is disabled,
automatic motion-onset detection is skipped.

A typical onset detector calculates the initial baseline and noise, finds the first displacement exceeding a threshold, and requires several consecutive samples to reject noise:

```python
baseline = displacement_mm[:300]
baseline_mean = baseline.mean()
noise_std = baseline.std()

moving = np.abs(displacement_mm - baseline_mean) > max(
    5 * noise_std,
    0.001,  # minimum meaningful displacement threshold in mm
)

# Require 10 consecutive samples: 10 ms at 1 kHz.
window = np.convolve(moving.astype(int), np.ones(10, dtype=int), mode="valid")
start_index = np.flatnonzero(window == 10)[0]
start_time_s = start_index / actual_sampling_rate
```

## Easiest implementation

Combine actuator control and Yokogawa acquisition in one coordinating Python program:

```python
scope.start()
time.sleep(0.5)          # stationary pre-roll

arduino.write(b"M1.0\n")

time.sleep(move_window)
arduino.write(b"S\n")

time.sleep(0.5)          # stationary post-roll
scope.stop()
scope.download()
```

Acquisition duration should cover the expected movement plus pre-roll and post-roll. Do not rely solely on `record_length / sampling_rate` unless the actuator is guaranteed to finish inside that period.

Always include safe cleanup:

```python
try:
    scope.start()
    # Command and measure movement.
finally:
    arduino.write(b"S\n")
    scope.stop()
```

## Most robust implementation

For stronger synchronization, connect an Arduino digital output to the Yokogawa external-trigger input:

1. Arm the Yokogawa in single-trigger mode with 10–20% pre-trigger data.
2. Send the Arduino movement command.
3. Immediately before applying motor PWM, have the Arduino generate a trigger pulse.
4. Let the pulse trigger the Yokogawa.
5. Record both the stationary baseline and actuator response.

This creates an exact command reference:

```text
negative time → stationary pre-trigger data
t = 0         → Arduino trigger pulse
positive time → actuator response
```

Generate the pulse inside the Arduino immediately before `setPWM()`. This removes Python, USB, and serial latency from the synchronization point.

## Recommendation

Begin with software-coordinated pre-roll:

- Start the Yokogawa 500 ms early.
- Command actuator movement.
- Detect actual motion from Yokogawa channel 2.
- Continue collecting for 500 ms after stopping.
- Save a time column based on the verified 1 kHz rate.

This requires no wiring changes and supports displacement-only, force-only, or
paired force-versus-displacement measurements. Add the Arduino trigger wire
later if command-to-response timing must be accurate to the millisecond.

The Arduino's current 1 kHz text telemetry overloads its 115,200-baud serial connection and may delay commands. Because the Yokogawa already measures displacement, reduce or disable Arduino position telemetry during synchronized acquisition.
