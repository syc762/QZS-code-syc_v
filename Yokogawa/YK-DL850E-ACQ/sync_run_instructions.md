# Synchronized Yokogawa and Arduino Run Instructions

## What the new scripts do

- `sync_yk.py` controls the Yokogawa and downloads whichever force and/or
  displacement channels are enabled. When both are enabled, they use the
  shared Yokogawa hardware sampling clock.
- `sync_actuator_control.py` is the experiment coordinator. It starts the
  Yokogawa, records a stationary pre-roll, commands the Arduino actuator,
  preserves a post-roll, stops both devices safely, and saves synchronized
  force/displacement rows.

The Yokogawa is the authoritative clock. Arduino telemetry is saved separately
as a diagnostic and is not used to match the force and displacement samples.

## Default run

From this directory, run:

```powershell
python .\sync_actuator_control.py --target-mm 1.0 --port COM3
```

Run the command from your normal PowerShell session. A restricted Codex
sandbox account may be able to list `COM3` but cannot necessarily open the
vendor VISA USB driver. When Codex runs the physical test, approve its request
to execute the hardware command outside the restricted token.

Default acquisition settings are:

- Sampling rate: 1,000 Hz
- Record length: 5,000 points (five seconds)
- Pre-roll: 0.5 seconds
- Post-roll: 0.5 seconds
- Actuator target: 1.0 mm
- Force/load-cell channel: channel 2
- Yokogawa displacement channel: off
- Force unloaded voltage: 0.680 V
- Arduino baud rate: 115,200

To use 0.650 V as the unloaded force-sensor voltage, add:

```powershell
--force-zero-v 0.650
```

To collect both force and Yokogawa displacement, assign a separate physical
channel to displacement. For example:

```powershell
--force-channel 2 --displacement-channel 1
```

Either role can be disabled explicitly:

```powershell
# Displacement only
--force-channel off --displacement-channel 1

# Force/load-cell only (the default)
--force-channel 2 --displacement-channel off
```

At least one role must remain enabled, and one physical channel cannot be used
for both roles.

Example with an explicit output directory:

```powershell
python .\sync_actuator_control.py `
  --target-mm 1.0 `
  --port COM3 `
  --force-channel 2 `
  --displacement-channel off `
  --force-zero-v 0.650 `
  --output-dir "C:\Users\students\Desktop\SoyeonChoi\QZS\sync_runs"
```

## Run sequence

1. Connect and configure the Yokogawa.
2. Open the Arduino serial connection while suppressing DTR/RTS reset where
   supported.
3. Start Yokogawa acquisition.
4. Wait for the 0.5-second stationary pre-roll.
5. Send `M<target_mm>` to the Arduino.
6. Wait for `Target reached`, a limit/stall message, or the movement timeout.
7. Send `S` if the movement window expires.
8. Keep the Yokogawa running until its complete record is acquired.
9. Stop and download both Yokogawa channels.
10. Detect physical motion onset from sustained channel-2 displacement.

The program sends `S` and stops the scope during exception cleanup.

## Output files

Each run produces:

- `*_synchronized_measurements.csv`
- `*_arduino_telemetry_diagnostic.csv`
- `*_sync_metadata.json`

Every synchronized CSV includes:

```text
sample_index
time_s
motion_detected
time_from_motion_onset_s
```

Force mode additionally includes:

```text
force_voltage_V
measured_force_N
```

Displacement mode additionally includes:

```text
displacement_voltage_V
displacement_mm
sensor_spring_force_N
```

When both roles are enabled, the CSV also includes:

```text
corrected_force_N
```

When both roles are enabled, rows with the same `sample_index` are time-matched
measurements taken by the same Yokogawa acquisition clock. When displacement is
disabled, motion-onset detection is skipped and its timing column is empty.

## Important Arduino telemetry limitation

`actuator_limits_1ms.ino` attempts to print text telemetry at 1 kHz over a
115,200-baud connection. That text rate can exceed the serial link capacity and
may delay Arduino command processing. The coordinator continuously drains the
host receive buffer, but it cannot prevent `Serial.print()` from blocking on the
Arduino itself.

For the current workflow, force and displacement synchronization remains valid
because both signals come from the Yokogawa. If Arduino command latency becomes
a problem, reduce the Arduino telemetry rate or change its telemetry to a
compact binary format.

## Safety checks before a physical run

- Verify the actuator limit switches and external pull-ups.
- Confirm the target position is mechanically safe.
- Confirm the enabled channel assignments match the physical wiring.
- Confirm the unloaded force voltage passed with `--force-zero-v`.
- Keep physical access to actuator power or emergency stop.
- Do not run the original actuator GUI at the same time; only one program can
  own `COM3`.
