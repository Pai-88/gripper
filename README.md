# gripper

Control software for a 4-DOF robotic arm that switches between hand-tracking teleoperation and autonomous visual-servoing grasps.

## At a glance

| | |
|---|---|
| Arm | Hiwonder xArm 1S, six LX bus servos (4 DOF plus grip) on a separate 7.4 V rail |
| Compute | Raspberry Pi 5 for perception and planning; ESP32 for servo control and safety |
| Teleop | Fixed USB webcam, MediaPipe hand tracking, One-Euro filtered mapping |
| Autonomous grasp | Wrist camera, blob, YOLO11n or GG-CNN detection, image-based visual servoing (IBVS) |
| Link | USB-CDC at 1 Mbaud, CRC-8/MAXIM framed messages, 50 Hz command stream |
| MCU safety | 200 Hz slew limit, soft joint limits, 200 ms command watchdog, e-stop MOSFET |
| Tests | 100 unit tests, no dependencies needed to run them |

## Status

Software complete and unit-tested, and the state machine runs end to end in `--dry-run`; it has not yet been run on the arm. Remaining hardware steps: flash the ESP32, calibrate servo limits, capture the hand-eye transform and train the grasp models.

## How it works

- A hand gesture switches between teleop and autonomous modes.
- In teleop, the arm follows the operator's hand as tracked by the fixed webcam.
- In autonomous mode, the wrist camera finds an object, IBVS aligns the gripper to it, and the arm picks it up once the operator confirms with a gesture.
- The Pi clamps and slew-limits every command; the ESP32 clamps again independently and stops the arm if the Pi hangs or the USB cable is pulled.
- A normally-closed e-stop cuts servo power through a low-side MOSFET. The open-palm gesture stop is a convenience, never the only stop.

```
hand   -> USB webcam   --+
object -> wrist camera --+--> Raspberry Pi 5: vision, IBVS, state machine, controller
                                     |  USB-CDC 1 Mbaud, CRC-framed
                                     v
                              ESP32: slew limit, joint limits, watchdog, e-stop
                                     |
                                     v
                              6 LX bus servos (7.4 V rail, never from the Pi)
```

## Repository layout

| Path | Contents |
|---|---|
| `gripper/` | Python package: protocol, kinematics, state machine, control, vision, comms, safety, telemetry |
| `firmware/esp32_servo/` | ESP32 firmware; see its [README](firmware/esp32_servo/README.md) for wiring and flashing |
| `firmware/test/` | C tests for the servo protocol and CRC |
| `config/robot.yaml` | Joint limits, geometry and rates (edit this) |
| `tools/` | Limit generator, calibration, servo sweep, replay, dataset prep, GG-CNN training |
| `tests/` | Python unit tests |

## Getting started

No hardware or dependencies needed:

```bash
python3 run_tests.py                   # unit tests
python3 tools/gen_firmware_limits.py   # ESP32 limits header from robot.yaml
python3 -m gripper.main --dry-run      # state machine, no cameras or servos
```

On the Pi, with the full dependencies:

```bash
pip install -e .
python3 tools/download_models.py                    # MediaPipe gesture recogniser
python3 -m gripper.vision.teleop_hands --preview    # hand tracking only, no arm
python3 tools/servo_sweep.py --joint base --port /dev/ttyACM0
python3 -m gripper.main --dashboard                 # dashboard at http://<pi>:8000
```

After changing limits or geometry in `config/robot.yaml`, re-run `tools/gen_firmware_limits.py` and reflash the ESP32 so both sides agree.

<details>
<summary>Pi to ESP32 protocol</summary>

Joint angles travel as unsigned centidegrees offset from each joint's `min_deg` (0 to 18000). The conversion to servo units exists in two mirrored places, `gripper/comms/mcu_link.py` and `firmware/esp32_servo/limits.h`. Command frames carry a CRC-8/MAXIM checksum implemented identically in `gripper/protocol.py` and `firmware/esp32_servo/protocol.h`; `tests/test_protocol.py` pins it (`crc8_maxim("123456789") == 0xA1`).
</details>

<details>
<summary>Package modules</summary>

| Module | Role |
|---|---|
| `protocol.py` | Serial wire format and CRC-8/MAXIM (source of truth) |
| `kinematics.py` | Closed-form two-link IK and FK |
| `state_machine.py` | IDLE, TELEOP, ARM_AUTO, AUTO_GRASP, RETURN, ESTOP |
| `control/` | Joint limits, teleop mapping, controller, servoing |
| `vision/` | Gestures, hand tracking, grasp detection, time-of-flight |
| `comms/` | Async serial link to the ESP32 |
| `safety/` | Pi-side watchdog |
| `telemetry/` | JSONL logger and FastAPI dashboard |
</details>
