"""Free-swing capture for Step 1 re-identification (SwingupControllerFixed.ino).

Holds the rotor at a=0 (arm stays put) while you release the pendulum rod by
hand, and logs (host_elapsed_s, pendulum_angle_deg) in the exact format
pendulum_model_id.py expects, straight into data/ so it is picked up by the
default --glob "data/encoder_log_*.csv".

Before running: motor power ON, board holding the arm still, nothing within
+-30 deg of the arm. Release the rod from a few different angles (small
~20-30 deg AND larger ~60-90 deg) during the capture window for a good fit.

    python3 swing-up/freeswing_capture.py --duration 40
    python3 swing-up/freeswing_capture.py --duration 40 --port COM17

Ctrl+C at any time sends HARD_STOP.
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from control_comms import ControlComms, StatusCode, DebugLevel, find_board_port  # noqa: E402

CMD_SET_HOME, CMD_SET_ACCEL, CMD_HARD_STOP, CMD_QUERY, CMD_RESET_SAFETY, CMD_ZERO_VEL = 0, 1, 2, 3, 4, 5
OBS_PEND, OBS_ROTOR, OBS_MEAS_PPS, OBS_TARGET_PPS, OBS_ACCEL, OBS_L6474, OBS_AGE = range(7)
BAUD = 500000


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--duration", type=float, default=40.0, help="s")
    ap.add_argument("--rate", type=float, default=100.0, help="Hz")
    ap.add_argument("--port", default=None)
    ap.add_argument("--yes", action="store_true", help="skip the Enter confirmation")
    args = ap.parse_args()

    port = find_board_port(args.port)
    ctrl = ControlComms(timeout=0.2, debug_level=DebugLevel.DEBUG_ERROR)
    if ctrl.connect(port, BAUD) is not StatusCode.OK:
        raise SystemExit(f"could not open {port}")
    time.sleep(2.0)

    rows = []
    try:
        ctrl.step(CMD_HARD_STOP, [0.0])
        ctrl.step(CMD_SET_HOME, [0.0])
        ctrl.step(CMD_RESET_SAFETY, [0.0])
        r = ctrl.step(CMD_QUERY, [0.0])
        if r is None or len(r[3]) != 7:
            raise SystemExit("no/odd reply -- is SwingupControllerFixed.ino on the board?")

        prompt = (f"\nArm will hold still for {args.duration:.0f} s while you release the "
                  "pendulum rod by hand (try a few different release angles). Press Enter ... ")
        if args.yes:
            print(prompt + "(--yes)")
        else:
            input(prompt)

        period = 1.0 / args.rate
        t0 = time.perf_counter()
        k = 0
        while True:
            t = time.perf_counter() - t0
            if t >= args.duration:
                break
            resp = ctrl.step(CMD_SET_ACCEL, [0.0])
            if resp is not None:
                st, mcu_ms, latched, obs = resp
                rows.append((t, obs[OBS_PEND]))
                if latched:
                    print("\nfirmware latched a fault; stopping")
                    break
            k += 1
            deadline = t0 + k * period
            while time.perf_counter() < deadline:
                time.sleep(max(0.0, min(0.002, deadline - time.perf_counter())))
            if len(rows) % 100 == 0:
                print(f"\r t={t:5.1f}s  pendulum {rows[-1][1]:7.1f} deg", end="", flush=True)
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        for cmd in (CMD_SET_ACCEL, CMD_HARD_STOP):
            try:
                ctrl.step(cmd, [0.0])
            except Exception:
                pass
        ctrl.close()

    if len(rows) < 10:
        raise SystemExit(f"too little data ({len(rows)} samples)")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv = ROOT / "data" / f"encoder_log_{stamp}_freeswing.csv"
    arr = np.array(rows)
    with open(csv, "w", newline="") as f:
        f.write("host_elapsed_s,pendulum_angle_deg\n")
        for t, p in arr:
            f.write(f"{t:.4f},{p:.3f}\n")
    print(f"\n{len(rows)} samples -> {csv}")


if __name__ == "__main__":
    main()
