"""Step 1 deliverable: short-horizon (0.1 s, 0.25 s) prediction-error check.

Slides every point of a measured free-swing trace forward with the identified
model for 0.1 s and 0.25 s, and reports the RMS error against the measurement
at that same horizon -- the comparison asked for in the mini-project brief,
as opposed to pendulum_model_id.py's peak-to-peak amplitude/phase check.

    python step1_horizon_validation.py --glob "data/encoder_log_20261204_161139_freeswing.csv"
"""
import argparse
import glob as globmod

import numpy as np

from pendulum_model_id import load_log, simulate

HORIZONS = (0.1, 0.25)


def horizon_errors(t, theta, wn, sigma, coulomb_dps, horizon, stride=5):
    coulomb_rad = np.deg2rad(coulomb_dps)
    errs = []
    for i in range(0, len(t) - 1, stride):
        th0, t0 = theta[i], t[i]
        j = np.searchsorted(t, t0 + horizon)
        if j >= len(t):
            break
        _, y = simulate(th0, wn, sigma, coulomb_rad, horizon, dt=2e-4)
        pred = y[-1]
        errs.append(np.rad2deg(pred - theta[j]))
    return np.array(errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="data/encoder_log_20261204_161139_freeswing.csv")
    ap.add_argument("--wn", type=float, default=7.518)
    ap.add_argument("--zeta", type=float, default=0.0154)
    ap.add_argument("--coulomb-dps", type=float, default=1.665)
    args = ap.parse_args()
    sigma = args.zeta * args.wn

    print(f"model: wn={args.wn:.3f} rad/s  zeta={args.zeta:.4f}  Fc={args.coulomb_dps:.2f} deg/s\n")
    for path in sorted(globmod.glob(args.glob)):
        t, theta = load_log(path)
        theta = theta - 0.5 * (theta.max() + theta.min())
        print(path)
        for h in HORIZONS:
            e = horizon_errors(t, theta, args.wn, sigma, args.coulomb_dps, h)
            if len(e) == 0:
                print(f"  {h:.2f} s: not enough data")
                continue
            print(f"  {h:.2f} s ahead: RMS {np.sqrt(np.mean(e ** 2)):.3f} deg, "
                  f"max {np.abs(e).max():.3f} deg  (n={len(e)})")


if __name__ == "__main__":
    main()
