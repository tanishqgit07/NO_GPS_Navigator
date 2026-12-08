"""Physics round-trip: integrate the continuous ideal IMU and compare to the analytic truth (P-06a)."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from abraxas.frames import G_N, quat_angle, quat_mul, quat_normalize, quat_to_dcm
from abraxas.sim.sensor_model import IdealImu
from abraxas.sim.trajectory import Trajectory


def breakpoints(traj: Trajectory, t0: float, t1: float) -> np.ndarray:
    """Times in (t0, t1) where a speed phase or a path/grade segment begins (higher derivatives jump)."""
    sp = traj.speed
    bps = list(sp._t0)
    s_knots = list(traj.path.s0) + [k[0] for k in traj.vertical.knots] + [k[0] + k[1] for k in traj.vertical.knots]
    for sk in s_knots:
        lo, hi = 0.0, traj.duration
        if traj.speed.eval(hi)[0] < sk:
            continue
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if traj.speed.eval(mid)[0] < sk:
                lo = mid
            else:
                hi = mid
        bps.append(hi)
    b = np.array(sorted(set(bps)))
    return b[(b > t0) & (b < t1)]


def roundtrip(traj: Trajectory, C_db: np.ndarray, t0: float, t1: float, rtol: float = 1e-12,
              atol: float = 1e-12, error_scale: dict | None = None) -> dict:
    """Integrate ``[p, v, q]`` from the ideal device IMU (rotated back with the true mount).

    ``error_scale`` lets tests inject deliberate frame bugs: {"gravity": -1} or {"transpose": True}.
    """
    error_scale = error_scale or {}
    imu = IdealImu(traj, C_db)
    C_use = C_db.T if error_scale.get("transpose") else C_db
    g = G_N * error_scale.get("gravity", 1.0)

    def rhs(t, y):
        fd, wd = imu.at(np.array([t]))
        fb, wb = C_use @ fd[0], C_use @ wd[0]
        q = y[6:10]
        return np.r_[y[3:6], quat_to_dcm(q) @ fb + g, 0.5 * quat_mul(q, np.r_[0.0, wb])]

    x0 = traj.truth(np.array([t0]))
    y = np.r_[x0.p[0], x0.v[0], x0.q_bn[0]]
    edges = np.r_[t0, breakpoints(traj, t0, t1), t1]
    t_eval_all = np.arange(t0, t1 + 1e-9, 1.0)
    ts, ys = [t0], [y.copy()]
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        te = t_eval_all[(t_eval_all > a) & (t_eval_all <= b)]
        te = np.unique(np.r_[te, b])
        sol = solve_ivp(rhs, (a, b), y, method="DOP853", rtol=rtol, atol=atol, t_eval=te)
        if not sol.success:
            raise RuntimeError(sol.message)
        y = sol.y[:, -1]
        ts += list(sol.t)
        ys += list(sol.y.T)
    ts, ys = np.array(ts), np.array(ys)
    keep = np.isin(ts, t_eval_all)
    ts, ys = ts[keep], ys[keep]
    xt = traj.truth(ts)
    return {
        "t": ts,
        "pos_err_max_m": float(np.max(np.linalg.norm(ys[:, :3] - xt.p, axis=1))),
        "vel_err_max_mps": float(np.max(np.linalg.norm(ys[:, 3:6] - xt.v, axis=1))),
        "att_err_max_rad": float(np.max(quat_angle(quat_normalize(ys[:, 6:]), xt.q_bn))),
        "quat_norm_drift": float(np.max(np.abs(np.linalg.norm(ys[:, 6:], axis=1) - 1.0))),
        "n_segments": len(edges) - 1,
    }
