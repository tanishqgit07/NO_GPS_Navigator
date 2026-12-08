"""Shared helpers for navigation tests (noise-free truth-driven IMU, state construction)."""

import numpy as np

from abraxas.frames import C_D2B_NOMINAL, dcm_to_quat
from abraxas.nav.ins import NominalState
from abraxas.sim.road_network import build_route
from abraxas.sim.sensor_model import ideal_body


def ideal_device_stream(scenario="urban_canyon", seed=0, t0=None, T=60.0, dt=0.01, C_db=C_D2B_NOMINAL):
    r = build_route(scenario, seed)
    t0 = r.feature[0] - 20.0 if t0 is None else t0
    t = t0 + np.arange(0, T + 1e-9, dt)
    x = r.trajectory.truth(t)
    f_b, w_b = ideal_body(x)
    f_d, w_d = f_b @ C_db, w_b @ C_db
    C_dn = x.C_bn @ C_db
    return r, t, x, f_d, w_d, C_dn


def state_from_truth(x, k, C_dn):
    return NominalState(x.p[k].copy(), x.v[k].copy(), dcm_to_quat(C_dn[k]), np.zeros(3), np.zeros(3), float(x.t[k]))
