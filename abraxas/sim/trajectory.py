"""Analytic ground-truth trajectories (MATH.md §4).

A trajectory is built jointly from path primitives (lines, clothoids, arcs) parameterised by horizontal arc
length ``s`` and speed phases in time.  Every quantity (position, velocity, acceleration, attitude and body
rate) is a closed-form function of time, so the simulator is an exact oracle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import fresnel

from abraxas.frames import dcm_from_hpr, dcm_to_quat, vee

_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def _gl_integrate(fun, u: np.ndarray) -> np.ndarray:
    """Integrate ``fun(x)`` on [0, u] for a vector of upper limits (64-point Gauss-Legendre)."""
    u = np.asarray(u, dtype=float)
    x = 0.5 * u[..., None] * (_GL_X + 1.0)
    return np.sum(_GL_W * fun(x), axis=-1) * 0.5 * u


# --------------------------------------------------------------------------- horizontal path


class HorizontalPath:
    """Chain of segments with continuous heading and curvature (``kappa > 0`` turns right).

    Segment kinds: ``"linear"`` (lines, arcs and clothoids; curvature linear in s, evaluated with Fresnel
    integrals) and ``"cosine"`` (curvature ``k0 + dk (1 - cos(pi u / L)) / 2``, a transition spiral with a
    continuous curvature rate, evaluated with 64-point Gauss-Legendre quadrature).
    """

    def __init__(self, psi0: float = 0.0, e0: float = 0.0, n0: float = 0.0):
        self._L: list[float] = []
        self._k0: list[float] = []
        self._k1: list[float] = []
        self._kind: list[int] = []
        self._psi0 = float(psi0)
        self._e0, self._n0 = float(e0), float(n0)
        self._frozen = False

    def add(self, L: float, k0: float, k1: float | None = None, kind: str = "linear") -> None:
        if self._frozen:
            raise RuntimeError("path already finalised")
        if L <= 0:
            raise ValueError("segment length must be positive")
        if kind not in ("linear", "cosine"):
            raise ValueError(f"unknown segment kind {kind!r}")
        k1 = k0 if k1 is None else k1
        if self._k1 and abs(self._k1[-1] - k0) > 1e-12:
            raise ValueError("curvature discontinuity between segments")
        self._L.append(float(L))
        self._k0.append(float(k0))
        self._k1.append(float(k1))
        self._kind.append(0 if kind == "linear" else 1)

    def finalize(self) -> None:
        L = np.array(self._L)
        self.L = L
        self.k0 = np.array(self._k0)
        self.dk = np.array(self._k1) - self.k0
        self.c = self.dk / L
        self.kind = np.array(self._kind)
        self.s0 = np.concatenate([[0.0], np.cumsum(L)])
        self.length = float(self.s0[-1])
        K = len(L)
        self.psi_start = np.zeros(K)
        self.e_start = np.zeros(K)
        self.n_start = np.zeros(K)
        psi, e, n = self._psi0, self._e0, self._n0
        for i in range(K):
            self.psi_start[i], self.e_start[i], self.n_start[i] = psi, e, n
            idx, u = np.array([i]), np.array([L[i]])
            de, dn = self._seg_offset(idx, u)
            psi = float(self._heading_local(idx, u)[0])
            e, n = e + de[0], n + dn[0]
        self._frozen = True

    def _heading_local(self, idx, u):
        L, k0, dk, c = self.L[idx], self.k0[idx], self.dk[idx], self.c[idx]
        lin = self.psi_start[idx] + k0 * u + 0.5 * c * u * u
        cos = self.psi_start[idx] + k0 * u + 0.5 * dk * (u - L / np.pi * np.sin(np.pi * u / L))
        return np.where(self.kind[idx] == 0, lin, cos)

    def _seg_offset(self, idx: np.ndarray, u: np.ndarray):
        """Displacement (dE, dN) from the start of segment ``idx`` after local arc length ``u``."""
        psi0 = self.psi_start[idx]
        k0, c, kind = self.k0[idx], self.c[idx], self.kind[idx]
        de = np.zeros_like(u)
        dn = np.zeros_like(u)
        lin = kind == 0
        line = lin & (np.abs(c) < 1e-15) & (np.abs(k0) < 1e-15)
        arc = lin & (np.abs(c) < 1e-15) & ~line
        clo = lin & (np.abs(c) >= 1e-6)
        quad = ~(line | arc | clo)
        if np.any(line):
            de[line] = u[line] * np.sin(psi0[line])
            dn[line] = u[line] * np.cos(psi0[line])
        if np.any(arc):
            k = k0[arc]
            p1 = psi0[arc] + k * u[arc]
            de[arc] = (np.cos(psi0[arc]) - np.cos(p1)) / k
            dn[arc] = (np.sin(p1) - np.sin(psi0[arc])) / k
        if np.any(clo):
            cc, kk, p0, uu = c[clo], k0[clo], psi0[clo], u[clo]
            A = p0 - kk * kk / (2 * cc)
            sg = np.sign(cc)
            scale = np.sqrt(np.pi / np.abs(cc))
            S0, C0 = fresnel((kk / cc) / scale)
            S1, C1 = fresnel((uu + kk / cc) / scale)
            dC, dS = C1 - C0, S1 - S0
            de[clo] = scale * (np.sin(A) * dC + sg * np.cos(A) * dS)
            dn[clo] = scale * (np.cos(A) * dC - sg * np.sin(A) * dS)
        if np.any(quad):
            de[quad], dn[quad] = self._quad_offset(idx[quad], u[quad])
        return de, dn

    def _quad_offset(self, idx, u):
        p0 = self.psi_start[idx][:, None]
        k0, dk, c, L = (self.k0[idx][:, None], self.dk[idx][:, None], self.c[idx][:, None],
                        self.L[idx][:, None])
        cosk = (self.kind[idx] == 1)[:, None]

        def psi(x):
            return np.where(cosk, p0 + k0 * x + 0.5 * dk * (x - L / np.pi * np.sin(np.pi * x / L)),
                            p0 + k0 * x + 0.5 * c * x * x)

        return _gl_integrate(lambda x: np.sin(psi(x)), u), _gl_integrate(lambda x: np.cos(psi(x)), u)

    def _locate(self, s):
        s = np.clip(np.asarray(s, dtype=float), 0.0, self.length)
        idx = np.clip(np.searchsorted(self.s0, s, side="right") - 1, 0, len(self.L) - 1)
        return idx, s - self.s0[idx]

    def heading(self, s):
        idx, u = self._locate(s)
        return self._heading_local(idx, u)

    def curvature(self, s):
        idx, u = self._locate(s)
        L = self.L[idx]
        cos = self.k0[idx] + self.dk[idx] * 0.5 * (1 - np.cos(np.pi * u / L))
        return np.where(self.kind[idx] == 0, self.k0[idx] + self.c[idx] * u, cos)

    def curvature_rate(self, s):
        idx, u = self._locate(s)
        L = self.L[idx]
        cos = self.dk[idx] * 0.5 * np.pi / L * np.sin(np.pi * u / L)
        return np.where(self.kind[idx] == 0, self.c[idx], cos)

    def pos(self, s):
        idx, u = self._locate(s)
        de, dn = self._seg_offset(idx, u)
        return np.stack([self.e_start[idx] + de, self.n_start[idx] + dn], axis=-1)

    def pos_quadrature(self, s):
        """Reference implementation by Gauss-Legendre quadrature for every segment (tests only)."""
        idx, u = self._locate(s)
        de, dn = self._quad_offset(idx, u)
        return np.stack([self.e_start[idx] + de, self.n_start[idx] + dn], axis=-1)


# --------------------------------------------------------------------------- vertical profile


class VerticalProfile:
    """Piecewise-constant grade joined by raised-cosine transitions (C1 grade)."""

    def __init__(self, u0: float = 0.0):
        self.u0 = float(u0)
        self.knots: list[tuple[float, float, float]] = []  # (s_start, transition_len, new_grade)

    def set_grade(self, s: float, grade: float, transition: float = 30.0) -> None:
        if self.knots and s < self.knots[-1][0] + self.knots[-1][1]:
            raise ValueError("grade knots overlap")
        self.knots.append((float(s), float(transition), float(grade)))

    def _arrays(self):
        if not hasattr(self, "_cache"):
            g_prev = 0.0
            u = self.u0
            s_prev_end = 0.0
            rows = []
            for s, Lt, g in self.knots:
                u += g_prev * (s - s_prev_end)
                rows.append((s, Lt, g_prev, g, u))
                u += g_prev * Lt + (g - g_prev) * 0.5 * Lt
                s_prev_end = s + Lt
                g_prev = g
            self._cache = rows
        return self._cache

    def eval(self, s):
        """Return (U, grade, dgrade/ds)."""
        s = np.asarray(s, dtype=float)
        U = self.u0 + np.zeros_like(s)
        g = np.zeros_like(s)
        dg = np.zeros_like(s)
        rows = self._arrays()
        g_prev, u_end, s_end = 0.0, self.u0, 0.0
        for s0, Lt, ga, gb, u0 in rows:
            before = s < s0
            # before this knot: constant previous grade (handled when the loop advances)
            m_const = (s >= s_end) & before
            U = np.where(m_const, u_end + g_prev * (s - s_end), U)
            g = np.where(m_const, g_prev, g)
            x = np.clip(s - s0, 0.0, Lt)
            m_tr = (s >= s0) & (s < s0 + Lt)
            d = gb - ga
            U = np.where(m_tr, u0 + ga * x + d * 0.5 * (x - Lt / np.pi * np.sin(np.pi * x / Lt)), U)
            g = np.where(m_tr, ga + d * 0.5 * (1 - np.cos(np.pi * x / Lt)), g)
            dg = np.where(m_tr, d * 0.5 * np.pi / Lt * np.sin(np.pi * x / Lt), dg)
            g_prev, u_end, s_end = gb, u0 + ga * Lt + d * 0.5 * Lt, s0 + Lt
        m_const = s >= s_end
        U = np.where(m_const, u_end + g_prev * (s - s_end), U)
        g = np.where(m_const, g_prev, g)
        return U, g, dg


# --------------------------------------------------------------------------- speed profile


class SpeedProfile:
    """Phases with raised-cosine acceleration: ``sdd = dv/T (1 - cos(2 pi tau / T))``."""

    def __init__(self, v0: float = 0.0):
        self.t0: list[float] = [0.0]
        self.T: list[float] = []
        self.v0: list[float] = []
        self.v1: list[float] = []
        self.s_start: list[float] = [0.0]
        self.v_end = float(v0)

    def add(self, T: float, v1: float) -> float:
        """Append a phase of duration T ending at speed v1; returns the distance covered."""
        if T <= 0:
            raise ValueError("phase duration must be positive")
        v0 = self.v_end
        dist = 0.5 * (v0 + v1) * T
        self.T.append(float(T))
        self.v0.append(v0)
        self.v1.append(float(v1))
        self.t0.append(self.t0[-1] + T)
        self.s_start.append(self.s_start[-1] + dist)
        self.v_end = float(v1)
        return dist

    @property
    def duration(self) -> float:
        return self.t0[-1]

    def finalize(self) -> None:
        self._t0 = np.array(self.t0)
        self._T = np.array(self.T)
        self._v0 = np.array(self.v0)
        self._dv = np.array(self.v1) - self._v0
        self._s0 = np.array(self.s_start)

    def eval(self, t):
        """Return (s, sdot, sddot, jerk) at times t (clamped to the profile)."""
        t = np.clip(np.asarray(t, dtype=float), 0.0, self.duration)
        i = np.clip(np.searchsorted(self._t0, t, side="right") - 1, 0, len(self._T) - 1)
        tau = t - self._t0[i]
        T, v0, dv = self._T[i], self._v0[i], self._dv[i]
        w = 2 * np.pi / T
        s = self._s0[i] + v0 * tau + dv / T * (0.5 * tau * tau + (np.cos(w * tau) - 1.0) / (w * w))
        sd = v0 + dv / T * (tau - np.sin(w * tau) / w)
        sdd = dv / T * (1.0 - np.cos(w * tau))
        jerk = dv / T * w * np.sin(w * tau)
        return s, sd, sdd, jerk


# --------------------------------------------------------------------------- trajectory


@dataclass
class TruthState:
    t: np.ndarray
    p: np.ndarray          # (N,3) ENU position
    v: np.ndarray          # (N,3) ENU velocity
    a: np.ndarray          # (N,3) ENU acceleration
    C_bn: np.ndarray       # (N,3,3) body->nav
    q_bn: np.ndarray       # (N,4)
    omega_b: np.ndarray    # (N,3) body angular rate
    heading: np.ndarray    # body heading [rad], from North clockwise
    pitch: np.ndarray
    s: np.ndarray          # horizontal arc length
    speed: np.ndarray      # path speed sdot (horizontal)
    v_fwd: np.ndarray      # forward body velocity component
    a_lat: np.ndarray      # signed lateral acceleration (right positive)
    accel_long: np.ndarray


class Trajectory:
    def __init__(self, path: HorizontalPath, speed: SpeedProfile, vertical: VerticalProfile,
                 sideslip_gain: float = 0.002):
        path.finalize()
        speed.finalize()
        if speed.s_start[-1] > path.length + 1e-6:
            raise ValueError("speed profile runs past the end of the path")
        self.path, self.speed, self.vertical = path, speed, vertical
        self.k_beta = float(sideslip_gain)
        self.duration = speed.duration

    def truth(self, t) -> TruthState:
        t = np.atleast_1d(np.asarray(t, dtype=float))
        s, sd, sdd, jerk = self.speed.eval(t)
        psi = self.path.heading(s)
        kap = self.path.curvature(s)
        kap_s = self.path.curvature_rate(s)
        en = self.path.pos(s)
        U, gam, dgam = self.vertical.eval(s)
        sp, cp = np.sin(psi), np.cos(psi)
        dirv = np.stack([sp, cp, gam], axis=-1)
        p = np.concatenate([en, U[:, None]], axis=-1)
        v = sd[:, None] * dirv
        a = sdd[:, None] * dirv + (sd * sd)[:, None] * np.stack([kap * cp, -kap * sp, dgam], axis=-1)
        a_lat = sd * sd * kap
        beta = self.k_beta * a_lat
        beta_dot = self.k_beta * (2 * sd * sdd * kap + sd**3 * kap_s)
        psi_b = psi + beta
        theta = np.arctan(gam)
        psi_dot = kap * sd + beta_dot
        theta_dot = dgam * sd / (1.0 + gam * gam)
        C = dcm_from_hpr(psi_b, theta, 0.0)
        dC = _dC_dpsi(psi_b, theta) * psi_dot[:, None, None] + _dC_dtheta(psi_b, theta) * theta_dot[:, None, None]
        omega = vee(np.einsum("nji,njk->nik", C, dC))
        v_fwd = np.einsum("ni,ni->n", C[:, :, 0], v)
        return TruthState(t=t, p=p, v=v, a=a, C_bn=C, q_bn=dcm_to_quat(C), omega_b=omega, heading=psi_b,
                          pitch=theta, s=s, speed=sd, v_fwd=v_fwd, a_lat=a_lat, accel_long=sdd)


def _dC_dpsi(psi, th):
    sp, cp, st, ct = np.sin(psi), np.cos(psi), np.sin(th), np.cos(th)
    z = np.zeros_like(psi)
    dt = np.stack([cp * ct, -sp * ct, z], axis=-1)
    dr = np.stack([-sp, -cp, z], axis=-1)
    dd = np.stack([st * cp, -st * sp, z], axis=-1)
    return np.stack([dt, dr, dd], axis=-1)


def _dC_dtheta(psi, th):
    sp, cp, st, ct = np.sin(psi), np.cos(psi), np.sin(th), np.cos(th)
    z = np.zeros_like(psi)
    dt = np.stack([-sp * st, -cp * st, ct], axis=-1)
    dr = np.stack([z, z, z], axis=-1)
    dd = np.stack([ct * sp, ct * cp, st], axis=-1)
    return np.stack([dt, dr, dd], axis=-1)


# --------------------------------------------------------------------------- builder


class RouteBuilder:
    """Builds path, speed and vertical profiles in lockstep so curves are always driven at safe speed."""

    def __init__(self, psi0: float = 0.0, v0: float = 0.0, a_lat_max: float = 3.0, a_long_max: float = 3.0):
        self.path = HorizontalPath(psi0)
        self.speed = SpeedProfile(v0)
        self.vertical = VerticalProfile()
        self.s = 0.0
        self.a_lat_max, self.a_long_max = a_lat_max, a_long_max
        self.tags: list[tuple[float, float, str]] = []
        self._open: dict[str, float] = {}
        self.stops: list[tuple[float, float]] = []
        self.transition = "cosine"

    @property
    def t(self) -> float:
        return self.speed.duration

    @property
    def v(self) -> float:
        return self.speed.v_end

    def _line(self, L: float) -> None:
        if L > 1e-9:
            self.path.add(L, 0.0, 0.0)
            self.s += L

    def cruise(self, L: float) -> None:
        if self.v <= 0:
            raise ValueError("cannot cruise at zero speed; use stop()")
        self.speed.add(L / self.v, self.v)
        self._line(L)

    def change(self, v1: float, T: float | None = None) -> None:
        dv = v1 - self.v
        if abs(dv) < 1e-12:
            return
        T_min = 2 * abs(dv) / self.a_long_max
        T = max(T_min, T if T is not None else T_min * 1.6)
        if 2 * abs(dv) / T > self.a_long_max + 1e-9:
            raise ValueError("longitudinal acceleration limit exceeded")
        self._line(self.speed.add(T, v1))

    def stop(self, T: float) -> None:
        if self.v != 0.0:
            raise ValueError("vehicle must be at rest to dwell")
        t0 = self.t
        self.speed.add(T, 0.0)
        self.stops.append((t0, t0 + T))

    def turn(self, angle: float, R: float, L_clothoid: float | None = None) -> None:
        """Clothoid-arc-clothoid turn by ``angle`` (rad, right positive) at the current speed."""
        v = self.v
        if v <= 0:
            raise ValueError("cannot turn at zero speed")
        if v * v / R > self.a_lat_max + 1e-9:
            raise ValueError(f"lateral acceleration limit exceeded: v^2/R = {v * v / R:.2f} m/s^2")
        sgn = 1.0 if angle >= 0 else -1.0
        k = sgn / R
        total = R * abs(angle)
        Lc = min(L_clothoid if L_clothoid is not None else max(8.0, 1.2 * v), 0.5 * total)
        L_arc = total - Lc  # two transitions contribute Lc/R of heading in total
        self.path.add(Lc, 0.0, k, kind=self.transition)
        if L_arc > 1e-6:
            self.path.add(L_arc, k, k)
        self.path.add(Lc, k, 0.0, kind=self.transition)
        L = 2 * Lc + max(L_arc, 0.0)
        self.speed.add(L / v, v)
        self.s += L

    def grade(self, g: float, transition: float = 30.0) -> None:
        self.vertical.set_grade(self.s, g, transition)

    def tag_start(self, name: str) -> None:
        self._open[name] = self.s

    def tag_end(self, name: str) -> None:
        self.tags.append((self._open.pop(name), self.s, name))

    def build(self, sideslip_gain: float = 0.002, tail_m: float = 50.0) -> Trajectory:
        self._line(tail_m)  # path margin beyond the last speed phase
        return Trajectory(self.path, self.speed, self.vertical, sideslip_gain)
