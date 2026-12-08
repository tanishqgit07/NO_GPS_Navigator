"""Strictly causal multi-scale IMU features for the speed model (MATH.md §10).

Every feature row is computed from samples at or before the latest pushed sample, and only from those. The
streaming ``FeatureExtractor`` is the single implementation. ``extract_batch`` drives it over a recorded
stream, so training rows and live rows come from the same code (ML-04).

Groups:
* invariant (any mount): statistics of |f| and |w|, jerk of |f|, spectrum of the detrended |f|
* body (only with a usable mount, otherwise NaN): mean longitudinal/lateral specific force, yaw rate, vertical std
* context (causal navigator state): time since GNSS loss, last accepted GNSS speed, standstill flag
* dt_jitter: the timestamp jitter of the 2 s window [ms]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURE_VERSION = "2"
FS_NOMINAL = 100.0
WINDOWS_S = (0.5, 1.0, 2.0)
SPECTRAL_WINDOWS_S = (1.0, 2.0)
BANDS_HZ = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, 35.0), (35.0, 50.0))
PEAK_WINDOW_S = 2.0
PEAK_BANDS_HZ = ((2.0, 10.0), (10.0, 25.0), (25.0, 50.0))
BODY_WINDOW_S = 1.0
T_SINCE_LOSS_CAP_S = 600.0
UNIFORM_TOL_S = 1e-6  # timestamps within this of the nominal grid are used without resampling


def _wname(w: float) -> str:
    return f"{int(round(w * 1000))}ms"


def _names() -> tuple[str, ...]:
    out: list[str] = []
    for w in WINDOWS_S:
        s = _wname(w)
        for sig in ("fn", "wn"):
            out += [f"{sig}_{st}_{s}" for st in ("mean", "std", "min", "max", "range")]
        out += [f"jerk_std_{s}", f"jerk_rms_{s}"]
    for w in SPECTRAL_WINDOWS_S:
        s = _wname(w)
        out += [f"band_{int(lo)}_{int(hi)}_{s}" for lo, hi in BANDS_HZ]
        out += [f"fdom_{s}", f"fcent_{s}"]
    for lo, hi in PEAK_BANDS_HZ:
        out += [f"pk_f_{int(lo)}_{int(hi)}", f"pk_r_{int(lo)}_{int(hi)}"]
    out += ["fbx_mean", "fby_mean", "wbz_mean", "fbz_std", "mount_ok"]
    out += ["t_since_gnss_loss_s", "last_gnss_speed_mps", "zupt_active", "dt_jitter_ms"]
    return tuple(out)


FEATURE_NAMES: tuple[str, ...] = _names()
N_FEATURES = len(FEATURE_NAMES)
BODY_FEATURES = ("fbx_mean", "fby_mean", "wbz_mean", "fbz_std")
IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}


@dataclass(frozen=True)
class Context:
    """Causal navigator state at the feature time."""

    t_since_gnss_loss_s: float = T_SINCE_LOSS_CAP_S
    last_gnss_speed_mps: float = np.nan
    zupt_active: bool = False
    C_db: np.ndarray | None = None  # device -> body mount, None when unusable
    mount_ok: bool = False


class _Spectrum:
    """Precomputed Hann window, detrend projector and band masks for an N-point window."""

    def __init__(self, n: int, fs: float):
        self.n = n
        self.win = np.hanning(n)
        k = np.arange(n, dtype=float)
        A = np.column_stack([np.ones(n), k - k.mean()])
        self.detrend = np.eye(n) - A @ np.linalg.solve(A.T @ A, A.T)  # least-squares line removal
        self.freqs = np.fft.rfftfreq(n, 1.0 / fs)
        nyq = fs / 2.0
        self.masks = []
        for lo, hi in BANDS_HZ:
            m = (self.freqs >= lo) & (self.freqs < hi)
            if hi >= nyq:
                m |= self.freqs >= lo
            m[0] = False  # the DC bin carries no vibration information after detrending
            self.masks.append(m)

        self.peak_idx = []
        for lo, hi in PEAK_BANDS_HZ:
            m = (self.freqs >= lo) & (self.freqs < hi) if hi < nyq else (self.freqs >= lo)
            self.peak_idx.append(np.flatnonzero(m))

    def power(self, x: np.ndarray) -> np.ndarray:
        X = np.fft.rfft(self.detrend @ x * self.win)
        P = (X.real ** 2 + X.imag ** 2) / self.n
        P[0] = 0.0
        return P

    def __call__(self, x: np.ndarray, P: np.ndarray | None = None) -> np.ndarray:
        P = self.power(x) if P is None else P
        out = [float(P[m].sum()) for m in self.masks]
        tot = float(P.sum())
        if tot <= 1e-20:
            return np.array(out + [0.0, 0.0])
        out += [float(self.freqs[int(np.argmax(P))]), float((self.freqs * P).sum() / tot)]
        return np.array(out)

    def peaks(self, P: np.ndarray) -> list[float]:
        """Per sub-band: log-parabola-interpolated peak frequency and peak-to-median power ratio."""
        out: list[float] = []
        df = self.freqs[1] - self.freqs[0]
        for idx in self.peak_idx:
            Pb = P[idx]
            med = float(np.median(Pb))
            j = int(np.argmax(Pb))
            if Pb[j] <= 1e-20:
                out += [0.0, 0.0]
                continue
            i = int(idx[j])
            d = 0.0
            if 0 < i < len(P) - 1 and P[i - 1] > 0 and P[i + 1] > 0:
                a, b, c = np.log(P[i - 1]), np.log(P[i]), np.log(P[i + 1])
                den = a - 2 * b + c
                d = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if den < 0 else 0.0
            out += [float(self.freqs[i] + d * df), float(Pb[j] / med) if med > 1e-20 else 0.0]
        return out


def _stats(x: np.ndarray) -> list[float]:
    lo, hi = float(x.min()), float(x.max())
    return [float(x.mean()), float(x.std()), lo, hi, hi - lo]


class FeatureExtractor:
    """Ring-buffered streaming extractor. ``push`` samples, then ``compute`` the row ending at the latest one."""

    def __init__(self, fs: float = FS_NOMINAL):
        self.fs = fs
        self.n_long = int(round(max(WINDOWS_S) * fs))
        self.cap = self.n_long + 1  # one extra sample: the jerk of the first window sample needs its predecessor
        self._t = np.zeros(self.cap)
        self._f = np.zeros((self.cap, 3))
        self._w = np.zeros((self.cap, 3))
        self._n = 0  # samples pushed in total
        self._t_first = np.nan
        self._spec = {w: _Spectrum(int(round(w * fs)), fs) for w in SPECTRAL_WINDOWS_S}

    @property
    def n_pushed(self) -> int:
        return self._n

    @property
    def t_last(self) -> float:
        return float(self._t[(self._n - 1) % self.cap]) if self._n else np.nan

    def push(self, t: np.ndarray, f: np.ndarray, w: np.ndarray) -> None:
        t = np.atleast_1d(np.asarray(t, dtype=float))
        f = np.atleast_2d(np.asarray(f, dtype=float))
        w = np.atleast_2d(np.asarray(w, dtype=float))
        if self._n == 0 and len(t):
            self._t_first = float(t[0])
        if len(t) > self.cap:  # only the newest cap samples can ever be read again
            self._n += len(t) - self.cap
            t, f, w = t[-self.cap:], f[-self.cap:], w[-self.cap:]
        idx = (self._n + np.arange(len(t))) % self.cap
        self._t[idx], self._f[idx], self._w[idx] = t, f, w
        self._n += len(t)

    @property
    def ready(self) -> bool:
        """At least ``max(WINDOWS_S)`` seconds of history (and a full long window) behind the latest sample."""
        return self._n >= self.cap and self.t_last - self._t_first >= max(WINDOWS_S) - 1e-9

    def _window(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The last ``cap`` samples in time order."""
        idx = (self._n - self.cap + np.arange(self.cap)) % self.cap
        return self._t[idx], self._f[idx], self._w[idx]

    def _uniform(self, t: np.ndarray, f: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Samples on the nominal grid ending at t[-1] (linear interpolation only if the timestamps jitter)."""
        dts = np.diff(t)
        jitter_ms = float(dts.std() * 1e3)
        grid = t[-1] - (self.cap - 1 - np.arange(self.cap)) / self.fs
        if np.max(np.abs(t - grid)) <= UNIFORM_TOL_S:
            return f, w, jitter_ms
        fi = np.column_stack([np.interp(grid, t, f[:, i]) for i in range(3)])
        wi = np.column_stack([np.interp(grid, t, w[:, i]) for i in range(3)])
        return fi, wi, jitter_ms

    def compute(self, ctx: Context | None = None) -> np.ndarray:
        if not self.ready:
            raise RuntimeError("feature window not full yet")
        ctx = ctx or Context()
        t, f, w = self._window()
        f, w, jitter_ms = self._uniform(t, f, w)
        fn = np.sqrt((f * f).sum(axis=1))
        wn = np.sqrt((w * w).sum(axis=1))
        jerk = np.diff(fn) * self.fs
        row: list[float] = []
        for ws in WINDOWS_S:
            m = int(round(ws * self.fs))
            row += _stats(fn[-m:]) + _stats(wn[-m:])
            j = jerk[-m:]
            row += [float(j.std()), float(np.sqrt((j * j).mean()))]
        powers = {}
        for ws in SPECTRAL_WINDOWS_S:
            sp = self._spec[ws]
            powers[ws] = sp.power(fn[-sp.n:])
            row += list(sp(fn[-sp.n:], powers[ws]))
        row += self._spec[PEAK_WINDOW_S].peaks(powers[PEAK_WINDOW_S])
        mb = int(round(BODY_WINDOW_S * self.fs))
        if ctx.mount_ok and ctx.C_db is not None:
            fb = f[-mb:] @ ctx.C_db.T
            wb = w[-mb:] @ ctx.C_db.T
            row += [float(fb[:, 0].mean()), float(fb[:, 1].mean()), float(wb[:, 2].mean()), float(fb[:, 2].std()),
                    1.0]
        else:
            row += [np.nan] * len(BODY_FEATURES) + [0.0]
        row += [float(np.clip(ctx.t_since_gnss_loss_s, 0.0, T_SINCE_LOSS_CAP_S)), float(ctx.last_gnss_speed_mps),
                float(bool(ctx.zupt_active)), jitter_ms]
        return np.asarray(row, dtype=float)


def extract_batch(t: np.ndarray, f: np.ndarray, w: np.ndarray, stride: int = 10,
                  contexts=None, fs: float = FS_NOMINAL, chunk: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Rows at samples k = stride, 2 stride, ... once the window is full.

    ``contexts``: None, or a callable ``k -> Context``. ``chunk`` is the push size (default ``stride``); the result
    does not depend on it.  Returns (sample indices, X).
    """
    fx = FeatureExtractor(fs)
    chunk = chunk or stride
    ks, rows = [], []
    pos = 0
    n = len(t)
    for k in range(stride, n, stride):  # the navigator's 10 Hz ticks
        while pos <= k:
            hi = min(pos + chunk, k + 1)
            fx.push(t[pos:hi], f[pos:hi], w[pos:hi])
            pos = hi
        if fx.ready:
            ks.append(k)
            rows.append(fx.compute(contexts(k) if contexts else None))
    X = np.array(rows).reshape(-1, N_FEATURES)
    return np.array(ks, dtype=int), X
