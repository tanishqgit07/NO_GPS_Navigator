"""GNSS availability timelines: scenario-driven outages and controlled blackouts (MATH.md §5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from abraxas.config import OutageConfig


class GnssState(IntEnum):
    AVAILABLE = 0
    DEGRADED = 1
    REACQUIRING = 2
    DENIED = 3  # highest priority


DENIED_TAGS = {"tunnel", "underpass", "parking"}
DEGRADED_TAGS = {"urban_canyon", "forest"}


@dataclass
class Timeline:
    duration: float
    intervals: list[tuple[float, float, int]] = field(default_factory=list)  # non-AVAILABLE, sorted
    outage: tuple[float, float] | None = None  # the controlled/primary blackout window, if any

    def state_at(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        out = np.full(t.shape, int(GnssState.AVAILABLE))
        for t0, t1, s in self.intervals:
            out = np.where((t >= t0) & (t < t1), np.maximum(out, s), out)
        return out

    def inflation_at(self, t: np.ndarray, k: float, T: float) -> np.ndarray:
        """Accuracy inflation: k at the start of a REACQUIRING window decaying linearly to 1 over T."""
        t = np.asarray(t, dtype=float)
        f = np.ones_like(t)
        st = self.state_at(t)
        for t0, t1, s in self.intervals:
            if s == GnssState.REACQUIRING:
                m = (t >= t0) & (t < t1) & (st == GnssState.REACQUIRING)
                f = np.where(m, 1.0 + (k - 1.0) * np.clip(1.0 - (t - t0) / T, 0.0, 1.0), f)
        return f

    def denied_blocks(self) -> list[tuple[float, float]]:
        return [(a, b) for a, b, s in self.intervals if s == GnssState.DENIED]

    def check(self) -> None:
        last = -np.inf
        for t0, t1, _ in self.intervals:
            if not (t0 < t1 and t0 >= last - 1e-12):
                raise AssertionError("timeline intervals must be sorted and non-overlapping")
            last = t1


def _flatten(raw: list[tuple[float, float, int]], duration: float) -> list[tuple[float, float, int]]:
    """Sweep line with priority DENIED > REACQUIRING > DEGRADED > AVAILABLE."""
    raw = [(max(0.0, a), min(duration, b), s) for a, b, s in raw if b > a]
    if not raw:
        return []
    cuts = sorted({0.0, duration, *[a for a, _, _ in raw], *[b for _, b, _ in raw]})
    out: list[tuple[float, float, int]] = []
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        mid = 0.5 * (a + b)
        s = max((st for x, y, st in raw if x <= mid < y), default=0)
        if s == 0:
            continue
        if out and out[-1][2] == s and abs(out[-1][1] - a) < 1e-12:
            out[-1] = (out[-1][0], b, s)
        else:
            out.append((a, b, s))
    return out


def _add_reacquisition(denied: list[tuple[float, float]], rng: np.random.Generator, cfg: OutageConfig,
                       duration: float) -> list[tuple[float, float, int]]:
    raw = []
    for a, b in denied:
        delay = rng.uniform(*cfg.reacq_delay_s)
        raw.append((a, b + delay, int(GnssState.DENIED)))
        raw.append((b + delay, b + delay + cfg.reacq_decay_s, int(GnssState.REACQUIRING)))
    return raw


def _merge_denied(blocks: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for a, b in sorted(blocks):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def schedule_from_tags(tags: list[tuple[float, float, str]], duration: float, rng: np.random.Generator,
                       cfg: OutageConfig, dropout_rate: float = 0.03,
                       dropout_len: tuple[float, float] = (1.0, 5.0)) -> Timeline:
    """Natural availability: covered structures deny GNSS, canyons and forests degrade it."""
    denied = [(a, b) for a, b, n in tags if n in DENIED_TAGS]
    degraded = [(a, b) for a, b, n in tags if n in DEGRADED_TAGS]
    for a, b in degraded:
        k = rng.poisson(dropout_rate * (b - a))
        for _ in range(k):
            t0 = rng.uniform(a, b)
            denied.append((t0, t0 + rng.uniform(*dropout_len)))
    denied = _merge_denied(denied)
    raw = [(a, b, int(GnssState.DEGRADED)) for a, b in degraded]
    raw += _add_reacquisition(denied, rng, cfg, duration)
    tl = Timeline(duration, _flatten(raw, duration))
    if denied:
        longest = max(denied, key=lambda x: x[1] - x[0])
        tl.outage = longest
    return tl


TRAINING_LENGTHS_S = (30.0, 60.0, 90.0, 120.0)


def training_outages(tags: list[tuple[float, float, str]], duration: float, rng: np.random.Generator,
                     cfg: OutageConfig, dropout_rate: float = 0.03,
                     dropout_len: tuple[float, float] = (1.0, 5.0)) -> Timeline:
    """Natural availability plus back-to-back injected blackouts (ML training rows; MATH.md §10).

    After the warm-up, blackouts of 30-120 s alternate with 20-60 s of GNSS so the filter re-converges between
    them and the context features (time since loss, last GNSS speed) take every realistic value.
    """
    denied = [(a, b) for a, b, n in tags if n in DENIED_TAGS]
    degraded = [(a, b) for a, b, n in tags if n in DEGRADED_TAGS]
    for a, b in degraded:
        for _ in range(rng.poisson(dropout_rate * (b - a))):
            t0 = rng.uniform(a, b)
            denied.append((t0, t0 + rng.uniform(*dropout_len)))
    t = cfg.min_warmup_s
    while True:
        length = float(rng.choice(TRAINING_LENGTHS_S))
        t0 = t + float(rng.uniform(20.0, 60.0))
        if t0 + length > duration - 5.0:
            break
        denied.append((t0, t0 + length))
        t = t0 + length
    denied = _merge_denied(denied)
    raw = [(a, b, int(GnssState.DEGRADED)) for a, b in degraded]
    raw += _add_reacquisition(denied, rng, cfg, duration)
    tl = Timeline(duration, _flatten(raw, duration))
    if denied:
        tl.outage = max(denied, key=lambda x: x[1] - x[0])
    return tl


def controlled_outage(tags: list[tuple[float, float, str]], duration: float, start: float, length: float,
                      rng: np.random.Generator, cfg: OutageConfig) -> Timeline:
    """A blackout of exact ``length`` from ``start``; tagged degradation is kept outside it.

    Natural DENIED tags are not applied in this mode so the outage duration is exact (ablation grid).
    """
    if length <= 0 or start < 0:
        raise ValueError("invalid outage request")
    if start + length > duration - 5.0:
        raise ValueError(f"outage of {length} s at {start:.1f} s does not fit a {duration:.1f} s route")
    degraded = [(a, b) for a, b, n in tags if n in DEGRADED_TAGS]
    raw = [(a, b, int(GnssState.DEGRADED)) for a, b in degraded]
    raw += _add_reacquisition([(start, start + length)], rng, cfg, duration)
    tl = Timeline(duration, _flatten(raw, duration), outage=(start, start + length))
    return tl


def inject_blackout(duration: float, length: float, rng: np.random.Generator, cfg: OutageConfig,
                    speed_fn=None, forbidden: list[tuple[float, float]] | None = None,
                    max_tries: int = 200) -> tuple[float, float]:
    """Seeded random blackout start after the warm-up, while moving, not overlapping ``forbidden``."""
    lo, hi = cfg.min_warmup_s, duration - length - 5.0
    if hi <= lo:
        raise ValueError(f"cannot fit a {length} s blackout after a {lo} s warm-up in {duration:.1f} s")
    forbidden = forbidden or []
    for _ in range(max_tries):
        t0 = float(rng.uniform(lo, hi))
        if speed_fn is not None and speed_fn(t0) < cfg.min_start_speed_mps:
            continue
        if any(t0 < b and t0 + length > a for a, b in forbidden):
            continue
        return t0, t0 + length
    raise ValueError("no valid blackout start found")
