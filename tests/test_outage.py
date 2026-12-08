import numpy as np
import pytest

from abraxas.config import OutageConfig, make_rng
from abraxas.sim.dataset import simulate
from abraxas.sim.outage import GnssState, controlled_outage, inject_blackout, schedule_from_tags
from abraxas.sim.road_network import build_route

CFG = OutageConfig()


def test_out01_tunnel_denies():
    r = build_route("tunnel", 0)
    tl = schedule_from_tags(r.tags, r.duration, make_rng(0), CFG)
    (a, b, _), = [t for t in r.tags if t[2] == "tunnel"]
    den = tl.denied_blocks()
    assert len(den) == 1 and abs(den[0][0] - a) < 1e-9 and 1.0 <= den[0][1] - b <= 5.0


def test_out02_exact_duration():
    r = build_route("forest", 1)
    tl = controlled_outage(r.tags, r.duration, r.feature[0], 60.0, make_rng(1), CFG)
    assert tl.outage[1] - tl.outage[0] == 60.0


def test_out03_warmup_and_motion():
    r = build_route("urban_canyon", 2)
    rng = make_rng(2)
    speed = lambda t: float(r.trajectory.truth(np.array([t])).speed[0])
    for _ in range(50):
        t0, t1 = inject_blackout(r.duration, 60.0, rng, CFG, speed_fn=speed)
        assert t0 >= 120.0 and speed(t0) > 1.0


def test_out04_no_overlap_with_forbidden():
    r = build_route("tunnel", 3)
    forb = [(a, b) for a, b, n in r.tags if n == "tunnel"]
    rng = make_rng(3)
    for _ in range(30):
        t0, t1 = inject_blackout(r.duration, 30.0, rng, CFG, forbidden=forb)
        assert all(not (t0 < b and t1 > a) for a, b in forb)


def test_out05_reacquisition():
    ds, _ = simulate("tunnel", 4, outage="controlled", outage_len=60)
    t0, t1 = ds.meta["outage"]
    after = ds["t_gnss"][ds["t_gnss"] >= t1]
    assert 1.0 <= after[0] - t1 <= 6.0
    st = ds["gnss_state"][ds["t_gnss"] >= t1]
    assert st[0] == GnssState.REACQUIRING
    acc_first = ds["acc_h"][ds["t_gnss"] >= t1][:2]
    assert np.median(acc_first) > np.median(ds["acc_h"][ds["gnss_state"] == 0])


def test_out06_no_fixes_in_denied():
    ds, _ = simulate("parking", 5, outage="controlled", outage_len=60)
    t0, t1 = ds.meta["outage"]
    assert np.sum((ds["t_gnss"] >= t0) & (ds["t_gnss"] < t1)) == 0


def test_out07_impossible_request():
    r = build_route("tunnel", 6)
    with pytest.raises(ValueError):
        controlled_outage(r.tags, r.duration, r.feature[0], 600.0, make_rng(0), CFG)
    with pytest.raises(ValueError):
        inject_blackout(200.0, 600.0, make_rng(0), CFG)


def test_out08_determinism():
    r = build_route("forest", 7)
    a = schedule_from_tags(r.tags, r.duration, make_rng(7), CFG)
    b = schedule_from_tags(r.tags, r.duration, make_rng(7), CFG)
    assert a.intervals == b.intervals


def test_out09_invariants():
    for sc in ("urban_canyon", "forest", "underpass"):
        for k in range(3):
            r = build_route(sc, k)
            schedule_from_tags(r.tags, r.duration, make_rng(k), CFG).check()
