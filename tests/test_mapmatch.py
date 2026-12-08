"""Milestone 4.1: soft 1-D centerline map matching (MM-01..10)."""

import dataclasses
import math

import numpy as np
import pytest

from abraxas.config import EskfConfig, MapMatchConfig, default_config, make_rng
from abraxas.nav.eskf import Eskf
from abraxas.nav.ins import NominalState
from abraxas.nav.mapmatch import MapMatcher, candidates, map_update, road_variance, segment_geometry
from abraxas.sim.road_network import Road, RoadNetwork

MMC = MapMatchConfig()
E15 = EskfConfig(gnss_bias_states=False, mount_states=False)


def _net(*roads):
    return RoadNetwork([Road(i, np.asarray(c, float), hw, tw) for i, (c, hw, tw) in enumerate(roads)])


EAST = ([[0, 0, 0], [200, 0, 0]], 3.5, True)


def _eskf(p, sig_e=5.0, sig_n=5.0, sig_u=0.5, v=(10.0, 0.0, 0.0)):
    e = Eskf(E15, NominalState(np.asarray(p, float), np.asarray(v, float)), Eskf.default_P0(E15))
    e.P[0:3, 0:3] = np.diag([sig_e ** 2, sig_n ** 2, sig_u ** 2])
    e.P[0:3, 3:] = 0.0
    e.P[3:, 0:3] = 0.0
    return e


def test_mm01_offset_sign():
    net = _net(EAST)
    d, n, u, _, psi = segment_geometry(net, 0, np.array([10.0, 2.0, 0.0]))
    assert d == pytest.approx(-2.0) and np.allclose(n, [0.0, -1.0]) and u == pytest.approx(0.05)
    assert psi == pytest.approx(math.pi / 2)


def test_mm02_jacobian_finite_difference():
    rng = make_rng(2)
    for _ in range(20):
        a, b = rng.normal(size=3) * 50, rng.normal(size=3) * 50
        net = _net(([a, b], 3.0, True))
        p = rng.normal(size=3) * 20
        _, n, _, _, _ = segment_geometry(net, 0, p)
        J = np.zeros(2)
        for i in range(2):
            dp = np.zeros(3)
            dp[i] = 1e-3  # d is affine in p, so a large step is exact up to rounding
            J[i] = (segment_geometry(net, 0, p + dp)[0] - segment_geometry(net, 0, p - dp)[0]) / 2e-3
        assert np.abs(J - n).max() < 1e-9


def test_mm03_heading_gate_rejects_crossing_road():
    net = _net(EAST, ([[100, -100, 0], [100, 100, 0]], 3.5, True))
    c = candidates(net, np.array([100.5, 0.5, 0.0]), np.eye(3) * 4, psi=0.0, sigma_psi=0.02, cfg=MMC)
    assert [x.road_id for x in c] == [1]


def test_mm04_parallel_ambiguity_skipped():
    net = _net(EAST, ([[0, 15, 0], [200, 15, 0]], 3.5, True))
    e = _eskf([100.0, 7.0, 0.0], sig_n=20.0)
    p0 = e.x.p.copy()
    r = map_update(e, net, MMC, psi=math.pi / 2, sigma_psi=0.02)
    assert r.status == "ambiguous" and np.array_equal(e.x.p, p0)


def test_mm05_no_snapping():
    cfg = dataclasses.replace(MMC, sigma_map_m=0.0, r_inflation=1.0)
    hw = math.sqrt(12.0)  # R = hw^2 / 3 = 4
    net = _net(([[0, 0, 0], [200, 0, 0]], hw, True))
    e = _eskf([100.0, 4.0, 0.0], sig_e=3.0, sig_n=4.0)  # HPH^T = 16
    assert road_variance(hw, cfg) == pytest.approx(4.0)
    r = map_update(e, net, cfg, psi=math.pi / 2, sigma_psi=0.02)
    assert r.status == "update"
    assert e.x.p[1] == pytest.approx(4.0 * 4.0 / (16.0 + 4.0)) and e.x.p[0] == pytest.approx(100.0)


def test_mm06_off_road_rejected():
    net = _net(EAST)
    e = _eskf([100.0, 60.0, 0.0], sig_e=2.0, sig_n=2.0)
    p0 = e.x.p.copy()
    r = map_update(e, net, MMC, psi=math.pi / 2, sigma_psi=0.02)
    assert r.status == "off_road" and np.array_equal(e.x.p, p0)


def test_mm07_multilevel_parking():
    net = _net(([[0, 0, 0], [200, 0, 0]], 3.0, True), ([[0, 0, 3.0], [200, 0, 3.0]], 3.0, True))
    c = candidates(net, np.array([50.0, 0.5, 0.1]), np.diag([4.0, 4.0, 0.09]), math.pi / 2, 0.02, MMC)
    assert [x.road_id for x in c] == [0]


def test_mm08_sharp_corner_continuity():
    net = _net(([[0, 0, 0], [100, 0, 0], [100, 100, 0]], 3.5, False))
    ds = []
    pts = [(x, 2.0, math.pi / 2) for x in np.linspace(90, 98, 9)] + [(98.0, y, 0.0) for y in np.linspace(2, 10, 9)]
    for x, y, psi in pts:
        c = candidates(net, np.array([x, y, 0.0]), np.eye(3) * 4, psi, 0.05, MMC)
        assert c and np.isfinite(c[0].d)
        ds.append(c[0].d)
    assert np.max(np.abs(np.diff(ds))) < 1e-9 and ds[0] == pytest.approx(-2.0)


def test_mm09_cross_track_shrinks_along_track_does_not():
    net = _net(EAST)
    e = _eskf([100.0, 1.0, 0.0], sig_e=6.0, sig_n=4.0)
    pee, pnn = e.P[0, 0], e.P[1, 1]
    assert map_update(e, net, MMC, math.pi / 2, 0.02).status == "update"
    assert e.P[1, 1] < pnn and abs(e.P[0, 0] - pee) < 1e-12


@pytest.mark.slow
def test_mm10_wrong_map_robustness():
    """Map shifted 5 m sideways, sigma_map set honestly to 5 m: 60 s blackouts stay consistent (measured)."""
    from abraxas.eval.batch import Case, run_cases

    res = run_cases([Case(sc, s, map_match=True, map_shift_m=5.0,
                          cfg_overrides={"mapmatch__sigma_map_m": 5.0}) for sc in ("tunnel", "forest")
                     for s in range(10)])
    nis = np.concatenate([r["mm"]["mm_nis"][r["mm"]["mm_status"] == "update"] for r in res])
    end = [r["err_h"][(r["t"] >= r["outage"][0]) & (r["t"] <= r["outage"][1])][-1] for r in res]
    print(f"MM-10 shifted map: {len(nis)} updates, mean NIS {nis.mean():.2f}, mean end error {np.mean(end):.2f} m")
    assert nis.mean() < 1.5 and np.max(end) < 100.0


def test_matcher_only_in_dr():
    from abraxas.nav.navigator import NavOptions, run_dataset
    from abraxas.sim.dataset import simulate

    ds, _ = simulate("urban_canyon", 16, outage="none")
    mm = MapMatcher(ds.network, default_config().mapmatch)
    run_dataset(ds, opts=NavOptions(), hooks=[mm])
    assert not mm.log.rows
