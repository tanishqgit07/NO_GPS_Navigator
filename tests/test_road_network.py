import numpy as np
import pytest

from abraxas.config import SCENARIOS, default_config
from abraxas.sim.road_network import FEATURE_MIN_S, RoadNetwork, build_route, parse_route_id

CFG = default_config()


@pytest.fixture(scope="module")
def routes():
    return {(s, k): build_route(s, k, CFG) for s in SCENARIOS for k in range(3)}


def test_rn01_all_scenarios_build_within_limits(routes):
    for (s, k), r in routes.items():
        x = r.trajectory.truth(np.arange(0, r.duration, 0.05))
        assert np.max(np.abs(x.a_lat)) <= CFG.sim.a_lat_max_mps2 + 1e-6, (s, k)
        assert np.max(np.abs(x.accel_long)) <= CFG.sim.a_long_max_mps2 + 1e-6, (s, k)
        assert r.feature[1] - r.feature[0] >= FEATURE_MIN_S - 1.0, (s, k)
        assert r.feature[0] >= 150.0 - 1e-6
        assert parse_route_id(r.route_id) == (s, k)


def test_rn02_deterministic():
    a, b = build_route("urban_canyon", 3, CFG), build_route("urban_canyon", 3, CFG)
    t = np.linspace(0, a.duration, 500)
    assert np.array_equal(a.trajectory.truth(t).p, b.trajectory.truth(t).p)
    assert a.tags == b.tags and np.array_equal(a.network.A, b.network.A)


def test_rn03_different_seeds_differ():
    a, b = build_route("forest", 3, CFG), build_route("forest", 4, CFG)
    assert a.duration != b.duration


def test_rn04_tunnel_tag(routes):
    for k in range(3):
        r = routes[("tunnel", k)]
        tun = [t for t in r.tags if t[2] == "tunnel"]
        assert len(tun) == 1 and tun[0][1] - tun[0][0] >= FEATURE_MIN_S - 1.0


def test_rn05_map_error_present_and_bounded(routes):
    r = routes[("forest", 0)]
    main = r.network.roads[0].centerline
    s = np.arange(0, len(main)) * 1.0
    true = r.trajectory.path.pos(s)
    d = np.linalg.norm(main[:, :2] - true, axis=1)
    assert np.mean(d) > 0.01 and np.max(d) < 1.5 + 5 * 0.3


def test_rn06_07_query(routes):
    net = routes[("tunnel", 0)].network
    p = net.roads[0].centerline[100]
    c = net.query_candidates(p, 20.0)
    assert np.any(net.road_id[c] == 0) and np.all(np.diff(c) > 0)
    assert len(net.query_candidates(p + np.array([50000.0, 50000.0, 0.0]), 20.0)) == 0


def test_rn08_parallel_distractor(routes):
    tags = [r.tag for r in routes[("urban_canyon", 1)].network.roads]
    assert "parallel" in tags and "crossing" in tags


def test_rn09_bad_scenario():
    with pytest.raises(ValueError):
        build_route("moon", 1, CFG)


def test_rn10_parking_stops_and_level(routes):
    for k in range(3):
        r = routes[("parking", k)]
        f0, f1 = r.feature
        inside = [s for s in r.stops if f0 <= s[0] <= f1]
        assert 0 <= len(inside) <= 4
        assert any(rd.tag == "other_level" for rd in r.network.roads)
        assert len(r.stops) >= 1


def test_network_roundtrip(routes):
    net = routes[("parking", 0)].network
    net2 = RoadNetwork.from_arrays(net.to_arrays())
    assert np.array_equal(net.A, net2.A) and np.array_equal(net.half_width, net2.half_width)
