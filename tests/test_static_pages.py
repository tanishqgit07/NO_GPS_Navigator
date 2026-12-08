"""Static checks of the phone page (MB-01..03) and the cockpit HUD (DB-01, 03, 07, 08)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from abraxas.io.schemas import BROWSER_ADAPTER

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "abraxas" / "io" / "static"
URL_ATTR = re.compile(r"""(?:src|href)\s*=\s*["']([^"']+)["']""", re.I)
CSS_URL = re.compile(r"""url\(\s*["']?([^"')]+)""", re.I)


def _external_refs(text: str) -> list[str]:
    refs = URL_ATTR.findall(text) + CSS_URL.findall(text)
    return [r for r in refs if re.match(r"^(https?:)?//", r)]


def test_mb01_no_external_resources():
    for name in ("mobile.html", "index.html"):
        assert _external_refs((STATIC / name).read_text(encoding="utf-8")) == [], name


def test_mb02_required_handlers():
    html = (STATIC / "mobile.html").read_text(encoding="utf-8")
    for token in ("devicemotion", "watchPosition", "requestPermission", "WebSocket", "wakeLock",
                  "accelerationIncludingGravity", "isSecureContext", "timeOrigin", "ev.timeStamp"):
        assert token in html, token


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_mb03_payload_matches_schema():
    r = subprocess.run(["node", str(ROOT / "tests" / "js" / "test_payload_builder.mjs")], capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    lines = [json.loads(x) for x in r.stdout.splitlines() if x.strip()]
    assert [p["type"] for p in lines] == ["imu_batch", "gnss", "clock", "calib"]
    for p in lines:
        BROWSER_ADAPTER.validate_python(p)


# ---------------------------------------------------------------------- 5.4 dashboard
def _session_msgs():
    from abraxas.io.session import StreamSession, replay

    s = StreamSession(label="REPLAY")
    msgs = []
    s.listeners.append(msgs.append)
    replay(ROOT / "tests" / "fixtures" / "session_small.jsonl", s)
    return s, msgs


def test_db01_leaflet_vendored_no_cdn():
    html = (STATIC / "dashboard.html").read_text(encoding="utf-8")
    assert _external_refs(html) == []
    assert '/static/vendor/leaflet/leaflet.js' in html and '/static/vendor/leaflet/leaflet.css' in html
    v = STATIC / "vendor" / "leaflet"
    assert (v / "leaflet.js").is_file() and (v / "leaflet.css").is_file() and (v / "images").is_dir()
    assert "BSD 2-Clause" in (v / "LICENSE").read_text(encoding="utf-8")
    assert "OpenStreetMap contributors" in html


def test_db02_ellipse_payload():
    import numpy as np

    from abraxas.frames import LocalTangentPlane, cov_enu_to_ellipse
    from abraxas.fusion import FusionOutput
    from abraxas.io.session import StreamSession

    s = StreamSession()
    s.engine.ltp = LocalTangentPlane(27.6, 73.6, 100.0)
    P = np.array([[25.0, 6.0, 0.0], [6.0, 9.0, 0.0], [0.0, 0.0, 4.0]])
    p = np.array([120.0, -40.0, 0.0])
    la, lo, h = s.engine.ltp.to_geodetic(p[None, :])
    o = FusionOutput(t=1.0, lat=float(la[0]), lon=float(lo[0]), h=float(h[0]), p_enu=p, v_enu=np.zeros(3),
                     heading_deg=0.0, P_pos=P, ellipse_1s=cov_enu_to_ellipse(P, 1), ellipse_2s=cov_enu_to_ellipse(P, 2),
                     ellipse_95=cov_enu_to_ellipse(P, 2.4477), mode="GNSS-AIDED", b_a=np.zeros(3), b_g=np.zeros(3),
                     mount_converged=True)
    d = s.nav_payload(o)
    for name, k in (("ell_1s", 1.0), ("ell_2s", 2.0)):
        poly = np.array(d[name])
        assert poly.shape == (64, 2)
        enu = s.engine.ltp.to_enu(poly[:, 0], poly[:, 1], np.full(64, float(h[0])))
        r = np.hypot(enu[:, 0] - p[0], enu[:, 1] - p[1])
        a, b, _ = cov_enu_to_ellipse(P, k)
        assert abs(r.max() - a) < 1e-6 and abs(r.min() - b) < 1e-6


def test_db03_legend_percentages():
    html = (STATIC / "dashboard.html").read_text(encoding="utf-8")
    assert "39 %" in html and "86 %" in html
    assert not re.search(r"68\s*%|95\s*%", html)


def test_db04_mode_sequence():
    _, msgs = _session_msgs()
    seq = []
    for m in msgs:
        if m["type"] == "nav" and (not seq or seq[-1] != m["mode"]):
            seq.append(m["mode"])
    seq = [x for x in seq if x != "INIT"]
    assert seq == ["GNSS-AIDED", "GNSS-DENIED", "RECOVERING", "GNSS-AIDED"]


def test_db07_bias_units():
    html = (STATIC / "dashboard.html").read_text(encoding="utf-8")
    assert "m/s&sup2;" in html and "deg/s" in html


def test_db08_accessibility_basics():
    html = (STATIC / "dashboard.html").read_text(encoding="utf-8")
    assert re.search(r'id="badge"[^>]*aria-live="polite"', html)
    assert 'id="b-on"' in html and 'id="b-off"' in html and "Simulate blackout" in html and "Restore GNSS" in html
    for mode in ("GNSS-AIDED", "GNSS-DENIED", "RECOVERING"):
        assert mode in html  # text labels, not colour alone
    assert "LIVE: no ground truth" in html
    assert "SIMULATED BLACKOUT: GNSS withheld from the filter" in html
    assert 't.tagName === "INPUT"' in html  # shortcuts ignored while typing


def test_db09_covariance_with_every_position():
    _, msgs = _session_msgs()
    navs = [m for m in msgs if m["type"] == "nav"]
    assert navs
    for m in navs:
        if m["lat"] is not None:
            assert m["P_pos"] is not None and len(m["ell_1s"]) == 64 and len(m["ell_2s"]) == 64
