"""Milestone 5.2: FastAPI HTTPS/WSS stream server (SV-01..11)."""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from abraxas.io.server import ServerConfig, create_app

FIX = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parents[1]
TOKEN = "test-token-123"


def _client(**kw) -> TestClient:
    return TestClient(create_app(ServerConfig(token=TOKEN, **kw)))


def _records():
    from abraxas.io.session import iter_recording

    for rec in iter_recording(FIX / "session_small.jsonl"):
        if "pkt" not in rec:
            continue
        yield rec


def _wait(cond, timeout=20.0):
    t0 = time.monotonic()
    while not cond():
        if time.monotonic() - t0 > timeout:
            raise AssertionError("timed out")
        time.sleep(0.01)


def test_sv01_healthz():
    r = _client().get("/healthz")
    assert r.status_code == 200 and r.json() == {"ok": True}


def test_sv02_pages_need_token():
    c = _client()
    assert c.get("/").status_code == 403
    assert c.get("/?token=wrong").status_code == 403
    r = c.get(f"/?token={TOKEN}")
    assert r.status_code == 200 and "abraxas_token" in r.headers.get("set-cookie", "")
    assert c.get("/static/index.html").status_code == 200  # cookie now set
    assert TestClient(c.app).get("/static/index.html").status_code == 403


def test_sv03_ws_bad_token():
    c = _client()
    for path in ("/ws/sensor?token=x", "/ws/dashboard?token=x", "/ws/sensor"):
        with pytest.raises(WebSocketDisconnect) as e, c.websocket_connect(path) as ws:
            ws.receive_text()
        assert e.value.code == 1008


def _stream_fixture(c, n=None):
    sent = 0
    with c.websocket_connect(f"/ws/sensor?token={TOKEN}") as ws:
        for rec in _records():
            ws.send_text(json.dumps(rec["pkt"]))
            sent += 1
            if n and sent >= n:
                break
        hub = c.app.state.hub
        _wait(lambda: sum(hub.session.rx.counters[k] for k in ("accepted_imu", "accepted_gnss"))
              + hub.session.rx.counters["rejected_schema"] > 0 and hub.session.n_outputs > 0)
    return sent


def test_sv04_sensor_to_dashboard(no_outbound_network):
    c = _client(max_msgs_per_s=10**6)
    with c.websocket_connect(f"/ws/dashboard?token={TOKEN}") as dash:
        hello = dash.receive_json()
        assert hello["type"] == "hello" and "not ground truth" in hello["label"]
        with c.websocket_connect(f"/ws/sensor?token={TOKEN}") as ws:
            for rec in _records():
                ws.send_text(json.dumps(rec["pkt"]))
                if rec["pkt"]["type"] == "gnss" and rec["pkt"]["seq"] > 30:
                    break
        nav = None
        for _ in range(200):
            m = dash.receive_json()
            if m["type"] == "frame" and m["nav"]:
                nav = m["nav"]
                break
        assert nav is not None and "P_pos" in nav and nav["mode"] in ("GNSS-AIDED", "INIT")
        assert len(nav["ell_1s"]) == 64 and nav["label"] == "LIVE"


def test_sv05_sensor_logger_post():
    c = _client()
    body = (FIX / "sensorlogger_sample.json").read_bytes()
    assert c.post("/sensor", content=body).status_code == 403
    r = c.post(f"/sensor?token={TOKEN}", content=body)
    assert r.status_code == 200 and r.json()["ok"]
    hub = c.app.state.hub
    assert hub.session.rx.counters["accepted_imu"] + hub.session.rx.counters["accepted_gnss"] >= 2
    assert c.post(f"/sensor?token={TOKEN}", content=b"x" * (300 * 1024)).status_code == 413


def test_sv06_malformed_json():
    c = _client()
    with c.websocket_connect(f"/ws/sensor?token={TOKEN}") as ws:
        ws.send_text("{bad")
        m = ws.receive_json()
        assert m["type"] == "error" and "JSON" in m["detail"]
        ws.send_text(json.dumps({"type": "clock", "perf_now_ms": 1.0, "epoch_ms": 2.0}))
        ws.send_text(json.dumps({"type": "gnss", "t_ms": 1.0, "lat": 95, "lon": 0, "accuracy": 1, "seq": 0}))
        m = ws.receive_json()
        while m["type"] != "error":
            m = ws.receive_json()
        assert m["type"] == "error"
    cnt = c.app.state.hub.session.rx.counters
    assert cnt["rejected_json"] == 1 and cnt["rejected_schema"] == 1


def test_sv07_rate_limit():
    c = _client(max_msgs_per_s=200)
    msg = json.dumps({"type": "clock", "perf_now_ms": 1.0, "epoch_ms": 2.0})
    t0 = time.monotonic()
    with c.websocket_connect(f"/ws/sensor?token={TOKEN}") as ws:
        for _ in range(1000):
            ws.send_text(msg)
        warn = None
        for _ in range(50):
            m = ws.receive_json()
            if m["type"] == "warning":
                warn = m
                break
    assert warn is not None
    if time.monotonic() - t0 < 1.0:
        assert c.app.state.hub.session.rx.counters["rate_limited"] >= 800 - 1


def test_sv08_cert_generation(tmp_path):
    from cryptography import x509

    from abraxas.io.certs import generate_cert

    now = dt.datetime.now(dt.UTC)
    cp, kp = generate_cert(tmp_path, now=now)
    cert = x509.load_pem_x509_certificate(cp.read_bytes())
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert "localhost" in san.get_values_for_type(x509.DNSName)
    assert "127.0.0.1" in {str(i) for i in san.get_values_for_type(x509.IPAddress)}
    days = (cert.not_valid_after_utc - now).total_seconds() / 86400
    assert 29.9 < days < 30.1
    if os.name == "posix":
        assert kp.stat().st_mode & 0o077 == 0


def test_sv09_certs_ignored_by_git():
    for p in ("certs/server.key", "certs/server.crt", "data/sessions/x.jsonl"):
        r = subprocess.run(["git", "check-ignore", "-q", p], cwd=ROOT)
        assert r.returncode == 0, p


def test_sv10_blackout_control():
    c = _client(max_msgs_per_s=10**6)
    hub = c.app.state.hub
    recs = list(_records())
    split = next(i for i, r in enumerate(recs) if r["pkt"].get("t_ms", 0) > 1_700_000_040_000)
    with c.websocket_connect(f"/ws/dashboard?token={TOKEN}") as dash:
        dash.receive_json()
        with c.websocket_connect(f"/ws/sensor?token={TOKEN}") as ws:
            for r in recs[:split]:
                ws.send_text(json.dumps(r["pkt"]))
            _wait(lambda: hub.session.last_output is not None and hub.session.last_output.t > 39.0)
            assert hub.session.last_output.mode == "GNSS-AIDED"
            dash.send_text(json.dumps({"cmd": "blackout", "on": True}))
            _wait(lambda: hub.session.blackout)
            n_withheld = 0
            for r in recs[split:split + 400]:
                ws.send_text(json.dumps(r["pkt"]))
                n_withheld += r["pkt"]["type"] == "gnss"
            _wait(lambda: hub.session.last_output.t > 40 + hub.session.cfg.fusion.t_aid_s + 2)
    assert hub.session.last_output.mode == "GNSS-DENIED"
    assert n_withheld > 5 and len(hub.session._withheld_pending) + len(hub.session.blackout_errors) >= 5


def test_sv11_no_outbound(no_outbound_network):
    c = _client(max_msgs_per_s=10**6)
    _stream_fixture(c, n=400)
    assert c.app.state.hub.session.n_outputs > 0
