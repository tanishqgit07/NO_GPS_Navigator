"""Milestone 5.5: live session, simulated blackout, record and deterministic replay (LV-01..06, LV-08)."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from abraxas.io.fixtures import write_session_fixture
from abraxas.io.server import ServerConfig, create_app
from abraxas.io.session import StreamSession, iter_recording, replay

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "session_small.jsonl"
MODEL = ROOT / "models" / "speed_q.npz"
TOKEN = "lv-token"


def _replay(path, **kw) -> tuple[StreamSession, dict]:
    s = StreamSession(**kw)
    return s, replay(path, s)


def _wait(cond, timeout=60.0):
    t0 = time.monotonic()
    while not cond():
        assert time.monotonic() - t0 < timeout, "timed out"
        time.sleep(0.005)


def test_lv01_replay_determinism():
    a, sa = _replay(FIXTURE)
    b, sb = _replay(FIXTURE)
    assert a.n_outputs > 1000
    assert sa["output_sha256"] == sb["output_sha256"]
    assert a.blackout_errors == b.blackout_errors


def test_lv02_live_equals_replay(tmp_path):
    app = create_app(ServerConfig(token=TOKEN, record_dir=str(tmp_path), max_msgs_per_s=10**6))
    c = TestClient(app)
    hub = app.state.hub
    sent = 0
    with c.websocket_connect(f"/ws/dashboard?token={TOKEN}") as dash:
        dash.receive_json()
        with c.websocket_connect(f"/ws/sensor?token={TOKEN}") as ws:
            for rec in iter_recording(FIXTURE):
                if "ctl" in rec:
                    _wait(lambda n=sent: hub.session.n_packets == n)
                    dash.send_text(json.dumps({"cmd": "blackout", "on": rec["on"]}))
                    _wait(lambda on=rec["on"]: hub.session.blackout == on)
                    continue
                ws.send_text(json.dumps(rec["pkt"]))
                sent += 1
            _wait(lambda: hub.session.n_packets == sent)
    live = hub.session
    live.finish()
    rec_file = tmp_path / f"{hub.session_id}.jsonl"
    assert rec_file.exists()
    recs = list(iter_recording(rec_file))
    assert sum("pkt" in r for r in recs) == sent and sum("ctl" in r for r in recs) == 2
    _, summ = _replay(rec_file)
    assert live.n_outputs > 1000
    assert summ["output_sha256"] == live.output_hash


def test_lv03_blackout_recorded_and_evaluated():
    s = StreamSession()
    modes = []
    s.listeners.append(lambda m: modes.append((m["t"], m["mode"])) if m["type"] == "nav" else None)
    reports = []
    s.listeners.append(lambda m: reports.append(m) if m["type"] == "blackout_report" else None)
    replay(FIXTURE, s)
    in_bk = [m for t, m in modes if 50.0 <= t <= 75.0]
    assert in_bk and all(m == "GNSS-DENIED" for m in in_bk)
    rows = s.blackout_errors
    assert len(rows) >= 25 and all(r["reference"] == "phone_gnss" for r in rows)
    assert all(45.0 <= r["t"] <= 75.5 for r in rows)
    assert len(reports) == 1 and reports[0]["summary"]["n"] == len(rows)
    assert "not ground truth" in reports[0]["label"]


def test_lv04_fixture_reproducible(tmp_path):
    p = write_session_fixture(tmp_path / "s.jsonl")
    assert p.read_bytes() == FIXTURE.read_bytes()


def test_lv05_corrupted_line(tmp_path):
    lines = FIXTURE.read_text(encoding="utf-8").splitlines()
    lines.insert(500, '{"rx": 1, "pkt": {"type": "imu_ba')
    lines.insert(900, "not json at all")
    bad = tmp_path / "bad.jsonl"
    bad.write_text("\n".join(lines) + "\n", encoding="utf-8")
    s, summ = _replay(bad)
    assert summ["counters"]["corrupt_lines"] == 2
    assert s.n_outputs > 1000


def test_lv06_no_model(tmp_path):
    s, summ = _replay(FIXTURE, model_path=tmp_path / "missing.npz")
    assert summ["ml"].startswith("off") and s.n_outputs > 1000
    c = TestClient(create_app(ServerConfig(token=TOKEN)))
    with c.websocket_connect(f"/ws/dashboard?token={TOKEN}") as dash:
        assert dash.receive_json()["ml"].startswith("off")


@pytest.mark.skipif(not MODEL.exists(), reason="no trained model in models/")
def test_lv06b_model_on():
    s, summ = _replay(FIXTURE, model_path=MODEL)
    assert summ["ml"] == "on"
    assert any(k.startswith("ml:") for k in summ["gate"])


def test_lv08_sessions_ignored_by_git():
    r = subprocess.run(["git", "check-ignore", "-q", "data/sessions/2026-01-01.jsonl"], cwd=ROOT)
    assert r.returncode == 0


def test_cli_replay(tmp_path, capsys):
    from abraxas.cli import main

    out = tmp_path / "summary.json"
    assert main(["replay", str(FIXTURE), "--model", str(tmp_path / "none.npz"), "--summary", str(out)]) == 0
    summ = json.loads(out.read_text())
    assert summ["withheld_errors"]["reference"] == "phone_gnss" and summ["blackout_errors"]
    assert "not ground truth" in capsys.readouterr().out
