"""Milestone 5.1: packet schemas, unit/frame conversion, reorder buffer (SR-01..12)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from abraxas.io.schemas import BROWSER_ADAPTER, ImuSample, SensorLoggerPayload, export_schema
from abraxas.io.stream_receiver import (
    GnssEvent,
    ImuEvent,
    PacketError,
    RateMeter,
    ReorderBuffer,
    StreamReceiver,
)

FIX = Path(__file__).parent / "fixtures"


def _sample(**kw):
    d = {"t_ms": 1.7e12, "ax": 0.0, "ay": 0.0, "az": 9.8, "alpha": 0.0, "beta": 0.0, "gamma": 0.0, "seq": 0}
    d.update(kw)
    return d


def _fix(**kw):
    d = {"type": "gnss", "t_ms": 1.7e12, "lat": 10.0, "lon": 20.0, "accuracy": 5.0, "seq": 0}
    d.update(kw)
    return d


def test_sr01_valid_batch():
    rx = StreamReceiver()
    pkt = rx.parse((FIX / "imu_batch.json").read_text())
    ev = rx.convert(pkt)
    assert len(ev) == 3 and all(isinstance(e, ImuEvent) for e in ev)
    assert ev[0].t == 0.0 and ev[1].t == pytest.approx(0.01)
    np.testing.assert_allclose(ev[0].f_d, [0.1, 0.2, 9.8])


def test_sr02_deg_to_rad_axis_mapping():
    rx = StreamReceiver()
    e = rx.imu_event(ImuSample(**_sample(alpha=90.0)))
    np.testing.assert_allclose(e.w_d, [0.0, 0.0, math.pi / 2], atol=1e-15)
    e = rx.imu_event(ImuSample(**_sample(beta=180.0, gamma=-90.0, seq=1)))
    np.testing.assert_allclose(e.w_d, [math.pi, -math.pi / 2, 0.0], atol=1e-15)


def test_sr03_nan_inf_rejected():
    rx = StreamReceiver()
    for bad in ("NaN", "Infinity"):
        raw = '{"type":"imu_batch","session":"s","samples":[' + json.dumps(_sample()).replace(
            '"ax": 0.0', f'"ax": {bad}') + "]}"
        with pytest.raises(PacketError):
            rx.parse(raw)
    assert rx.counters["rejected_schema"] == 2
    with pytest.raises(ValidationError):
        ImuSample(**_sample(ax=float("nan")))


def test_sr04_lat_out_of_range():
    with pytest.raises(ValidationError):
        BROWSER_ADAPTER.validate_python(_fix(lat=95.0))
    with pytest.raises(ValidationError):
        BROWSER_ADAPTER.validate_python(_fix(lon=-181.0))
    with pytest.raises(ValidationError):
        BROWSER_ADAPTER.validate_python(_fix(heading=360.0))


def test_sr05_unknown_field():
    with pytest.raises(ValidationError):
        BROWSER_ADAPTER.validate_python(_fix(evil=1))
    with pytest.raises(ValidationError):
        ImuSample(**_sample(extra=1))


def test_sr06_oversize_rejected_before_parse(monkeypatch):
    rx = StreamReceiver()
    called = []
    monkeypatch.setattr("abraxas.io.stream_receiver.json.loads", lambda *a, **k: called.append(1))
    with pytest.raises(PacketError, match="exceeds"):
        rx.parse(b"x" * (1024 * 1024))
    assert not called and rx.counters["rejected_oversize"] == 1


def test_sr07_reordering():
    rng = np.random.default_rng(7)
    buf = ReorderBuffer(0.2)
    t = np.arange(0.0, 2.0, 0.01)
    order = np.arange(len(t))
    for a in range(0, len(t), 15):  # shuffle within 150 ms blocks
        rng.shuffle(order[a:a + 15])
    out = []
    for i in order:
        buf.push(ImuEvent(float(t[i]), np.zeros(3), np.zeros(3), int(i)))
        out += buf.release()
    out += buf.flush()
    ts = [e.t for e in out]
    assert len(out) == len(t) and ts == sorted(ts)
    assert buf.c["late_dropped"] == 0 and buf.c["out_of_order"] > 0


def test_sr08_duplicate_seq():
    buf = ReorderBuffer(0.2)
    e = ImuEvent(0.0, np.zeros(3), np.zeros(3), 5)
    assert buf.push(e) and not buf.push(e)
    assert buf.c["duplicates"] == 1
    assert len(buf.flush()) == 1
    buf.push(ImuEvent(0.5, np.zeros(3), np.zeros(3), 9))
    assert buf.c["gaps_imu"] == 3


def test_sr09_sign_self_check(caplog):
    rx = StreamReceiver()
    rx.parse(json.dumps({"type": "calib", "az_mean": -9.79, "n": 150}))
    with caplog.at_level("INFO"):
        rx.convert(rx.parse(json.dumps({"type": "calib", "az_mean": -9.79, "n": 150})))
    assert rx.accel_sign == -1.0 and rx.sign_checked
    assert any("accel_sign=-1" in m for m in rx.events_log)
    e = rx.imu_event(ImuSample(**_sample(az=-9.8)))
    assert e.f_d[2] == pytest.approx(9.8)


def test_sr10_null_speed_heading():
    rx = StreamReceiver()
    e = rx.convert(rx.parse(json.dumps(_fix(speed=None, heading=None))))[0]
    assert isinstance(e, GnssEvent) and e.speed is None and e.heading is None and math.isnan(e.h)


def test_sr11_sensor_logger_fixture():
    rx = StreamReceiver()
    p = SensorLoggerPayload.model_validate_json((FIX / "sensorlogger_sample.json").read_text())
    ev = rx.convert_sensorlogger(p)
    imu = [e for e in ev if e.kind == "imu"]
    gnss = [e for e in ev if e.kind == "gnss"]
    assert len(imu) == 2 and len(gnss) == 1
    assert gnss[0].speed is None and gnss[0].heading is None
    np.testing.assert_allclose(imu[0].w_d, [0.001, -0.002, 0.010])
    assert imu[1].t == pytest.approx(0.010, abs=1e-6)


def test_sr12_rate_meter():
    m = RateMeter(5.0)
    for t in np.arange(0.0, 10.0, 0.01):
        m.add(float(t))
    assert abs(m.rate() - 100.0) <= 1.0


def test_schema_export(tmp_path):
    p = export_schema(tmp_path / "s.json")
    doc = json.loads(p.read_text())
    assert "browser_packet" in doc and "sensor_logger_payload" in doc


def test_committed_schema_is_current(tmp_path):
    committed = Path(__file__).resolve().parents[1] / "docs" / "STREAM_SCHEMA.json"
    assert committed.read_text() == export_schema(tmp_path / "s.json").read_text()
