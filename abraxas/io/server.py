"""Local HTTPS/WSS stream server: phone page, cockpit HUD, sensor ingest (Milestones 5.2, 5.4, 5.5).

Endpoints (all except ``/healthz`` need the per-start session token, as ``?token=`` or the cookie set when a
page is loaded with a valid token):

- ``GET /``, ``GET /mobile``, ``GET /dashboard``, ``GET /static/...``
- ``WS /ws/sensor`` (phone -> server), ``WS /ws/dashboard`` (server -> HUD at <= 10 Hz; HUD -> server
  ``{"cmd": "blackout", "on": bool}``), ``POST /sensor`` (Sensor Logger HTTP push), ``GET /healthz``.

Run with a single uvicorn worker and no ``--reload``: the session lives in memory.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from abraxas.config import AbraxasConfig, default_config
from abraxas.io.session import LIVE_LABEL, StreamSession, apply_record, iter_recording
from abraxas.io.stream_receiver import MAX_MESSAGE_BYTES, PacketError

log = logging.getLogger(__name__)
STATIC = Path(__file__).resolve().parent / "static"
COOKIE = "abraxas_token"
POLICY_VIOLATION = 1008
TRACK_MAX = 5000


@dataclass
class ServerConfig:
    token: str = field(default_factory=lambda: secrets.token_urlsafe(16))
    model_path: str | None = None
    record_dir: str | None = None
    max_phone_sessions: int = 1
    max_msgs_per_s: int = 200
    dashboard_hz: float = 10.0
    replay_path: str | None = None
    replay_speed: float | None = 1.0  # None: as fast as possible
    cfg: AbraxasConfig = field(default_factory=default_config)


class DashFeed:
    """Per-dashboard aggregation so each HUD gets at most ``dashboard_hz`` frames, with no lost track points."""

    def __init__(self):
        self.track: list[list[float]] = []
        self.gnss: list[dict] = []
        self.nav: dict | None = None
        self.events: list[dict] = []
        self.dirty = asyncio.Event()

    def push(self, msg: dict) -> None:
        t = msg.get("type")
        if t == "nav":
            if msg.get("lat") is not None:
                self.track.append([msg["lat"], msg["lon"]])
            self.nav = msg
        elif t == "gnss":
            self.gnss.append(msg)
        else:
            self.events.append(msg)

    def take(self) -> dict | None:
        if not (self.track or self.gnss or self.nav or self.events):
            return None
        f = {"type": "frame", "track": self.track, "gnss": self.gnss, "nav": self.nav, "events": self.events}
        self.track, self.gnss, self.nav, self.events = [], [], None, []
        return f


class Hub:
    def __init__(self, scfg: ServerConfig):
        self.scfg = scfg
        self.feeds: set[DashFeed] = set()
        self.phones = 0
        self.session_id = time.strftime("%Y%m%dT%H%M%S") + "-" + secrets.token_hex(3)
        self._session: StreamSession | None = None
        self.history: deque[list[float]] = deque(maxlen=TRACK_MAX)  # for dashboards that join late
        self.gnss_history: deque[dict] = deque(maxlen=3000)
        self.replay_task: asyncio.Task | None = None

    @property
    def session(self) -> StreamSession:
        if self._session is None:
            s = self.scfg
            rec = Path(s.record_dir) / f"{self.session_id}.jsonl" if s.record_dir and not s.replay_path else None
            label = "REPLAY" if s.replay_path else "LIVE"
            self._session = StreamSession(s.cfg, s.model_path, rec, label=label)
            self._session.listeners.append(self.broadcast)
        return self._session

    def broadcast(self, msg: dict) -> None:
        if msg.get("type") == "nav" and msg.get("lat") is not None:
            self.history.append([msg["lat"], msg["lon"]])
        elif msg.get("type") == "gnss":
            self.gnss_history.append(msg)
        for f in list(self.feeds):
            f.push(msg)

    def check(self, token: str | None) -> bool:
        return bool(token) and secrets.compare_digest(str(token), self.scfg.token)


def _token(req: Request | WebSocket) -> str | None:
    return req.query_params.get("token") or req.cookies.get(COOKIE)


class _RateLimiter:
    def __init__(self, per_s: int):
        self.per_s = per_s
        self._t: deque[float] = deque()
        self.dropped = 0
        self._warned = -1.0

    def allow(self, now: float) -> bool:
        while self._t and self._t[0] <= now - 1.0:
            self._t.popleft()
        if len(self._t) >= self.per_s:
            self.dropped += 1
            return False
        self._t.append(now)
        return True

    def should_warn(self, now: float) -> bool:
        if now - self._warned >= 1.0:
            self._warned = now
            return True
        return False


def create_app(scfg: ServerConfig | None = None) -> FastAPI:
    scfg = scfg or ServerConfig()
    hub = Hub(scfg)

    @asynccontextmanager
    async def lifespan(_app):
        if scfg.replay_path:
            hub.replay_task = asyncio.create_task(_replay_loop(hub))
        yield
        if hub.replay_task:
            hub.replay_task.cancel()

    app = FastAPI(title="Abraxas DR live stream", docs_url=None, redoc_url=None, openapi_url=None,
                  lifespan=lifespan)
    app.state.hub = hub

    @app.middleware("http")
    async def _auth(request: Request, call_next):
        if request.url.path != "/healthz" and not hub.check(_token(request)):
            return JSONResponse({"detail": "missing or invalid token"}, status_code=403)
        resp = await call_next(request)
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        return resp

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def page(name: str, request: Request) -> Response:
        resp = HTMLResponse((STATIC / name).read_text(encoding="utf-8"))
        resp.set_cookie(COOKIE, scfg.token, httponly=True, samesite="strict",
                        secure=request.url.scheme == "https")
        return resp

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    @app.get("/")
    async def index(request: Request):
        return page("index.html", request)

    @app.get("/mobile")
    async def mobile(request: Request):
        return page("mobile.html", request)

    @app.get("/dashboard")
    async def dashboard(request: Request):
        return page("dashboard.html", request)

    @app.post("/sensor")
    async def sensor_post(request: Request):
        n = int(request.headers.get("content-length") or 0)
        if n > MAX_MESSAGE_BYTES:
            hub.session.rx.counters["rejected_oversize"] += 1
            return JSONResponse({"ok": False, "detail": "payload too large"}, status_code=413)
        body = await request.body()
        s = hub.session
        before = s.rx.counters["accepted_imu"] + s.rx.counters["accepted_gnss"]
        try:
            s.handle_raw(body, src="sensorlogger")
        except PacketError as e:
            return JSONResponse({"ok": False, "detail": str(e)}, status_code=400)
        after = s.rx.counters["accepted_imu"] + s.rx.counters["accepted_gnss"]
        return {"ok": True, "events": after - before}

    @app.websocket("/ws/sensor")
    async def ws_sensor(ws: WebSocket):
        if not hub.check(_token(ws)):
            await ws.close(code=POLICY_VIOLATION)
            return
        if hub.phones >= scfg.max_phone_sessions or scfg.replay_path:
            await ws.close(code=POLICY_VIOLATION, reason="another phone session is active")
            return
        await ws.accept()
        hub.phones += 1
        s = hub.session
        rl = _RateLimiter(scfg.max_msgs_per_s)
        last_stat = 0.0
        try:
            while True:
                m = await ws.receive()
                if m["type"] == "websocket.disconnect":
                    break
                raw = m.get("text") if m.get("text") is not None else m.get("bytes")
                now = time.monotonic()
                if raw is None:
                    continue
                if not rl.allow(now):
                    s.rx.counters["rate_limited"] += 1
                    if rl.should_warn(now):
                        log.warning("phone exceeds %d msgs/s; dropping", scfg.max_msgs_per_s)
                        await ws.send_json({"type": "warning", "detail": "rate limit exceeded; messages dropped",
                                            "dropped": rl.dropped})
                    continue
                try:
                    s.handle_raw(raw, src="ws")
                except PacketError as e:
                    await ws.send_json({"type": "error", "detail": str(e)[:300]})
                if now - last_stat >= 1.0:
                    last_stat = now
                    st = s.status()
                    await ws.send_json({"type": "server_stats", "imu_hz": st["imu_hz"], "gnss_hz": st["gnss_hz"],
                                        "mode": st["mode"], "accel_sign": st["accel_sign"],
                                        "counters": st["counters"]})
        except WebSocketDisconnect:
            pass
        finally:
            hub.phones -= 1

    @app.websocket("/ws/dashboard")
    async def ws_dashboard(ws: WebSocket):
        if not hub.check(_token(ws)):
            await ws.close(code=POLICY_VIOLATION)
            return
        await ws.accept()
        feed = DashFeed()
        hub.feeds.add(feed)
        s = hub.session
        await ws.send_json({"type": "hello", "label": LIVE_LABEL, "source": s.label, "ml": s.ml_status,
                            "history": list(hub.history),
                            "gnss_history": list(hub.gnss_history), "status": s.status(),
                            "nav": s.nav_payload(s.last_output) if s.last_output else None})

        async def sender():
            period = 1.0 / scfg.dashboard_hz
            last_status = 0.0
            while True:
                await asyncio.sleep(period)
                f = feed.take()
                now = time.monotonic()
                if f is not None:
                    await ws.send_json(f)
                if now - last_status >= 1.0:
                    last_status = now
                    await ws.send_json(s.status())

        task = asyncio.create_task(sender())
        try:
            while True:
                txt = await ws.receive_text()
                if len(txt) > 4096:
                    continue
                try:
                    msg = json.loads(txt)
                except ValueError:
                    await ws.send_json({"type": "error", "detail": "malformed JSON"})
                    continue
                if isinstance(msg, dict) and msg.get("cmd") == "blackout" and isinstance(msg.get("on"), bool):
                    s.set_blackout(msg["on"])
                else:
                    await ws.send_json({"type": "error", "detail": "unknown command"})
        except WebSocketDisconnect:
            pass
        finally:
            task.cancel()
            hub.feeds.discard(feed)

    return app


async def _replay_loop(hub: Hub) -> None:
    """Drive the HUD from a recording (demo without a phone). Paced by the recorded receive times."""
    s = hub.session
    speed = hub.scfg.replay_speed
    prev = None
    for rec in iter_recording(hub.scfg.replay_path, s.rx.counters):
        if speed and prev is not None and "rx" in rec:
            await asyncio.sleep(max(0.0, (rec["rx"] - prev) / speed))
        elif not speed:
            await asyncio.sleep(0)
        prev = rec.get("rx", prev)
        apply_record(s, rec)
    s.finish()
    hub.broadcast({"type": "replay_done", "summary": s.summary()})
