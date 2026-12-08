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
