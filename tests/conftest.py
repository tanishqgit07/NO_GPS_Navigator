"""Shared pytest fixtures."""

from __future__ import annotations

import socket

import pytest


@pytest.fixture
def no_network(monkeypatch):
    """Block every outbound socket connection (offline-first rule G1)."""

    def _blocked(*_a, **_k):
        raise RuntimeError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    yield


@pytest.fixture
def no_outbound_network(monkeypatch):
    """Block every non-loopback connection. For async servers: on Windows the asyncio event loop builds its
    self-pipe from a loopback ``socketpair``, which is not network access."""
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex

    def _loopback(addr) -> bool:
        host = addr[0] if isinstance(addr, tuple) else addr
        return host in ("127.0.0.1", "::1", "localhost")

    def _connect(self, addr, *a, **k):
        if not _loopback(addr):
            raise RuntimeError("network access attempted")
        return real_connect(self, addr, *a, **k)

    def _connect_ex(self, addr, *a, **k):
        if not _loopback(addr):
            raise RuntimeError("network access attempted")
        return real_connect_ex(self, addr, *a, **k)

    def _blocked(*_a, **_k):
        raise RuntimeError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", _connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _connect_ex)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    yield
