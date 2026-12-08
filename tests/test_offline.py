import socket

import pytest


def test_set09_offline_guard_blocks(no_network):
    with pytest.raises(RuntimeError):
        socket.create_connection(("example.com", 80))
