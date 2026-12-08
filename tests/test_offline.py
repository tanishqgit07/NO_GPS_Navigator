import socket

import pytest


def test_set09_offline_guard_blocks(no_network):
    with pytest.raises(RuntimeError):
        socket.create_connection(("example.com", 80))


@pytest.mark.integration
def test_det03_full_pipeline_offline(no_network, tmp_path):
    """`abraxas all --quick` in-process (workers=1, so the socket guard covers every stage)."""
    from abraxas.pipeline import run_all

    out = run_all(tmp_path, quick=True, seed=3, workers=1, log=lambda *_: None)
    assert out["report"].read_text(encoding="utf-8").count("SIMULATION") >= 1
