"""Phase 6 (6.1): the C++ constant headers are generated, never typed by hand (CPP-05)."""

from pathlib import Path

import pytest
from scipy.stats import chi2

from abraxas.io.cpp_export import CHI2_DOFS, CHI2_PROBS, export, generated_headers, hexlit

ROOT = Path(__file__).resolve().parents[1]


def test_cpp05_generated_headers_match_committed():
    assert export(ROOT, check=True) == []


def test_chi2_table_holds_exact_scipy_values():
    text = generated_headers()["chi2_table.hpp"]
    for p in CHI2_PROBS:
        for m in CHI2_DOFS:
            assert hexlit(chi2.ppf(p, m)) in text


def test_hex_literals_round_trip():
    for v in (0.0, -0.0, 1e-300, 0.1, 9.80665, 1e308):
        assert float.fromhex(hexlit(v)) == v


def test_unsupported_config_is_refused(monkeypatch):
    import abraxas.io.cpp_export as ce
    from abraxas.config import default_config

    cfg = default_config().replace(eskf__discretization="van_loan")
    monkeypatch.setattr(ce, "default_config", lambda: cfg)
    with pytest.raises(ValueError, match="taylor"):
        ce.generated_headers()
