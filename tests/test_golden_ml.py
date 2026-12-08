"""ML speed stage (rung 3) golden files for the Python <-> C++ parity harness (tests/golden/ml)."""

import json
from pathlib import Path

import pytest

from abraxas.io.golden_ml import FILES, SIZE_BUDGET, export_golden_ml, numeric_mismatches
from abraxas.ml.asset import from_bytes

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden" / "ml"


def test_ml_golden_regeneration_is_byte_identical():
    """Byte-identical on the exporting machine. Elsewhere the fixture fit may differ in the last bits, so the trace is
    regenerated with the committed model and compared numerically (modes and decisions exactly)."""
    diff = export_golden_ml(GOLDEN, check=True)
    if diff:
        bad = numeric_mismatches(GOLDEN)
        assert bad == [], bad[:10]
        pytest.skip(f"not byte-identical on this platform ({', '.join(diff)}), "
                    "numerically equal with the committed model")


def test_ml_numeric_check_with_committed_model_is_exact_here():
    assert numeric_mismatches(GOLDEN) == []


def test_ml_numeric_check_catches_real_changes(tmp_path):
    for f in FILES:
        (tmp_path / f).write_bytes((GOLDEN / f).read_bytes())
    p = tmp_path / "ml.csv"
    lines = p.read_text(encoding="utf-8").splitlines()
    cells = lines[1].split(",")
    cells[2] = (float.fromhex(cells[2]) * 1.001).hex()  # q50 of the first prediction, 0.1 % off
    lines[1] = ",".join(cells)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    bad = numeric_mismatches(tmp_path)
    assert any(b.startswith("ml/ml.csv:2:") for b in bad), bad[:5]


def test_ml_golden_size_budget():
    total = sum((GOLDEN / f).stat().st_size for f in FILES)
    assert total <= SIZE_BUDGET, f"tests/golden/ml is {total} bytes"


def test_ml_manifest_is_labelled_and_exercises_the_gate():
    m = json.loads((GOLDEN / "manifest.json").read_text(encoding="utf-8"))
    assert m["label"] == "SIMULATION" and m["rung"] == 3
    assert "not the production model" in m["model"]["what"]
    assert m["n_ml"] > 10 and m["n_jitter_rows"] > 0
    assert sum(m["ml_decisions"].values()) == m["n_ml"]
    for k in ("feature_rel", "feature_atol", "state_rel", "P_rel", "atol", "ml_q_rel"):
        assert m["tolerances"][k] > 0


def test_golden_model_asset_round_trips():
    model = from_bytes((GOLDEN / "model.abxm").read_bytes())
    assert len(model.trees) == 3 and model.manifest_hash == "golden-fixture"
