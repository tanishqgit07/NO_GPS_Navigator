"""ML speed stage (rung 3) golden files for the Python <-> C++ parity harness (tests/golden/ml)."""

import json
from pathlib import Path

from abraxas.io.golden_ml import FILES, SIZE_BUDGET, export_golden_ml
from abraxas.ml.asset import from_bytes

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden" / "ml"


def test_ml_golden_regeneration_is_byte_identical():
    assert export_golden_ml(GOLDEN, check=True) == []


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
