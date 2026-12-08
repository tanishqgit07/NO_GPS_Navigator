"""Phase 6 (6.3): golden files for the Python <-> C++ parity harness (PAR-01, PAR-05, PAR-06)."""

import json
from pathlib import Path

import numpy as np
import pytest

from abraxas.io.golden import FILES, export_golden, hx, numeric_mismatches

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden"


def test_par01_regeneration_reproduces_golden_files():
    """Byte-identical on the machine that exported them; on another OS, libm/BLAS last-bit differences are allowed
    (numbers within 1e-6 relative), but modes, gate decisions and every non-numeric cell must match exactly."""
    diff = export_golden(GOLDEN, check=True)
    if diff:
        bad = numeric_mismatches(GOLDEN)
        assert bad == [], bad[:10]
        pytest.skip(f"not byte-identical on this platform ({', '.join(diff)}), numerically equal within tolerance")


def test_par06_fixture_size_budget():
    total = sum((GOLDEN / f).stat().st_size for f in FILES)
    assert total <= 1_000_000, f"tests/golden is {total} bytes"


def test_manifest_is_labelled_and_carries_tolerances():
    m = json.loads((GOLDEN / "manifest.json").read_text(encoding="utf-8"))
    assert m["label"] == "SIMULATION"
    assert m["discretization"] == "taylor"
    for k in ("ins_step_rel", "ins_run_rel", "state_rel", "P_rel", "atol"):
        assert m["tolerances"][k] > 0


@pytest.mark.parametrize("v", [0.0, -0.0, 5e-324, 2.2250738585072009e-308, 1e308, -2.5e-300, 0.1, 1 / 3])
def test_hex_format_is_exact(v):
    back = float.fromhex(hx(v))
    assert np.float64(back).view(np.uint64) == np.float64(v).view(np.uint64)


def test_par05_cpp_roundtrip_is_bit_identical():
    out = ROOT / "build" / "cpp" / "hexfloat_roundtrip.csv"
    if not out.exists():
        pytest.skip("run the C++ parity test first (ctest -R parity)")
    rows = [ln.split(",") for ln in out.read_text(encoding="utf-8").splitlines() if ln]
    assert rows
    for text, bits in rows:
        assert f"{np.float64(float.fromhex(text)).view(np.uint64):016x}" == bits


def test_par01_numeric_check_catches_real_changes(tmp_path):
    import shutil

    shutil.copytree(GOLDEN, tmp_path / "g")
    p = tmp_path / "g" / "states.csv"
    lines = p.read_text(encoding="utf-8").splitlines()
    i = next(k for k, ln in enumerate(lines) if ln and not ln.startswith("#") and "0x" in ln.split(",")[5])
    cells = lines[i].split(",")
    cells[5] = float.hex(float.fromhex(cells[5]) * (1 + 1e-4))
    lines[i] = ",".join(cells)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    bad = numeric_mismatches(tmp_path / "g")
    assert len(bad) == 1 and bad[0].startswith("states.csv:")
