"""Executable checks of docs/MATH.md conventions and citation integrity."""

import re
from pathlib import Path

import numpy as np

from abraxas.frames import C_D2B_NOMINAL, G_N, dcm_from_hpr

ROOT = Path(__file__).resolve().parents[1]
MATH = ROOT / "docs" / "MATH.md"


def _sections() -> set[int]:
    return {int(m) for m in re.findall(r"^## §(\d+)", MATH.read_text(encoding="utf-8"), re.M)}


def check_citations(paths) -> list[str]:
    secs = _sections()
    bad = []
    for p in paths:
        for m in re.finditer(r"MATH\.md §(\d+)", Path(p).read_text(encoding="utf-8")):
            if int(m.group(1)) not in secs:
                bad.append(f"{p}: §{m.group(1)}")
    return bad


def test_con01_sections_present():
    assert set(range(1, 13)) <= _sections()


def test_con02_citations_resolve():
    files = list((ROOT / "abraxas").rglob("*.py")) + list((ROOT / "cpp").rglob("*.hpp"))
    assert check_citations(files) == []


def test_con03_worked_example():
    f_b = dcm_from_hpr(1.0, 0, 0).T @ (np.zeros(3) - G_N)
    assert np.allclose(C_D2B_NOMINAL.T @ f_b, [0, 9.80665, 0])
    assert np.allclose(C_D2B_NOMINAL, [[0, 0, -1], [1, 0, 0], [0, -1, 0]])


def test_con04_gravity_sign():
    assert G_N[2] == -9.80665


def test_con05_broken_citation_detected(tmp_path):
    p = tmp_path / "m.py"
    p.write_text('"""see MATH.md §99"""\n', encoding="utf-8")
    assert check_citations([p]) == [f"{p}: §99"]
