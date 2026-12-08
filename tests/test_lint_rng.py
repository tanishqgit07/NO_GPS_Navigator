"""AST scan enforcing the single-seeded-Generator rule (G2)."""

from __future__ import annotations

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "abraxas"
BANNED_NP_RANDOM = {"seed", "rand", "randn", "randint", "normal", "uniform", "choice", "shuffle",
                    "permutation", "random", "random_sample", "standard_normal", "integers"}


def _attr_chain(node: ast.AST) -> list[str]:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return parts[::-1]


def scan_source(src: str, filename: str = "<src>") -> list[str]:
    tree = ast.parse(src, filename)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "random":
                    bad.append(f"{filename}:{node.lineno} import random")
        elif isinstance(node, ast.ImportFrom) and node.module == "random":
            bad.append(f"{filename}:{node.lineno} from random import")
        elif isinstance(node, ast.Call):
            chain = _attr_chain(node.func)
            if len(chain) >= 3 and chain[-3] in ("np", "numpy") and chain[-2] == "random":
                fn = chain[-1]
                if fn in BANNED_NP_RANDOM:
                    bad.append(f"{filename}:{node.lineno} np.random.{fn}")
                elif fn == "default_rng" and not node.args and not node.keywords:
                    bad.append(f"{filename}:{node.lineno} unseeded default_rng()")
                elif fn == "RandomState" and not filename.endswith("config.py"):
                    bad.append(f"{filename}:{node.lineno} RandomState outside config.py")
    return bad


def scan_package() -> list[str]:
    out = []
    for path in sorted(PKG.rglob("*.py")):
        out += scan_source(path.read_text(encoding="utf-8"), str(path))
    return out


def test_set04_scanner_catches_violation():
    src = "import numpy as np\nnp.random.seed(0)\nx = np.random.default_rng()\nimport random\n"
    assert len(scan_source(src)) == 3


def test_set05_package_clean():
    assert scan_package() == []
