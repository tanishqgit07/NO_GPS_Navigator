"""Milestone 4.6: one-command reproducibility (DET-01, 02, 04, 05). DET-03 lives in test_offline.py."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ("experiments/ablation_quick.csv", "experiments/ml_eval_quick.json", "models/speed_q_quick.npz",
             "docs/RESULTS_quick.md")
ENV1 = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}


def _all_quick(workdir: Path, seed: int) -> dict[str, str]:
    env = {**os.environ, **ENV1}
    subprocess.run([sys.executable, "-m", "abraxas", "all", "--quick", "--workdir", str(workdir), "--seed",
                    str(seed), "--workers", "2"], cwd=ROOT, env=env, check=True, capture_output=True, timeout=1800)
    return {a: hashlib.sha256((workdir / a).read_bytes()).hexdigest() for a in ARTIFACTS}


@pytest.mark.integration
def test_det01_det02_bit_identical_and_seed_sensitive(tmp_path):
    a = _all_quick(tmp_path / "a", 1)
    b = _all_quick(tmp_path / "b", 1)
    assert a == b, "same seed must give bit-identical artifacts"
    c = _all_quick(tmp_path / "c", 2)
    # The seed drives model training and its evaluation. The quick ablation streams use fixed test seeds, and the
    # 6-route quick model may have every prediction rejected by the gate (then R3 == R2), so the ablation CSV is
    # not required to change.
    assert c["models/speed_q_quick.npz"] != a["models/speed_q_quick.npz"]
    assert c["experiments/ml_eval_quick.json"] != a["experiments/ml_eval_quick.json"]


def test_det04_cli_help_and_exit_codes():
    ok = subprocess.run([sys.executable, "-m", "abraxas", "--help"], cwd=ROOT, capture_output=True, text=True)
    assert ok.returncode == 0 and "all" in ok.stdout and "report" in ok.stdout and "run" in ok.stdout
    bad = subprocess.run([sys.executable, "-m", "abraxas", "no-such-command"], cwd=ROOT, capture_output=True,
                         text=True)
    assert bad.returncode == 2 and "usage" in bad.stderr


@pytest.mark.integration
def test_det05_showcase_run(tmp_path):
    model = ROOT / "models" / "speed_q.npz"
    if not model.exists():
        pytest.skip("models/speed_q.npz missing: run `abraxas train --build`")
    r = subprocess.run([sys.executable, "-m", "abraxas", "run", "--scenario", "tunnel", "--seed", "42", "--blackout",
                        "60", "--plot", "--out", str(tmp_path)], cwd=ROOT, capture_output=True, text=True,
                       timeout=1800, env={**os.environ, **ENV1})
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("SIMULATION") and "R4 +map" in r.stdout
    assert (tmp_path / "showcase_tunnel_42_60s.png").stat().st_size > 50_000
