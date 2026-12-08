"""Milestone 4.5: generated results report and figures (REP-01..08)."""

import hashlib
import shutil
from pathlib import Path

import pytest

from abraxas.eval.ablation import read_csv
from abraxas.eval.report import BANNER, ReportError, generate, render

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
DOC = ROOT / "docs" / "RESULTS.md"
needs_results = pytest.mark.skipif(not (EXP / "ablation.csv").exists() or not DOC.exists(),
                                   reason="committed ablation.csv / RESULTS.md not present")


def _regen(tmp_path, exp=EXP):
    return generate(exp, tmp_path / "RESULTS.md", fig_dir=tmp_path / "figures", plots=False).read_bytes()


@needs_results
def test_rep01_regenerates_identically(tmp_path):
    assert _regen(tmp_path) == DOC.read_bytes(), "docs/RESULTS.md differs from `abraxas report` output"


@needs_results
def test_rep02_hand_edit_detected(tmp_path):
    exp = tmp_path / "exp"
    shutil.copytree(EXP, exp)
    csv = exp / "ablation.csv"
    lines = csv.read_text(encoding="utf-8").splitlines(keepends=True)
    cols = lines[0].split(",")
    j = cols.index("e_end_m")
    row = lines[1].split(",")
    row[j] = str(float(row[j]) + 1.0)
    lines[1] = ",".join(row)
    csv.write_text("".join(lines), encoding="utf-8", newline="")
    assert _regen(tmp_path, exp) != DOC.read_bytes()


@needs_results
def test_rep03_banner_on_top():
    lines = DOC.read_text(encoding="utf-8").splitlines()
    assert BANNER in lines[:4] and "SIMULATION" in lines[2]


def _toy_rows(delta2):
    rows = []
    for s in range(10):
        for rung, e in ((0, 100.0 + s), (1, 20.0 + s), (2, 20.0 + s + delta2 * (1 if s % 2 else -1))):
            r = {"world": "matched", "rung": rung, "scenario": "tunnel", "outage_s": 60.0, "seed": s,
                 "git_commit": "x", "config_hash": "y"}
            for m in ("e_end_m", "drift_pct", "cep50_outage_m", "cep95_outage_m", "ate_route_m",
                      "course_rmse_outage_deg", "ttr_s", "nis_gnss_mean", "cov_95_outage"):
                r[m] = e
            rows.append(r)
    return rows


def test_rep04_claims_rule():
    md = render(_toy_rows(0.5))
    line_r2 = next(x for x in md.splitlines() if "R1 → R2 | end-of-outage error" in x)
    line_r1 = next(x for x in md.splitlines() if "R0 → R1 | end-of-outage error" in x)
    assert line_r2.endswith("| no significant difference measured |")
    assert line_r1.endswith("| improves |")


@pytest.mark.slow
def test_rep05_06_figures_render_deterministically(tmp_path):
    from abraxas.viz.plot import showcase_figure

    rows = read_csv(EXP / "ablation.csv") if (EXP / "ablation.csv").exists() else _toy_rows(0.0)
    model = ROOT / "models" / "speed_q.npz"
    a = showcase_figure("tunnel", rows, tmp_path / "a.png", model=model)
    b = showcase_figure("tunnel", rows, tmp_path / "b.png", model=model)
    assert a.stat().st_size > 50_000
    assert a.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert hashlib.sha256(a.read_bytes()).hexdigest() == hashlib.sha256(b.read_bytes()).hexdigest()


def test_rep07_missing_csv(tmp_path):
    with pytest.raises(ReportError, match="abraxas ablate"):
        generate(tmp_path, tmp_path / "R.md", plots=False)


def test_rep08_offline(no_network, tmp_path):
    exp = tmp_path / "e"
    exp.mkdir()
    from abraxas.eval.ablation import COLUMNS, to_csv

    rows = _toy_rows(1.0)
    for r in rows:
        r.update(scenario="tunnel", route_id="tunnel-00000", stream_hash="h", label="SIMULATION")
    (exp / "ablation.csv").write_text(to_csv(rows, COLUMNS), encoding="utf-8", newline="")
    md = generate(exp, tmp_path / "R.md", fig_dir=None, plots=False).read_text(encoding="utf-8")
    assert md.startswith("# Abraxas DR") and "Known limitations" in md
