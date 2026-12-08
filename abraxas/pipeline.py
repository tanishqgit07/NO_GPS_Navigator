"""One-command reproducible pipeline (Milestone 4.6): ``abraxas all`` and the ``abraxas run`` showcase.

``all`` = build ML datasets -> select + calibrate the speed model -> one test evaluation -> ablation -> report.
``--quick`` runs the same stages on a handful of routes so the whole chain can be checked in minutes (DET-01..03);
its outputs go to ``<workdir>/experiments/ablation_quick.csv`` and ``<workdir>/docs/RESULTS_quick.md`` and are
never mixed with the full results. Every stage is seeded; nothing reads the clock or the network.
"""

from __future__ import annotations

from pathlib import Path

from abraxas.config import SCENARIOS, AbraxasConfig, default_config

QUICK_ROUTES = {
    "train": [f"{sc}-{s:05d}" for sc in ("tunnel", "urban_canyon", "forest") for s in (0, 1)],
    "val": ["tunnel-00030", "urban_canyon-00035"],
    "test": ["tunnel-00040", "tunnel-00041"],
}
QUICK_GRID = [(0.1, 2)]
QUICK_GRID_N = (10, 20)


def run_all(workdir: str | Path = ".", quick: bool = False, seed: int = 0, workers: int | None = None,
            cfg: AbraxasConfig | None = None, rebuild: bool = False, plots: bool = True, log=print) -> dict:
    from abraxas.eval.ablation import run_ablation
    from abraxas.eval.report import generate
    from abraxas.ml import train as T

    cfg = cfg or default_config()
    wd = Path(workdir)
    data, models, exp, docs = wd / "data" / ("ml_quick" if quick else "ml"), wd / "models", wd / "experiments", \
        wd / "docs"
    model = models / ("speed_q_quick.npz" if quick else "speed_q.npz")

    # 1. datasets
    if quick:
        for split, routes in QUICK_ROUTES.items():
            d = T.build_split(split, cfg, routes=routes, workers=workers)
            T.verify_rows(d, cfg)
            T.save_split(d, data)
            log(f"[all] {split}: {len(d['y'])} rows from {len(routes)} routes (quick, SIMULATION)")
    elif rebuild or not all((data / f"{s}.npz").exists() for s in T.SPLITS):
        for s, d in T.build_all(data, cfg).items():
            log(f"[all] {s}: {len(d['y'])} rows from {len(d['routes'])} routes (SIMULATION)")
    else:
        log(f"[all] reusing datasets in {data} (pass --rebuild to regenerate)")

    # 2-3. model selection, calibration, single test evaluation
    tmp_out = models / "quick_tmp" if quick else models
    meta = T.train_and_select(data, tmp_out, cfg, seed=seed, final=True, workers=workers,
                              grid=QUICK_GRID if quick else None, grid_n=QUICK_GRID_N if quick else None)
    if quick:  # keep the quick model apart from the real one
        model.parent.mkdir(parents=True, exist_ok=True)
        (tmp_out / "speed_q.npz").replace(model)
        (tmp_out / "speed_q.meta.json").replace(model.with_suffix(".meta.json"))
        tmp_out.rmdir()
    ml_json = T.export_eval(meta, exp / ("ml_eval_quick.json" if quick else "ml_eval.json"), cfg)
    log(f"[all] model -> {model}; test evaluation -> {ml_json}")

    # 4. ablation
    p_rows, _ = run_ablation(exp, model, workers=workers, cfg=cfg, quick=quick)
    log(f"[all] ablation -> {p_rows}")

    # 5. report
    if quick:
        exp_q = exp / "quick_report"
        exp_q.mkdir(parents=True, exist_ok=True)
        (exp_q / "ablation.csv").write_bytes(p_rows.read_bytes())
        (exp_q / "ml_eval.json").write_bytes(ml_json.read_bytes())
        out = generate(exp_q, docs / "RESULTS_quick.md", fig_dir=None, model=model, plots=False)
    else:
        out = generate(exp, docs / "RESULTS.md", fig_dir=docs / "figures", model=model, plots=plots)
    log(f"[all] report -> {out} (SIMULATION)")
    return {"model": model, "ablation": p_rows, "ml_eval": ml_json, "report": out}


def run_showcase(scenario: str, seed: int, blackout_s: float, rungs=(0, 1, 2, 3, 4),
                 model: str | Path = "models/speed_q.npz", plot: bool = False, out_dir: str | Path = "data/showcase",
                 cfg: AbraxasConfig | None = None, log=print) -> list[dict]:
    """One stream, every requested rung, metrics printed with the SIMULATION label."""
    from abraxas.eval.ablation import RUNG_NAMES, run_job
    from abraxas.ml.train import _git_commit

    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}")
    cfg = cfg or default_config()
    rungs = tuple(rungs)
    if any(r >= 3 for r in rungs) and not Path(model).exists():
        log(f"[run] {model} missing: skipping rungs 3-4 (train with `abraxas train --build`)")
        rungs = tuple(r for r in rungs if r < 3)
    rows = run_job(("matched", scenario, float(blackout_s), int(seed), rungs, str(model), cfg.to_dict(),
                    _git_commit()))
    log(f"SIMULATION: {scenario}, seed {seed}, {blackout_s:g} s controlled GNSS blackout "
        f"({rows[0]['dist_outage_m']:.0f} m driven in it)")
    log(f"{'rung':<22}{'end err m':>10}{'drift %':>9}{'CEP95 m':>9}{'cov95':>7}{'TTR s':>7}")
    for r in rows:
        log(f"{RUNG_NAMES[r['rung']]:<22}{r['e_end_m']:>10.2f}{r['drift_pct']:>9.2f}{r['cep95_outage_m']:>9.2f}"
            f"{r['cov_95_outage']:>7.2f}{r['ttr_s']:>7.1f}")
    if plot:
        from abraxas.viz.plot import showcase_figure

        p = showcase_figure(scenario, rows, Path(out_dir) / f"showcase_{scenario}_{seed}_{blackout_s:g}s.png",
                            model=model, seed=seed, outage_s=float(blackout_s))
        log(f"[run] figure -> {p}")
    return rows

