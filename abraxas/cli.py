"""Command-line entry point: ``abraxas <command>`` or ``python -m abraxas <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from abraxas import __version__


def _not_implemented(milestone: str):
    def run(_args: argparse.Namespace) -> int:
        print(f"not implemented until Milestone {milestone}", file=sys.stderr)
        return 2

    return run


def _cmd_sim(a: argparse.Namespace) -> int:
    from abraxas.config import SCENARIOS, default_config
    from abraxas.sim.dataset import simulate

    cfg = default_config()
    out = Path(a.out)
    if a.batch:
        ev = cfg.eval
        ranges = {"train": ev.train_seeds, "val": ev.val_seeds, "test": ev.test_seeds}
        splits = list(ranges) if a.split == "all" else [a.split]
        n = 0
        for sp in splits:
            for scen in SCENARIOS:
                for seed in range(*ranges[sp]):
                    ds, _ = simulate(scen, seed, cfg, outage=a.outage, outage_len=a.blackout, mismatch=a.mismatch)
                    ds.save(out / sp)
                    n += 1
        print(f"wrote {n} SIMULATION datasets under {out}")
        return 0
    if not a.scenario:
        print("--scenario is required unless --batch is given", file=sys.stderr)
        return 2
    outage = a.outage if a.blackout is None or a.outage != "natural" else "controlled"
    ds, _ = simulate(a.scenario, a.seed, cfg, outage=outage, outage_len=a.blackout, mismatch=a.mismatch)
    path = ds.save(out)
    print(f"wrote {path} (label={ds.meta['label']}, duration={ds.meta['duration']:.1f}s)")
    return 0


def _cmd_train(a: argparse.Namespace) -> int:
    from abraxas.config import default_config
    from abraxas.ml import train as T

    cfg = default_config()
    data = Path(a.data)
    if a.build or a.build_only:
        res = T.build_all(data, cfg)
        for s, d in res.items():
            print(f"{s}: {len(d['y'])} rows from {len(d['routes'])} routes -> {data / (s + '.npz')} (SIMULATION)")
        if a.build_only:
            return 0
    try:
        meta = T.train_and_select(data, Path(a.out), cfg, seed=a.seed, final=a.final)
    except FileNotFoundError as e:
        print(f"error: {e}. Run `abraxas train --build-only` (or add --build).", file=sys.stderr)
        return 2
    print(json.dumps(meta["summary"], indent=1))
    if a.final:
        print(f"wrote {T.export_eval(meta, Path(a.exp) / 'ml_eval.json', cfg)} (SIMULATION)")
    return 0


def _cmd_ablate(a: argparse.Namespace) -> int:
    from abraxas.eval.ablation import AblationError, run_ablation
    from abraxas.ml.train import LeakageError

    rungs = tuple(int(x) for x in a.rungs.split(","))
    worlds = tuple(a.worlds.split(","))
    try:
        p, s = run_ablation(a.out, a.model, rungs=rungs, worlds=worlds, workers=a.workers, quick=a.quick)
    except (AblationError, LeakageError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"wrote {p} and {s} (SIMULATION)")
    return 0


def _cmd_report(a: argparse.Namespace) -> int:
    from abraxas.eval.report import ReportError, generate

    try:
        out = generate(a.exp, a.out, fig_dir=None if a.no_figures else a.figures, model=a.model,
                       plots=not a.no_figures)
    except ReportError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"wrote {out} (SIMULATION)")
    return 0


def _cmd_run(a: argparse.Namespace) -> int:
    from abraxas.pipeline import run_showcase

    rungs = tuple(int(x) for x in a.rungs.split(","))
    run_showcase(a.scenario, a.seed, a.blackout, rungs=rungs, model=a.model, plot=a.plot, out_dir=a.out)
    return 0


def _cmd_all(a: argparse.Namespace) -> int:
    from abraxas.eval.ablation import AblationError
    from abraxas.ml.train import LeakageError
    from abraxas.pipeline import run_all

    try:
        run_all(a.workdir, quick=a.quick, seed=a.seed, workers=a.workers, rebuild=a.rebuild,
                plots=not a.no_figures)
    except (AblationError, LeakageError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="abraxas", description="Abraxas DR command-line interface")
    sub = p.add_subparsers(dest="command")

    sp = sub.add_parser("version", help="print the package version")
    sp.set_defaults(func=lambda _a: (print(__version__), 0)[1])

    sp = sub.add_parser("sim", help="simulate routes and sensor streams (SIMULATION datasets)")
    sp.add_argument("--scenario", choices=["tunnel", "underpass", "parking", "urban_canyon", "forest"])
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--outage", choices=["natural", "controlled", "training", "none"], default="natural")
    sp.add_argument("--blackout", type=float, default=None, help="controlled blackout length [s]")
    sp.add_argument("--mismatch", action="store_true", help="perturb simulator noise vs. filter assumptions")
    sp.add_argument("--batch", action="store_true")
    sp.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    sp.add_argument("--out", default="data/sim")
    sp.set_defaults(func=_cmd_sim)

    sp = sub.add_parser("train", help="build ML datasets, select and calibrate the speed model (SIMULATION)")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--data", default="data/ml", help="dataset directory")
    sp.add_argument("--out", default="models", help="model output directory")
    sp.add_argument("--build", action="store_true", help="(re)build the datasets before training")
    sp.add_argument("--build-only", action="store_true", help="only build the train/val/test datasets")
    sp.add_argument("--final", action="store_true", help="also evaluate once on the test split")
    sp.add_argument("--exp", default="experiments", help="where --final writes ml_eval.json (committed)")
    sp.set_defaults(func=_cmd_train)

    sp = sub.add_parser("ablate", help="five-rung ablation ladder over the test split (SIMULATION)")
    sp.add_argument("--workers", type=int, default=None)
    sp.add_argument("--quick", action="store_true", help="1 scenario x 1 outage x 2 seeds")
    sp.add_argument("--rungs", default="0,1,2,3,4")
    sp.add_argument("--worlds", default="matched,mismatch")
    sp.add_argument("--model", default="models/speed_q.npz")
    sp.add_argument("--out", default="experiments")
    sp.set_defaults(func=_cmd_ablate)

    sp = sub.add_parser("report", help="regenerate docs/RESULTS.md and figures from experiments/ (SIMULATION)")
    sp.add_argument("--exp", default="experiments")
    sp.add_argument("--out", default="docs/RESULTS.md")
    sp.add_argument("--figures", default="docs/figures")
    sp.add_argument("--model", default="models/speed_q.npz", help="used to re-run the showcase streams")
    sp.add_argument("--no-figures", action="store_true")
    sp.set_defaults(func=_cmd_report)

    sp = sub.add_parser("run", help="one end-to-end showcase run over the ablation rungs (SIMULATION)")
    sp.add_argument("--scenario", default="tunnel", choices=["tunnel", "underpass", "parking", "urban_canyon",
                                                             "forest"])
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--blackout", type=float, default=60.0, help="controlled GNSS blackout [s]")
    sp.add_argument("--rungs", default="0,1,2,3,4")
    sp.add_argument("--model", default="models/speed_q.npz")
    sp.add_argument("--plot", action="store_true")
    sp.add_argument("--out", default="data/showcase", help="figure directory (gitignored)")
    sp.set_defaults(func=_cmd_run)

    sp = sub.add_parser("all", help="datasets -> model -> test evaluation -> ablation -> report (SIMULATION)")
    sp.add_argument("--quick", action="store_true", help="a few routes only; writes *_quick outputs")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--workers", type=int, default=None)
    sp.add_argument("--workdir", default=".")
    sp.add_argument("--rebuild", action="store_true", help="rebuild the full datasets even if present")
    sp.add_argument("--no-figures", action="store_true")
    sp.set_defaults(func=_cmd_all)

    for name, milestone in [("stream", "5.2")]:
        sp = sub.add_parser(name)
        sp.set_defaults(func=_not_implemented(milestone))
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
