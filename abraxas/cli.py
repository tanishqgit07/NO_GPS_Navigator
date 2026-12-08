"""Command-line entry point: ``abraxas <command>`` or ``python -m abraxas <command>``."""

from __future__ import annotations

import argparse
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="abraxas", description="Abraxas DR command-line interface")
    sub = p.add_subparsers(dest="command")

    sp = sub.add_parser("version", help="print the package version")
    sp.set_defaults(func=lambda _a: (print(__version__), 0)[1])

    sp = sub.add_parser("sim", help="simulate routes and sensor streams (SIMULATION datasets)")
    sp.add_argument("--scenario", choices=["tunnel", "underpass", "parking", "urban_canyon", "forest"])
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--outage", choices=["natural", "controlled", "none"], default="natural")
    sp.add_argument("--blackout", type=float, default=None, help="controlled blackout length [s]")
    sp.add_argument("--mismatch", action="store_true", help="perturb simulator noise vs. filter assumptions")
    sp.add_argument("--batch", action="store_true")
    sp.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    sp.add_argument("--out", default="data/sim")
    sp.set_defaults(func=_cmd_sim)

    for name, milestone in [("train", "3.4"), ("ablate", "4.4"), ("report", "4.5"), ("stream", "5.2")]:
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
