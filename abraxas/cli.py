"""Command-line entry point: ``abraxas <command>`` or ``python -m abraxas <command>``."""

from __future__ import annotations

import argparse
import sys

from abraxas import __version__

_PENDING = {}


def _not_implemented(milestone: str):
    def run(_args: argparse.Namespace) -> int:
        print(f"not implemented until Milestone {milestone}", file=sys.stderr)
        return 2

    return run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="abraxas", description="Abraxas DR command-line interface")
    sub = p.add_subparsers(dest="command")

    sp = sub.add_parser("version", help="print the package version")
    sp.set_defaults(func=lambda _a: (print(__version__), 0)[1])

    for name, milestone in [("sim", "1.6"), ("train", "3.4"), ("ablate", "4.4"), ("report", "4.5"),
                            ("stream", "5.2")]:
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
