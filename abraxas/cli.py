"""Command-line entry point: ``abraxas <command>`` or ``python -m abraxas <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from abraxas import __version__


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


def _cmd_stream_schema(a: argparse.Namespace) -> int:
    from abraxas.io.schemas import export_schema

    print(f"wrote {export_schema(a.out)}")
    return 0


def _serve(a: argparse.Namespace, replay_path: str | None = None, speed: float | None = 1.0) -> int:
    import uvicorn

    from abraxas.io.certs import ensure_cert, lan_ipv4
    from abraxas.io.server import ServerConfig, create_app
    from abraxas.io.stream_receiver import MAX_MESSAGE_BYTES

    model = a.model if a.model and Path(a.model).exists() else None
    if a.model and model is None:
        print(f"model {a.model} not found: running without ML (HUD shows 'ML: off')", file=sys.stderr)
    scfg = ServerConfig(model_path=model, record_dir=None if a.no_record else a.record, replay_path=replay_path,
                        replay_speed=speed)
    app = create_app(scfg)
    scheme = "https" if a.ssl else "http"
    kw = {}
    if a.ssl:
        cert, key = ensure_cert(a.cert_dir)
        kw = {"ssl_certfile": str(cert), "ssl_keyfile": str(key)}
    hosts = lan_ipv4() if a.host == "0.0.0.0" else [a.host]
    hosts = hosts or ["127.0.0.1"]
    print("LIVE: reference is phone GNSS, not ground truth")
    for h in hosts:
        print(f"  phone:     {scheme}://{h}:{a.port}/mobile?token={scfg.token}")
    print(f"  dashboard: {scheme}://localhost:{a.port}/dashboard?token={scfg.token}")
    if a.ssl:
        print("  (self-signed certificate: accept the browser warning once on each device)")
    if replay_path:
        print(f"  replaying {replay_path} (no phone needed)")
    elif scfg.record_dir:
        print(f"  recording raw packets to {scfg.record_dir}/<session>.jsonl (gitignored)")
    sys.stdout.flush()
    uvicorn.run(app, host=a.host, port=a.port, workers=1, ws_max_size=MAX_MESSAGE_BYTES, log_level="warning",
                **kw)
    return 0


def _speed(v: str) -> float | None:
    return None if v == "max" else float(v)


def _cmd_stream(a: argparse.Namespace) -> int:
    return _serve(a, a.replay, _speed(a.speed))


def _cmd_replay(a: argparse.Namespace) -> int:
    if a.serve:
        return _serve(a, a.file, _speed(a.speed or "1"))
    from abraxas.io.session import StreamSession, replay

    model = a.model if a.model and Path(a.model).exists() else None
    s = StreamSession(model_path=model, label="REPLAY")
    summ = replay(a.file, s, _speed(a.speed or "max"))
    rows = summ.pop("blackout_errors")
    print(json.dumps(summ, indent=1))
    print(f"{len(rows)} withheld-GNSS epochs (reference=phone_gnss, not ground truth)")
    if a.summary:
        Path(a.summary).write_text(json.dumps({**summ, "blackout_errors": rows}, indent=1), encoding="utf-8")
    return 0


def _add_server_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--host", default="0.0.0.0")
    sp.add_argument("--port", type=int, default=8443)
    sp.add_argument("--ssl", action="store_true", help="HTTPS/WSS with a self-signed certificate (needed by phones)")
    sp.add_argument("--cert-dir", default="certs")
    sp.add_argument("--record", default="data/sessions", help="directory for raw session recordings")
    sp.add_argument("--no-record", action="store_true")
    sp.add_argument("--model", default="models/speed_q.npz", help="ML speed model (ML off if missing)")


def _cmd_export_cpp_constants(a: argparse.Namespace) -> int:
    from abraxas.io.cpp_export import export

    paths = export(Path(a.root), check=a.check)
    if a.check:
        if paths:
            print("generated C++ headers are stale: " + ", ".join(paths), file=sys.stderr)
            return 1
        print("C++ constant headers are up to date")
        return 0
    print("wrote " + ", ".join(paths))
    return 0


def _cmd_export_model_asset(a: argparse.Namespace) -> int:
    from abraxas.ml.asset import export_asset

    try:
        out = export_asset(Path(a.model), Path(a.out) if a.out else None)
    except (ValueError, FileNotFoundError) as e:
        print(f"cannot export {a.model}: {e}", file=sys.stderr)
        return 1
    print(f"wrote {out} ({out.stat().st_size} bytes; ABXM model asset for the C++ core / Android, SIMULATION-trained)")
    return 0


def _cmd_export_golden(a: argparse.Namespace) -> int:
    from abraxas.io.golden import export_golden
    from abraxas.io.golden_ml import export_golden_ml

    out = Path(a.out)
    diff = export_golden(out, check=a.check)
    ml = export_golden_ml(out / "ml", check=a.check)  # rung-3 / speed-model parity set (tests/golden/ml)
    if a.check:
        diff += [f"ml/{n}" for n in ml]
    if a.check:
        if diff:
            from abraxas.io.golden import numeric_mismatches
            from abraxas.io.golden_ml import numeric_mismatches as ml_numeric_mismatches

            bad = numeric_mismatches(Path(a.out)) + (ml_numeric_mismatches(Path(a.out) / "ml") if ml else [])
            if bad:
                print("golden files differ from a fresh export: " + "; ".join(bad[:10]), file=sys.stderr)
                return 1
            print(f"golden files in {a.out} are not byte-identical on this platform ({', '.join(diff)}) but match "
                  "numerically within 1e-6 relative, with identical modes and decisions (SIMULATION)")
            return 0
        print(f"golden files in {a.out} are reproduced byte-for-byte (SIMULATION)")
        return 0
    print(f"wrote golden parity files to {a.out} (SIMULATION)")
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

    sp = sub.add_parser("stream-schema", help="export the live stream packet JSON schemas")
    sp.add_argument("--out", default="docs/STREAM_SCHEMA.json")
    sp.set_defaults(func=_cmd_stream_schema)

    sp = sub.add_parser("stream", help="live phone stream server + cockpit HUD (LIVE, no ground truth)")
    _add_server_args(sp)
    sp.add_argument("--replay", default=None, help="drive the HUD from a recorded session instead of a phone")
    sp.add_argument("--speed", default="1", help="replay pacing factor, or 'max'")
    sp.set_defaults(func=_cmd_stream)

    sp = sub.add_parser("replay", help="replay a recorded session through the live code path")
    sp.add_argument("file")
    sp.add_argument("--speed", default=None, help="1 = real time, max = fastest (default max; 1 with --serve)")
    sp.add_argument("--serve", action="store_true", help="serve the HUD and drive it from the recording")
    sp.add_argument("--summary", default=None, help="write the session summary JSON here")
    _add_server_args(sp)
    sp.set_defaults(func=_cmd_replay)

    sp = sub.add_parser("export-cpp-constants", help="generate the C++ chi-square and config headers")
    sp.add_argument("--root", default=".", help="repository root")
    sp.add_argument("--check", action="store_true", help="fail if the committed headers are stale")
    sp.set_defaults(func=_cmd_export_cpp_constants)

    sp = sub.add_parser("export-golden", help="Python reference run for the C++/Android parity tests (SIMULATION)")
    sp.add_argument("--out", default="tests/golden")
    sp.add_argument("--check", action="store_true", help="regenerate in memory and compare byte-for-byte")
    sp.set_defaults(func=_cmd_export_golden)

    sp = sub.add_parser("export-model-asset", help="speed model .npz -> binary ABXM asset for the C++ core / Android")
    sp.add_argument("--model", default="models/speed_q.npz")
    sp.add_argument("--out", default=None, help="default: the model path with suffix .abxm")
    sp.set_defaults(func=_cmd_export_model_asset)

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
