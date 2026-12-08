"""Deterministic four-panel showcase figures (Milestone 4.5). SIMULATION.

One fixed colour per rung everywhere (categorical slots in fixed order, validated palette), truth in the text ink,
thin marks, recessive grid. PNG bytes are deterministic within the pinned environment: Agg backend, fixed size and
DPI, DejaVu Sans, no software/date metadata.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from abraxas.eval.ablation import RUNG_NAMES  # noqa: E402

RUNG_COLORS = {0: "#257de0", 1: "#f47230", 2: "#00b894", 3: "#f2a600", 4: "#ee7fac"}
TRUTH = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
SHADE = "#efefef"
NOMINAL = {"cov_k1_outage": 0.3935, "cov_k2_outage": 0.8647, "cov_95_outage": 0.95}
FIGSIZE = (12.0, 9.0)
DPI = 110
MAP_RUNGS = (1, 2, 4)

RC = {"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TRUTH,
      "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
      "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.facecolor": "white",
      "figure.facecolor": "white", "svg.hashsalt": "abraxas", "path.simplify": False}


def _run_rungs(scenario: str, seed: int, outage_s: float, model):
    from abraxas.config import default_config
    from abraxas.fusion import FusionFlags, run_fusion_dataset
    from abraxas.sim.dataset import simulate

    cfg = default_config()
    ds, _ = simulate(scenario, seed, cfg, outage="controlled", outage_len=outage_s)
    res = {}
    have_model = model is not None and Path(model).exists()
    for r in MAP_RUNGS:
        if r >= 3 and not have_model:
            continue
        _, outs = run_fusion_dataset(ds, cfg, FusionFlags.rung(r), model=str(model) if r >= 3 else None,
                                     network=ds.network if r >= 4 else None)
        res[r] = outs
    return ds, res


def _cut(arr_t, t0, t1):
    return (arr_t >= t0) & (arr_t <= t1)


def showcase_figure(scenario: str, rows: list[dict], path: str | Path, model="models/speed_q.npz", seed: int = 42,
                    outage_s: float = 60.0) -> Path:
    ds, res = _run_rungs(scenario, seed, outage_s, model)
    o0, o1 = ds.meta["outage"]
    t0, t1 = max(0.0, o0 - 30.0), o1 + 30.0
    k_truth = np.arange(int(t0 * 100), min(int(t1 * 100), len(ds["t_imu"]) - 1))
    tp = ds["truth_p"]
    with plt.rc_context(RC):
        fig, axs = plt.subplots(2, 2, figsize=FIGSIZE, dpi=DPI)
        (a, b), (c, d) = axs

        # (a) map view
        for road in ds.network.roads:
            a.plot(road.centerline[:, 0], road.centerline[:, 1], color=GRID, lw=3.0, solid_capstyle="round",
                   zorder=0)
        a.plot(tp[k_truth, 0], tp[k_truth, 1], color=TRUTH, lw=2.0, label="truth", zorder=5)
        ko = np.arange(int(o0 * 100), int(o1 * 100))
        a.plot(tp[ko, 0], tp[ko, 1], color=TRUTH, lw=6.0, alpha=0.12, solid_capstyle="round", zorder=1,
               label="outage (truth)")
        for r, outs in res.items():
            t = np.array([o.t for o in outs])
            p = np.array([o.p_enu for o in outs])
            m = _cut(t, t0, t1)
            a.plot(p[m, 0], p[m, 1], color=RUNG_COLORS[r], lw=1.4, label=RUNG_NAMES[r], zorder=6 + r)
            if r == max(res):
                for o in outs:
                    if o0 <= o.t <= o1 and abs((o.t - o0) % 5.0) < 0.05:
                        w, h, ang = o.ellipse_95
                        a.add_patch(Ellipse((o.p_enu[0], o.p_enu[1]), 2 * w, 2 * h, angle=float(np.degrees(ang)),
                                            fill=False, lw=0.8, ec=RUNG_COLORS[r], zorder=4))
        # zoom on the outage and the first 15 s after it, where the rungs differ
        z0, z1 = o0 - 5.0, o1 + 15.0
        pts = [tp[int(z0 * 100):int(z1 * 100), :2]]
        for outs in res.values():
            t = np.array([o.t for o in outs])
            pts.append(np.array([o.p_enu[:2] for o in outs])[_cut(t, z0, z1)])
        span = np.vstack(pts)
        lo, hi = span.min(axis=0), span.max(axis=0)
        half = 0.5 * max(hi[0] - lo[0], hi[1] - lo[1]) + 15.0
        mid = 0.5 * (lo + hi)
        a.set_xlim(mid[0] - half, mid[0] + half)
        a.set_ylim(mid[1] - half, mid[1] + half)
        a.set_aspect("equal", adjustable="box")
        a.set_xlabel("East [m]")
        a.set_ylabel("North [m]")
        a.set_title(f"(a) {scenario}, seed {seed}: {outage_s:g} s outage + 15 s after\n"
                    f"{RUNG_NAMES[max(res)].split()[0]} 95 % ellipses every 5 s",
                    loc="left", fontsize=9)
        a.legend(loc="best", fontsize=8)

        # (b) horizontal error vs time with 2-sigma envelope
        b.axvspan(o0, o1, color=SHADE, zorder=0, lw=0)
        for r, outs in res.items():
            t = np.array([o.t for o in outs])
            m = _cut(t, t0, t1)
            p = np.array([o.p_enu for o in outs])[m]
            k = np.clip(np.round(t[m] * 100).astype(int), 0, len(tp) - 1)
            e = np.linalg.norm(p[:, :2] - tp[k, :2], axis=1)
            env = np.array([2.0 * np.sqrt(np.linalg.eigvalsh(o.P_pos[:2, :2]).max())
                            for o, mm in zip(outs, m, strict=True) if mm])
            b.plot(t[m], e, color=RUNG_COLORS[r], lw=1.6, label=f"{RUNG_NAMES[r]} error")
            b.plot(t[m], env, color=RUNG_COLORS[r], lw=0.9, ls=(0, (4, 3)), label=f"{RUNG_NAMES[r]} 2σ")
        b.set_yscale("log")
        b.set_xlabel("time [s] (shaded: GNSS outage)")
        b.set_ylabel("horizontal error [m]")
        b.set_title("(b) horizontal error and 2σ envelope 2·√λmax(P_EN)", loc="left", fontsize=9)
        b.legend(loc="upper left", fontsize=7, ncol=2)

        # (c) drift by rung over all test seeds of the scenario
        sel = [r for r in rows if r["world"] == "matched" and r["scenario"] == scenario and r["outage_s"] == outage_s]
        rungs = sorted({r["rung"] for r in sel})
        from abraxas.eval import metrics as M

        for i, rg in enumerate(rungs):
            v = np.array([r["drift_pct"] for r in sel if r["rung"] == rg], float)
            v = v[np.isfinite(v)]
            if not v.size:
                continue
            est, lo, hi = M.bootstrap_ci(v, seed=0, n=2000, stat=np.median)
            c.bar(i, est, width=0.62, color=RUNG_COLORS[rg], zorder=3)
            c.errorbar(i, est, yerr=[[est - lo], [hi - est]], color=TRUTH, lw=1.0, capsize=4, zorder=4)
            c.annotate(f"{est:.2f}", (i, hi), textcoords="offset points", xytext=(0, 4), ha="center",
                       fontsize=8, color=TRUTH)
        c.set_yscale("log")
        c.set_xticks(range(len(rungs)), [RUNG_NAMES[r].replace(" ", "\n", 1) for r in rungs], fontsize=8)
        c.set_ylabel("drift [% of distance in outage]")
        c.set_title(f"(c) drift, median [95 % CI], {len({r['seed'] for r in sel})} test seeds, {outage_s:g} s",
                    loc="left", fontsize=9)
        c.grid(axis="x", visible=False)

        # (d) calibration: observed vs nominal cone coverage
        keys = list(NOMINAL)
        xs = np.arange(len(keys))
        d.plot(xs, [NOMINAL[k] for k in keys], color=TRUTH, lw=0, marker="_", ms=26, mew=2.0, label="nominal",
               zorder=5)
        off = np.linspace(-0.24, 0.24, max(len(rungs), 1))
        for j, rg in enumerate(rungs):
            vals = [np.nanmean([r[k] for r in sel if r["rung"] == rg]) for k in keys]
            nis = np.nanmean([r["nis_gnss_mean"] for r in sel if r["rung"] == rg])
            d.plot(xs + off[j], vals, lw=0, marker="o", ms=7, color=RUNG_COLORS[rg], mec="white", mew=1.0,
                   label=f"{RUNG_NAMES[rg]} (GNSS NIS {nis:.2f}, expect 3)", zorder=6)
        d.set_xticks(xs, ["k = 1σ", "k = 2σ", "95 %"])
        d.set_ylim(0.0, 1.05)
        d.set_ylabel("fraction of outage epochs inside the ellipse")
        d.set_title("(d) calibration in the outage: observed vs nominal coverage", loc="left", fontsize=9)
        d.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=7, ncol=2)
        d.grid(axis="x", visible=False)

        fig.suptitle("SIMULATION — Abraxas DR showcase", fontsize=11, color=TRUTH, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=DPI, metadata={"Software": None})
        plt.close(fig)
    return path
