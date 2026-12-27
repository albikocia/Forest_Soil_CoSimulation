"""Step 4 - run gprMax on the models of step 3 and plot the radargrams.

    python 04_run_gprmax.py                  # all models in work/gprmax, all traces, CPU
    python 04_run_gprmax.py --jobs 4         # 4 traces at a time (per-trace models), threads split between them
    python 04_run_gprmax.py --gpu            # NVIDIA GPU (gprMax[cuda]); --opencl for OpenCL
    python 04_run_gprmax.py --max-traces 5   # quick test with the first 5 traces only
    python 04_run_gprmax.py --only traffic_2026-10-25 baseline_2026-10-25
    python 04_run_gprmax.py --plot-only      # only redraw the figures from finished runs

Writes per model work/gprmax/<scenario>_<date>/bscan.npz, and
  work/fig_bscans.png        every simulated B-scan (rows: scenario, columns: survey date)
  work/fig_bscan_effects.png water balance and compaction seen by the GPR
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from forestgpr import gpr, load_config, p  # noqa: E402

DATE_COLORS = ["#257de0", "#d55e00", "#191919", "#7f7f7f"]
T_SHOW = 30.0   # ns shown in the figures (all reflections of the 1.2 m deep model arrive before ~21 ns)


def run_models(work, args):
    extra = ("-gpu",) if args.gpu else ("-opencl",) if args.opencl else ()
    dirs = sorted(d for d in (work / "gprmax").iterdir() if d.is_dir() and (args.only is None or d.name in args.only))
    for d in dirs:
        info = json.loads((d / "info.json").read_text())
        n = min(info["n_traces"], args.max_traces or info["n_traces"])
        windowed = (d / "traces").is_dir()
        if windowed:      # one small model per trace (config gpr.window)
            stems = [d / "traces" / f"t{i:04d}" for i in range(1, n + 1)]
        else:             # the whole line in one model, moved n times
            stems = gpr.output_stems(d / "model.in", n)
        t0 = time.perf_counter()
        print(f"{d.name}: gprMax, {n} traces" + (" (one model per trace)" if windowed else
                                                  f", {info['cells'] / 1e6:.2f} M cells") + " ...", flush=True)
        if windowed:      # independent models: run --jobs of them at a time, CPU threads split between them
            threads = max(1, (os.cpu_count() or 1) // args.jobs)
            with ThreadPoolExecutor(args.jobs) as pool:
                list(pool.map(lambda st: gpr.run_gprmax(st.with_suffix(".in"), 1, extra, log=st.with_suffix(".log"),
                                                        threads=threads), stems))
        else:
            gpr.run_gprmax(d / "model.in", n, extra, log=d / "gprmax.log")
        info.update(runtime_s=time.perf_counter() - t0, traces_run=n, solver=extra[0] if extra else "cpu",
                    jobs=args.jobs if windowed else 1)
        (d / "info.json").write_text(json.dumps(info, indent=2))
        print(f"   {info['runtime_s']:.0f} s ({info['runtime_s'] / n:.1f} s per trace)", flush=True)
        data, dt = gpr.read_bscan(stems)
        np.savez_compressed(d / "bscan.npz", data=data, dt=dt)


def load_bscans(work):
    """{(scenario, date): (data[trace, time], dt)} for every finished model."""
    out = {}
    for f in sorted((work / "gprmax").glob("*/bscan.npz")):
        scen, date = f.parent.name.split("_", 1)
        z = np.load(f)
        out[(scen, date)] = (z["data"], float(z["dt"]))
    return out


MUTE_NS = 6.0   # display: the direct air/ground wave (first ~6 ns at 500 MHz) is muted


def gain(data, dt, power=2.0, mute_ns=MUTE_NS):
    """Display only: mute the direct wave (cosine taper over 1 ns), then t^power gain against
    spreading and attenuation. The simulated data in bscan.npz are left untouched."""
    t = (np.arange(data.shape[1]) + 1) * dt
    taper = np.clip((t * 1e9 - mute_ns) / 1.0, 0, 1)
    return data * (t / t.max()) ** power * (0.5 - 0.5 * np.cos(np.pi * taper))


def plot_bscans(bscans, spacing):
    """Every B-scan with the same processing and colour scale: rows scenario, columns date."""
    scens = sorted({s for s, _ in bscans})
    dates = sorted({d for _, d in bscans})
    g = {k: gain(*v) for k, v in bscans.items()}
    clip = np.percentile(np.abs(np.concatenate([x.ravel() for x in g.values()])), 99.0)
    fig, axs = plt.subplots(len(scens), len(dates), figsize=(7.0, 1.0 + 2.0 * len(scens)), squeeze=False,
                            sharex=True, sharey=True, constrained_layout=True)
    for i, sc in enumerate(scens):
        for j, da in enumerate(dates):
            ax = axs[i, j]
            if j == 0:
                ax.set_ylabel(f"{sc}\ntwo-way time [ns]")
            if i == 0:
                ax.set_title(f"survey {da}", loc="left")
            if i == len(scens) - 1:
                ax.set_xlabel("distance along line [m]")
            if (sc, da) not in g:
                ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", va="center")
                continue
            data, dt = bscans[(sc, da)]
            im = ax.imshow(g[(sc, da)].T, aspect="auto", cmap="RdBu_r", vmin=-clip, vmax=clip, interpolation="none",
                           extent=[0, (data.shape[0] - 1) * spacing, data.shape[1] * dt * 1e9, 0])
    axs[0, 0].set_ylim(T_SHOW, 0)
    fig.colorbar(im, ax=axs, shrink=0.8, label=f"E$_z$ (muted < {MUTE_NS:g} ns, t$^2$ gain) [a.u.]", ticks=[])
    return fig


def plot_effects(bscans, work, cfg):
    """a: SPHY water profile per date; b: laterally averaged trace per date; c: traffic - baseline."""
    gc, so = cfg["gpr"], cfg["soil"]
    dates = sorted({d for s, d in bscans if s == "baseline"})
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 3.2), gridspec_kw=dict(width_ratios=[0.8, 0.8, 1.6]),
                            constrained_layout=True)
    a, b, c = axs
    t_end = T_SHOW                                                    # ns shown in b and c
    for k, da in enumerate(dates):
        col = pd.read_csv(work / "gprmax" / f"baseline_{da}" / "columns.csv")
        col = col[~col.in_track]
        mid = col.s0.unique()[len(col.s0.unique()) // 2]               # the column in the middle of the line
        sl = col[col.s0 == mid].sort_values("top_mm")
        z = np.r_[sl.top_mm.to_numpy(), sl.bottom_mm.to_numpy()[-1]] / 1000
        a.stairs(sl.theta.to_numpy(), z, orientation="horizontal", baseline=None, color=DATE_COLORS[k], lw=1.4, label=da)
        data, dt = bscans[("baseline", da)]
        t = np.arange(data.shape[1]) * dt * 1e9
        t_end = min(t_end, t[-1])
        b.plot(gain(data, dt).mean(axis=0), t, color=DATE_COLORS[k], lw=1.0, label=da)
    a.axhline(so["root_depth_mm"] / 1000, color="#7f7f7f", lw=0.6, ls=":")
    a.set_ylim(gc["depth"], 0)
    a.set_xlabel("water content [-]")
    a.set_ylabel("depth [m]")
    a.set_title("SPHY soil water", loc="left")
    a.legend(loc="lower left", frameon=False)
    b.set_ylim(t_end, 0)
    b.set_xlabel("mean E$_z$, gained [a.u.]")
    b.set_ylabel("two-way time [ns]")
    b.set_title("Line-averaged trace", loc="left")
    b.set_xticks([])
    last = dates[-1] if dates else None
    if last and ("traffic", last) in bscans:
        data_b, dt = bscans[("baseline", last)]
        data_t, _ = bscans[("traffic", last)]
        n = min(data_b.shape[1], data_t.shape[1])       # same dt; the time windows can differ slightly
        data_b, data_t = data_b[:, :n], data_t[:, :n]
        diff, ref = gain(data_t - data_b, dt), gain(data_b, dt)
        lim = np.percentile(np.abs(ref), 99.0) / 2
        sp = gc["trace_spacing"]
        c.imshow(diff.T, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="none",
                 extent=[0, (data_b.shape[0] - 1) * sp, data_b.shape[1] * dt * 1e9, 0])
        cols = pd.read_csv(work / "gprmax" / f"traffic_{last}" / "columns.csv")
        tr = cols.loc[cols.in_track, ["s0", "s1"]].drop_duplicates().to_numpy()
        for s0, s1 in tr:
            c.axvspan(s0, s1, ymin=0.97, ymax=1.0, color="#191919", lw=0)
        if len(tr):
            c.text(tr.max() + 0.3, 0.4, "wheel tracks", va="top", fontsize="small")
        c.set_ylim(t_end, 0)
        c.set_xlabel("distance along line [m]")
        c.set_ylabel("two-way time [ns]")
        c.set_title(f"Traffic − baseline, {last}", loc="left")
    else:
        c.axis("off")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--opencl", action="store_true")
    ap.add_argument("--max-traces", type=int, default=None)
    ap.add_argument("--only", nargs="*", default=None, help="model folders to run, e.g. traffic_2026-10-25")
    ap.add_argument("--jobs", type=int, default=1, help="traces run at the same time (per-trace models only)")
    ap.add_argument("--plot-only", action="store_true", help="skip running, only plot existing outputs")
    args = ap.parse_args()
    cfg = load_config()
    work = p(cfg["work_dir"])
    if not args.plot_only:
        run_models(work, args)
    bscans = load_bscans(work)
    if bscans:
        plot_bscans(bscans, cfg["gpr"]["trace_spacing"]).savefig(work / "fig_bscans.png", dpi=200, bbox_inches="tight")
        plot_effects(bscans, work, cfg).savefig(work / "fig_bscan_effects.png", dpi=200, bbox_inches="tight")
        print("written", work / "fig_bscans.png", work / "fig_bscan_effects.png")


if __name__ == "__main__":
    main()
