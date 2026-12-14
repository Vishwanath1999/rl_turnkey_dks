"""Re-plot the data panels of the paper from the CSV files in this folder.

Usage
-----
    python plot_figures.py            # draw every figure
    python plot_figures.py fig4       # draw one figure (fig1, fig2b, fig3, fig4, figS_aimd, figS_failure)
    python plot_figures.py fig3 --save  # also write plots/fig3.pdf and plots/fig3.png

or from Python:
    import plot_figures as pf
    pf.fig3()

Everything is read from the CSV files that sit next to this script; no raw lab data is needed.
Experimental-setup drawings (schematics) are not data plots and are not included.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.patches import Rectangle, ConnectionPatch

D = Path(__file__).resolve().parent
RED, BLUE, GREEN = "#c0392b", "#1f77b4", "#2ca02c"
C_BASE = ["#9ecae1", "#6baed6", "#3182bd"]
C_AIMD, C_RL = "#8c6bb1", "#2ca02c"
C_PASS, C_F1, C_F2 = "#2ca02c", "#d64541", "#E69F00"

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    return pd.read_csv(D / name)


def kv(name):
    t = load(name)
    return dict(zip(t["key"], t["value"]))


def _finish(fig, name, save):
    fig.tight_layout()
    if save:
        (D / "plots").mkdir(exist_ok=True)
        fig.savefig(D / "plots" / f"{name}.pdf"); fig.savefig(D / "plots" / f"{name}.png", dpi=200)
    return fig


# --------------------------------------------------------------------------- Fig. 1(b),(c)
def fig1(save=False):
    cal, sp, mk, fp = load("fig1b_calibration_scan.csv"), load("fig1c_osa_spectra.csv"), kv("fig1b_markers.csv"), kv("fig1c_dks_fit_params.csv")
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.05], hspace=0.5)
    top = gs[0].subgridspec(1, 3, width_ratios=[1, 1, 1.5], wspace=0.3)
    for i, (key, name) in enumerate([("cw_dBm", "CW"), ("mi_dBm", "MI"), ("dks_dBm", "DKS")]):
        ax = fig.add_subplot(top[0, i])
        ax.plot(sp["wavelength_nm"], sp[key], color="#1f3b73", lw=1.2)
        if name == "DKS":
            b = (sp["wavelength_nm"] >= fp["filter_band_lo_nm"]) & (sp["wavelength_nm"] <= fp["filter_band_hi_nm"])
            ax.axvspan(fp["filter_band_lo_nm"], fp["filter_band_hi_nm"], color="orange", alpha=0.15)
            ax.plot(sp["wavelength_nm"][b], sp[key][b], color="darkorange", lw=2)
            ax.plot(sp["wavelength_nm"], sp["dks_sech2_fit_dBm"], "--", color="crimson", lw=2,
                    label=rf"sech$^2$ fit ($R^2$={fp['r_squared_comb_teeth']:.2f})")
            ax.legend(fontsize=8, loc="upper right")
        ax.set(title=name, xlabel="Wavelength (nm)", ylabel="Power (dBm)", xlim=(1350, 1750))
        ax.set_ylim(np.percentile(sp[key], 0.5) - 6, sp[key].max() + 10)
    ax = fig.add_subplot(gs[1]); ax2 = ax.twinx()
    ax.plot(cal["pump_scan_voltage_V"], cal["v_pd1_norm"], color="tab:blue", label="V$_{PD1}$")
    ax2.plot(cal["pump_scan_voltage_V"], cal["v_pd2_norm"], color="tab:green", label="V$_{PD2}$")
    ax.set_xlim(mk["scan_start_voltage_V"], mk["scan_stop_voltage_V"])
    ax.imshow(np.linspace(0, 1, 256).reshape(1, -1), aspect="auto", cmap="coolwarm", alpha=0.2,
              extent=[mk["scan_start_voltage_V"], mk["scan_stop_voltage_V"], *ax.get_ylim()])
    ax.set_xlabel("Pump scan voltage (V)  [decreasing = blue to red detuning]")
    ax.set_ylabel("Filtered comb power (a.u.)", color="tab:blue"); ax2.set_ylabel("Transmission power (a.u.)", color="tab:green")
    ax.axvline(mk["zero_detuning_scan_voltage_V"], color="k", ls=":", lw=1)
    ax.legend([ax.lines[0], ax2.lines[0]], ["V$_{PD1}$", "V$_{PD2}$"], loc="center right")
    return _finish(fig, "fig1", save)


# --------------------------------------------------------------------------- Fig. 2(b)
def fig2b(save=False):
    r, s = load("fig2b_representative_run.csv"), load("fig2b_osa_spectra.csv")
    fig, ax = plt.subplots(figsize=(12, 4.5)); ax2 = ax.twinx()
    ax.plot(r["time_s"], r["scan_voltage_V"], color=RED, lw=1.8); ax2.plot(r["time_s"], r["reward_smooth"], color=BLUE, lw=1.8)
    t = r.groupby("phase")["time_s"].agg(["min", "max"])
    ax.axvspan(0, t.loc["hunt", "min"], color="k", alpha=0.06); ax.axvspan(t.loc["hunt", "min"], t.loc["hold", "min"], color="tab:orange", alpha=0.12)
    ax.axvspan(t.loc["hold", "min"], r["time_s"].max(), color="tab:green", alpha=0.16)
    for k, c in [("calibration", "0.35"), ("hunt", "saddlebrown"), ("hold", "darkgreen")]:
        ax.text((t.loc[k, "min"] + (t.loc[k, "max"] if k != "hold" else r["time_s"].max())) / 2, 0.96, k.upper(), ha="center", va="top",
                color=c, fontweight="bold", transform=ax.get_xaxis_transform())
    ax.set(xlabel="Time (s)", xlim=(0, r["time_s"].max()), ylim=(-1.2, 1.85)); ax.set_ylabel("Scan voltage (V)", color=RED); ax2.set_ylabel("Reward", color=BLUE)
    ax2.set_ylim(-1.3, 1.75)
    for name, key, x0 in [("CW", "cw_dBm", 0.30), ("DKS", "dks_dBm", 0.55)]:
        ia = ax.inset_axes([x0, 0.50, 0.20, 0.36]); ia.plot(s["wavelength_nm"], s[key], color="#1f3b73", lw=0.8)
        ia.set(xlim=(1350, 1750), ylim=(-92, 12), yticks=[], title=name)
    return _finish(fig, "fig2b", save)


# --------------------------------------------------------------------------- Fig. 3
def fig3(save=False):
    a, b, fit, sm, c = load("fig3a_success_rates.csv"), load("fig3b_transition_times.csv"), load("fig3b_lognormal_fit_curve.csv"), kv("fig3b_summary.csv"), load("fig3c_mean_hold_time.csv")
    fig = plt.figure(figsize=(15, 7)); gs = gridspec.GridSpec(2, 2, height_ratios=[2, 1], width_ratios=[1.4, 1], hspace=0.6, wspace=0.28)
    ax = fig.add_subplot(gs[0, 0]); cols = C_BASE + [C_AIMD, C_RL]
    labels = [f"Slope {i + 1}\n{s:g} V/s" for i, s in enumerate(a["slope_V_per_s"][:3])] + ["Linear scan\n(AIMD)", "RL\ncontrol"]
    r = a["success_rate_pct"].to_numpy()
    ax.bar(labels, r, yerr=[r - a["wilson_lower_pct"], a["wilson_upper_pct"] - r], capsize=5, color=cols, edgecolor="k", zorder=3)
    for i, row in a.iterrows():
        ax.text(i, row["wilson_upper_pct"] + 2, f"{row['success_rate_pct']:.0f}%\n({row['passes']}/{row['total']})", ha="center", fontweight="bold", fontsize=9)
    ax.set(ylim=(0, 128), yticks=range(0, 101, 20), ylabel="Success rate (%)"); ax.set_title("(a)", loc="left", fontweight="bold")
    ax = fig.add_subplot(gs[0, 1]); tt = b.loc[b["success"], "transition_time_s"].dropna()
    ax.hist(tt, bins=int(sm["histogram_bins"]), facecolor=(0.12, 0.47, 0.71, 0.3), edgecolor="#1f77b4", lw=1.5)
    ax.plot(fit["transition_time_s"], fit["lognormal_fit_counts"], color="#c0392b", lw=2.5, label=f"Log-normal fit ($R^2$ = {sm['lognormal_r2']:.2f})")
    ax.axvline(sm["mean_s"], color="#00796b", ls="--", lw=2, label=f"Mean = {sm['mean_s']:.2f} s"); ax.axvline(sm["median_s"], color="#e67e22", ls=":", lw=2.5, label=f"Median = {sm['median_s']:.2f} s")
    ax.set(xlabel="Hunt-to-hold transition time (s)", ylabel="Occurrences"); ax.legend(frameon=False, fontsize=8); ax.set_title("(b)", loc="left", fontweight="bold")
    ax = fig.add_subplot(gs[1, :]); m = c["mean_hold_time_s_plotted"].to_numpy()
    bars = ax.barh(c["condition"], m, color=["#d64541", C_RL], edgecolor="k", height=0.55); ax.set_xscale("log"); ax.set_xlim(1, m.max() * 4)
    for bar in bars:
        ax.annotate(f"{bar.get_width():.1f} s", (bar.get_width(), bar.get_y() + bar.get_height() / 2), xytext=(8, 0), textcoords="offset points", va="center", fontweight="bold")
    ax.set(xlabel="Mean hold time (s) (log scale)"); ax.set_title("(c)", loc="left", fontweight="bold")
    return _finish(fig, "fig3", save)


# --------------------------------------------------------------------------- Fig. 4
def fig4(save=False):
    ts, mt = load("fig4_time_series.csv"), load("fig4_hunt_transitions.csv")
    fig = plt.figure(figsize=(16, 12)); gs = gridspec.GridSpec(3, 3, height_ratios=[1.5, 1.2, 1.2], hspace=0.55, wspace=0.35)
    a1 = fig.add_subplot(gs[0, :]); a1t = a1.twinx()
    a1.plot(ts["stitched_time_s"], ts["scan_voltage_V"], color="tab:red", alpha=0.8); a1t.plot(ts["stitched_time_s"], ts["reward_smooth"], color="tab:blue", alpha=0.8)
    a1.set(xlabel="Time (s)", xlim=(ts["stitched_time_s"].min(), ts["stitched_time_s"].max())); a1.set_ylabel("Scan Voltage (V)", color="tab:red"); a1t.set_ylabel("Reward", color="tab:blue")
    a1.set_title("(a)", loc="left", fontweight="bold"); a1.grid(alpha=0.3)
    for t in mt["transition_s"]: a1.axvline(t, color="k", ls=":", alpha=0.4)
    roles = [("first_untrained", "(b.1)", "#2b7a2b"), ("shortest_recapture", "(b.2)", "#b5651d"), ("longest_recapture", "(b.3)", "#7a2b7a")]
    ylo, yhi = a1.get_ylim()
    for k, (role, lab, col) in enumerate(roles):
        e = mt[mt["role"] == role].iloc[0]; t0, t1 = e["hunt_start_s"] - 0.5, e["transition_s"] + 1.0
        w = ts[(ts["stitched_time_s"] >= t0) & (ts["stitched_time_s"] <= t1)]
        ax = fig.add_subplot(gs[1, k]); axt = ax.twinx()
        ax.plot(w["stitched_time_s"], w["scan_voltage_V"], color="tab:red"); axt.plot(w["stitched_time_s"], w["reward_smooth"], color="tab:blue")
        ax.axvline(e["transition_s"], color="k", ls="--", alpha=0.8); ax.set_xlim(t0, t1); ax.grid(alpha=0.3)
        ax.set_title(f"{lab} Hunt Time: {e['hunt_duration_s']:.3f}s", fontweight="bold"); ax.set_xlabel("Time (s)")
        if k == 0: ax.set_ylabel("Scan Voltage (V)", color="tab:red")
        if k == 2: axt.set_ylabel("Reward", color="tab:blue")
        a1.add_patch(Rectangle((t0, ylo), t1 - t0, yhi - ylo, facecolor=col, edgecolor=col, alpha=0.15, zorder=0))
        fig.add_artist(ConnectionPatch(xyA=((t0 + t1) / 2, ylo), coordsA=a1.transData, xyB=(0.5, 1.0), coordsB=ax.transAxes, arrowstyle="-|>", color=col, alpha=0.7, mutation_scale=15))
    ax = fig.add_subplot(gs[2, :])
    ax.plot(mt["trial_number"], mt["hunt_duration_s"], "o-", color="tab:green", lw=2, ms=7, label="Hunt duration")
    f = mt[mt["role"] == "first_untrained"]; ax.scatter(f["trial_number"], f["hunt_duration_s"], color="darkred", s=90, zorder=5, label="Untrained first trial")
    ax.set(xlabel="Trial Number", ylabel="Hunt Duration (s)"); ax.set_title("(c)", loc="left", fontweight="bold"); ax.grid(alpha=0.3); ax.legend(loc="upper right")
    return _finish(fig, "fig4", save)


# --------------------------------------------------------------------------- Supplement: AIMD slope and Pareto
def figS_aimd(save=False):
    sl, par = load("figS_aimd_slope_vs_trial.csv"), load("figS_pareto_success_vs_time.csv")
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 8))
    a.plot(sl["global_trial"], sl["slope_V_per_s"], color=C_AIMD, lw=1.5)
    for st, m, c, l in [("fail_cat1_comb_not_found", "X", C_F1, "Fail, Cat 1"), ("fail_cat2_hold_lost", "v", C_F2, "Fail, Cat 2")]:
        q = sl[sl["status"] == st]; a.scatter(q["global_trial"], q["slope_V_per_s"], marker=m, c=c, edgecolors="k", s=70, zorder=4, label=l)
    for y, c, ls in [(-0.2, C_BASE[2], "--"), (-0.22, C_RL, ":"), (-0.4, C_BASE[1], "--")]: a.axhline(y, color=c, ls=ls)
    a.axvline(50.5, color="0.5", ls=":"); a.set(xlabel="Sequential trial number", ylabel="Scan slope (V/s)"); a.legend(frameon=False, ncol=2, loc="upper right", fontsize=8)
    cols, mk = C_BASE + [C_AIMD, C_RL], ["o", "s", "^", "D", "*"]
    for i, r in par.iterrows():
        b.errorbar(r["median_time_s"], r["success_rate_pct"], xerr=[[r["median_time_s"] - r["q1_time_s"]], [r["q3_time_s"] - r["median_time_s"]]],
                   yerr=[[r["success_rate_pct"] - r["wilson_lower_pct"]], [r["wilson_upper_pct"] - r["success_rate_pct"]]], fmt=mk[i], color=cols[i], mec="k", ms=9, capsize=3)
        b.annotate(r["method"], (r["median_time_s"], r["success_rate_pct"]), xytext=(6, 6), textcoords="offset points", fontsize=8)
    b.set_xscale("log"); b.set_xticks([0.3, 0.5, 1, 2, 4]); b.set_xticklabels(["0.3", "0.5", "1", "2", "4"]); b.minorticks_off(); b.set(xlabel="Median hunt-to-hold time (s) [bars: IQR]", ylabel="Success rate (%) [bars: 95% Wilson]", ylim=(0, 114))
    return _finish(fig, "figS_aimd", save)


# --------------------------------------------------------------------------- Supplement: failure modes
def figS_failure(save=False):
    PH = {"calibration": "#7f7f7f", "sweep": "#E69F00", "hold": "#2ca02c", "hunt": "#E69F00"}
    panels = [("figS_failure_a_linear_cat1.csv", "(a) Linear scan: comb not found"), ("figS_failure_b_linear_cat2.csv", "(b) Linear scan: hold lost"),
              ("figS_failure_c_rl_timeout.csv", "(c) RL control: hunt timeout"), ("figS_failure_d_aimd_cat2.csv", "(d) AIMD scan: hold lost")]
    fig = plt.figure(figsize=(11, 10)); gs = gridspec.GridSpec(3, 2, height_ratios=[1, 1, 0.8], hspace=0.5, wspace=0.3)
    for k, (f, title) in enumerate(panels):
        d = load(f); sub = gs[k // 2, k % 2].subgridspec(2, 1, hspace=0.1)
        at = fig.add_subplot(sub[0]); av = fig.add_subplot(sub[1], sharex=at)
        at.plot(d["time_s"], d["transmission_norm"], color="#0072B2"); av.plot(d["time_s"], d["scan_voltage_V"], color="#D55E00")
        if "v_pd1_norm" in d: at.plot(d["time_s"], d["v_pd1_norm"], color="#CC79A7", lw=1, label="V$_{PD1}$ (norm.)"); at.legend(fontsize=7, loc="upper right")
        for ph, g in d.groupby("phase"):
            for x in (at, av): x.axvspan(g["time_s"].min(), g["time_s"].max(), color=PH.get(ph, "k"), alpha=0.12, lw=0)
        at.set_title(title, loc="left", fontweight="bold", fontsize=9); at.set_ylabel("Transm.\n(norm.)", fontsize=8); av.set_ylabel("Scan V", fontsize=8); av.set_xlabel("Time (s)")
        plt.setp(at.get_xticklabels(), visible=False)
    so = load("figS_failure_outcomes.csv"); ax = fig.add_subplot(gs[2, :])
    y = {"Fixed slope": 2, "AIMD": 1, "RL": 0}
    for method, g in so.groupby("method"):
        for st, m, c, dy in [("pass", "o", C_PASS, 0.3), ("fail_cat1_comb_not_found", "X", C_F1, 0.0), ("fail_cat2_hold_lost", "v", C_F2, -0.3)]:
            q = g[g["status"] == st]; ax.scatter(q["global_trial"], [y[method] + dy] * len(q), marker=m, c=c, edgecolors="k", s=36, label=st if method == "Fixed slope" else None)
    ax.set_yticks(list(y.values())); ax.set_yticklabels(list(y.keys())); ax.set_xlabel("Trial number"); ax.legend(ncol=3, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.35))
    return _finish(fig, "figS_failure", save)


FIGS = {"fig1": fig1, "fig2b": fig2b, "fig3": fig3, "fig4": fig4, "figS_aimd": figS_aimd, "figS_failure": figS_failure}

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    save = "--save" in sys.argv
    for name in (args or FIGS):
        FIGS[name](save=save)
    if not save:
        plt.show()
