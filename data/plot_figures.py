"""Re-plot the data figures of the paper from the CSV files in this folder.

The plotting code of every function below is the code that produced the paper figures (same sizes, fonts,
tick sizes, grids, shaded regions, arrows, annotations). The only change is the data source: instead of the raw
lab files, each figure first rebuilds the few variables it needs from the CSV files that sit next to this script.

Usage
-----
    python plot_figures.py                 # draw every figure
    python plot_figures.py fig4            # draw one (fig1, fig2b, fig3, fig4, figS_aimd, figS_failure)
    python plot_figures.py fig3 --save     # also write plots/fig3.pdf and plots/fig3.png

or from Python:
    import plot_figures as pf
    pf.fig3()

No raw data are needed. Experimental-setup drawings (schematics) are not data plots and are not included.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.transforms as transforms
from matplotlib.patches import Rectangle, ConnectionPatch
from matplotlib.lines import Line2D
from matplotlib.text import OffsetFrom
from matplotlib.transforms import blended_transform_factory
from matplotlib.ticker import ScalarFormatter, NullFormatter, FixedLocator, MaxNLocator
from scipy import stats

D = Path(__file__).resolve().parent


def load(name):
    return pd.read_csv(D / name)


def kv(name):
    t = load(name)
    return dict(zip(t["key"], t["value"]))


def wilson_rows(labels, df):
    return pd.DataFrame({"Label": labels, "Success_Rate": df["success_rate_pct"].to_numpy(),
                         "Lower_CI": df["wilson_lower_pct"].to_numpy(), "Upper_CI": df["wilson_upper_pct"].to_numpy(),
                         "Passes": df["passes"].to_numpy(), "Total": df["total"].to_numpy()})


STAT_LABELS = ["Slope 1\n-2.0 V/s", "Slope 2\n-0.4 V/s", "Slope 3\n-0.2 V/s", "Linear Scan\n(AIMD)", "RL\nControl"]


def _figure(func):
    """Each figure starts from matplotlib's defaults, as a fresh script would."""
    def wrapper(save=False):
        with mpl.rc_context():
            mpl.rcdefaults()
            fig = func()
            if save:
                (D / "plots").mkdir(exist_ok=True)
                tight = dict(bbox_inches="tight") if func.__name__ in TIGHT else dict(facecolor="white")
                fig.savefig(D / "plots" / f"{func.__name__}.pdf", **tight)
                fig.savefig(D / "plots" / f"{func.__name__}.png", dpi=200, **tight)
            return fig
    wrapper.__name__ = func.__name__
    wrapper.__doc__ = func.__doc__
    return wrapper


TIGHT = {"fig1", "fig2b", "fig3", "fig4"}      # figures saved with bbox_inches='tight' in the original notebooks


@_figure
def fig1():
    """Fig. 1(b),(c): calibration scan with CW / MI / DKS spectrum insets."""
    cal, spec, mk = load("fig1b_calibration_scan.csv"), load("fig1c_osa_spectra.csv"), kv("fig1b_markers.csv")
    normalize_curves = True
    v = cal["pump_scan_voltage_V"].to_numpy(); y_in1 = cal["v_pd1_norm"].to_numpy(); y_in2 = cal["v_pd2_norm"].to_numpy()
    y1_label, y2_label = "Filtered Comb Power (a.u.)", "Transmission Power (a.u.)"
    zero_detuning_idx = int(np.argmin(y_in2)); zero_detuning_volts = float(mk["zero_detuning_scan_voltage_V"])
    SCAN_FREQ_HZ = 1 / (4e-3)
    label_fontsize = 28
    tick_fontsize = 28
    legend_fontsize = 24
    inset_label_fs = 18
    inset_tick_fs = 16
    inset_title_fs = 26
    inset_legend_fs = 15
    inset_border_lw = 3.5

    plt.style.use("default")

    scan_gain, scan_bias = 70.0, 70.0
    SCAN_FREQ_HZ = 1 / (4e-3)

    # (data loading replaced by the CSV shim above)
    x_max, x_min = v.max(), v.min()
    leftmost_pos, rightmost_pos = 90, 40
    t_ramp_ms = (1.0 / (2.0 * SCAN_FREQ_HZ)) * 1000.0
    def volt_to_time(volt): return ((x_max - volt) / (x_max - x_min)) * t_ramp_ms
    def time_to_volt(t):    return x_max - (t / t_ramp_ms) * (x_max - x_min)

    # ---------- arrow targets (on the green / IN2 curve, ax2 data coords) ----------
    # (1) near omega_start where green is close to 1
    m_start = (v <= leftmost_pos) & (v >= leftmost_pos - 0.2 * (leftmost_pos - rightmost_pos))
    i_t = np.where(m_start)[0][np.argmax(y_in2[m_start])]
    tgt_cw = (v[i_t], y_in2[i_t])
    # (2) minimum of green curve
    tgt_mi = (zero_detuning_volts, y_in2[zero_detuning_idx])
    # (3) soliton step (t = 1.055 -> 1.070 ms)
    sv0, sv1 = time_to_volt(1.055), time_to_volt(1.070)
    m_step = (v <= sv0) & (v >= sv1)
    tgt_dks = ((sv0 + sv1) / 2, y_in2[m_step].mean() if m_step.any() else 0.5)

    _wl = spec["wavelength_nm"].to_numpy(); _SPEC = {0: "cw_dBm", 16: "mi_dBm", -1: "dks_dBm"}
    def get_spectrum(idx, keep_only_pump=False):          # spectra are already cleaned in the CSV (dropouts, side peaks)
        return _wl, spec[_SPEC[idx]].to_numpy()
    def sech2_fit(x, y, excl_nm=4.0):                      # fitted curve stored in the CSV
        return (lambda xx: np.interp(xx, _wl, spec["dks_sech2_fit_dBm"].to_numpy())), (None, None, None)
    cases = {
        "CW":  dict(idx=0,  tgt=tgt_cw,  pump_only=True),
        "MI":  dict(idx=16, tgt=tgt_mi,  pump_only=False),
        "DKS": dict(idx=-1, tgt=tgt_dks, pump_only=False),
    }
    # left-to-right order follows the target position on the (reversed) detuning axis
    order = sorted(cases, key=lambda k: -cases[k]["tgt"][0])
    width_ratios = [1.55 if k == "DKS" else 1.0 for k in order]   # DKS inset is larger

    # ---------- layout: insets row on top, main plot below (no overlap) ----------
    fig = plt.figure(figsize=(22, 13))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.62)
    gs_top = gs[0].subgridspec(1, 3, width_ratios=width_ratios, wspace=0.28)
    ax1 = fig.add_subplot(gs[1])

    ax1.plot(v, y_in1, color="tab:blue", linewidth=1.8, label=r"$\mathrm{V}_\mathrm{PD1}$", zorder=2)
    ax1.set_ylabel(y1_label, fontsize=label_fontsize, color="tab:blue", labelpad=10, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="tab:blue", labelsize=tick_fontsize)

    ax2 = ax1.twinx()
    ax2.plot(v, y_in2, color="tab:green", linewidth=1.8, label=r"$\mathrm{V}_\mathrm{PD2}$", zorder=2)
    ax2.set_ylabel(y2_label, fontsize=label_fontsize, color="tab:green", labelpad=10, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="tab:green", labelsize=tick_fontsize)

    y_min, y_max = ax1.get_ylim()
    ax1.imshow(np.linspace(0, 1, 256).reshape(1, -1), aspect="auto", cmap=plt.get_cmap("coolwarm"),
               extent=[x_max, x_min, y_min, y_max], alpha=0.2, zorder=0)
    ax1.set_ylim(y_min, y_max)
    ax1.grid(alpha=0.1, color="black", zorder=1, linestyle="--")

    ax1.set_xticks([leftmost_pos, zero_detuning_volts, rightmost_pos])
    ax1.set_xticklabels([r"$\Delta \omega_{\mathrm{start}}$", "0", r"$\Delta \omega_{\mathrm{stop}}$"], fontsize=tick_fontsize)
    ax1.set_xlabel(r"Pump Detuning ($\omega_0 - \omega_{pmp}$)", fontsize=label_fontsize, labelpad=10, fontweight="bold")
    secax = ax1.secondary_xaxis("top", functions=(volt_to_time, time_to_volt))
    secax.set_xlabel("Scan Time (ms)", fontsize=label_fontsize, labelpad=10, fontweight="bold")
    secax.tick_params(axis="both", labelsize=tick_fontsize)

    ax1.legend(ax1.get_lines() + ax2.get_lines(), [r"$\mathrm{V}_\mathrm{PD1}$", r"$\mathrm{V}_\mathrm{PD2}$"],
               fontsize=legend_fontsize + 2, loc="center right")
    ax1.tick_params(axis="both", labelsize=tick_fontsize)
    ax1.set_xlim(leftmost_pos, rightmost_pos)
    ax2.set_xlim(leftmost_pos, rightmost_pos)

    # ---------- insets ----------
    for col, name in enumerate(order):
        c = cases[name]
        big = (name == "DKS")
        axin = fig.add_subplot(gs_top[0, col])
        x, y = get_spectrum(c["idx"], keep_only_pump=c["pump_only"])
        sel = (x >= 1350) & (x <= 1750)

        axin.plot(x[sel], y[sel], color="#1f3b73", lw=1.4 if big else 1.2, label="Spectrum")

        if name == "DKS":
            hl = (x >= 1650) & (x <= 1700)
            axin.plot(x[hl], y[hl], color="darkorange", lw=2.2, label="1650–1700 nm", zorder=4)
            axin.axvspan(1650, 1700, color="orange", alpha=0.15, zorder=0)
            try:
                f, (A, x0, w) = sech2_fit(x, y)
                xx = np.linspace(1350, 1750, 800)
                axin.plot(xx, f(xx), "--", color="crimson", lw=2.6, label=r"sech$^2$ fit", zorder=5)
            except Exception as e:
                print("sech^2 fit failed:", e)
            axin.legend(fontsize=inset_legend_fs, loc="upper right", framealpha=0.9)

        axin.set_ylim(-85, y[sel].max() + (14 if big else 8))      # spectrum floor at -85 dBm
        axin.set_xlim(1350, 1750)
        axin.set_xticks([1400, 1500, 1600, 1700])
        axin.set_title(name, fontsize=inset_title_fs + (4 if big else 0), fontweight="bold", pad=10)
        axin.set_xlabel("Wavelength (nm)", fontsize=inset_label_fs + (2 if big else 0), fontweight="bold")
        axin.set_ylabel("Power (dBm)", fontsize=inset_label_fs + (2 if big else 0), fontweight="bold")
        axin.tick_params(axis="both", labelsize=inset_tick_fs + (2 if big else 0), width=1.5)
        axin.grid(alpha=0.15, linestyle="--")
        for sp in axin.spines.values():
            sp.set_linewidth(inset_border_lw)
            sp.set_edgecolor("black")

        # arrow: inset bottom-centre -> target point on the green curve
        arr = ConnectionPatch(xyA=(0.5, 0.0), coordsA=axin.transAxes, axesA=axin,
                              xyB=c["tgt"], coordsB=ax2.transData, axesB=ax2,
                              arrowstyle="-|>", mutation_scale=30, lw=2.8, color="black",
                              shrinkA=4, shrinkB=6, zorder=10)
        fig.add_artist(arr)
        ax2.plot(*c["tgt"], "o", ms=11, mfc="none", mec="black", mew=2.5, zorder=6)

    return fig


@_figure
def fig2b():
    """Fig. 2(b): representative calibration -> hunt -> hold time trace with spectrum insets."""
    run = load("fig2b_representative_run.csv"); osa = load("fig2b_osa_spectra.csv")
    df_plot = pd.DataFrame({"Stitched_Time": run["time_s"], "OUT1_Voltage": run["scan_voltage_V"], "Smooth_Reward": run["reward_smooth"]})
    hunt_start_time = run.loc[run["phase"] == "hunt", "time_s"].min()
    hold_start_time = run.loc[run["phase"] == "hold", "time_s"].min()
    plot_end_time = df_plot["Stitched_Time"].max()
    wl = osa["wavelength_nm"].to_numpy(); spec_cw = osa["cw_dBm"].to_numpy(); spec_dks = osa["dks_dBm"].to_numpy()
    # ---------- journal style (sized like panel (a): 20.6 in wide -> ~7.5-8 pt at 17 cm) ----------
    YLAB_FS = 30                              # axis labels (x and y)
    PHASE_FS = 36                             # Calibration / Hunt / Hold labels and CW / DKS inset titles
    FS = 24                                   # base font (pt); insets/ticks >= 22 pt
    C_RED, C_BLUE = '#c0392b', '#1f77b4'      # scan voltage / reward
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42, 'svg.fonttype': 'none',
        'font.size': FS, 'axes.labelsize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS,
        'axes.linewidth': 2.0, 'xtick.major.width': 2.0, 'ytick.major.width': 2.0,
        'xtick.major.size': 8, 'ytick.major.size': 8,
    })
    # --- 4. main double-axis plot ---
    fig, ax1 = plt.subplots(figsize=(20.6, 7.4))
    ax1_twin = ax1.twinx()
    ax1.plot(df_plot['Stitched_Time'], df_plot['OUT1_Voltage'], color=C_RED, lw=2.4, zorder=3)
    ax1_twin.plot(df_plot['Stitched_Time'], df_plot['Smooth_Reward'], color=C_BLUE, lw=2.4, zorder=3)

    ax1.set_xlabel('Time (s)', fontweight='bold', fontsize=YLAB_FS)
    ax1.set_ylabel('Scan voltage (V)', color=C_RED, fontweight='bold', fontsize=YLAB_FS)
    ax1_twin.set_ylabel('Reward', color=C_BLUE, fontweight='bold', fontsize=YLAB_FS)
    ax1.tick_params(axis='y', labelcolor=C_RED)
    ax1_twin.tick_params(axis='y', labelcolor=C_BLUE)
    for lab in ax1.get_xticklabels() + ax1.get_yticklabels() + ax1_twin.get_yticklabels():
        lab.set_fontweight('bold')
    ax1.set_ylim(-1.2, 1.85)
    ax1_twin.set_ylim(-1.3, 1.75)
    ax1.set_yticks([-1, -0.5, 0, 0.5, 1]); ax1_twin.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax1.set_xlim(0, plot_end_time); ax1.set_xticks(range(0, int(plot_end_time) + 1))
    # axis-coloured spines, no top spine
    ax1.spines['top'].set_visible(False); ax1_twin.spines['top'].set_visible(False)
    ax1.spines['left'].set_color(C_RED); ax1_twin.spines['right'].set_color(C_BLUE)
    ax1_twin.spines['left'].set_visible(False)
    ax1.tick_params(axis='y', color=C_RED); ax1_twin.tick_params(axis='y', color=C_BLUE)

    # phase shading and transition lines
    ax1.axvspan(0, hunt_start_time, color='black', alpha=0.06, lw=0)
    ax1.axvspan(hunt_start_time, hold_start_time, color='tab:orange', alpha=0.12, lw=0)
    ax1.axvspan(hold_start_time, plot_end_time, color='tab:green', alpha=0.16, lw=0)
    ax1.axvline(hunt_start_time, color='0.45', ls=':', lw=2.4, zorder=2)
    ax1.axvline(hold_start_time, color='black', ls='--', lw=2.4, zorder=2)
    ax1.grid(True, alpha=0.2, lw=1.0)
    ax1.set_axisbelow(True)

    trans = transforms.blended_transform_factory(ax1.transData, ax1.transAxes)
    ax1.text(hunt_start_time / 2, 0.97, 'CALIBRATION', transform=trans, ha='center', va='top', fontweight='bold', fontsize=PHASE_FS, color='0.35')
    ax1.text(4.15, 0.52, 'HUNT', transform=trans, ha='center', va='top',
             fontweight='bold', fontsize=PHASE_FS, color='saddlebrown')
    ax1.text((hold_start_time + plot_end_time) / 2, 0.40, 'HOLD', transform=trans, ha='center', va='center',
             fontweight='bold', fontsize=PHASE_FS, color='darkgreen', rotation=90)

    # inset boxes in ax1 data coordinates: [t0, V0, width (s), height (V)]
    cw_bounds = [1.50, 0.65, 1.35, 0.80]
    dks_bounds = [3.95, 0.65, 1.45, 0.80]
    def add_spectrum_inset(bounds, spec, title):
        axin = ax1_twin.inset_axes(bounds, transform=ax1.transData, zorder=6)
        axin.plot(wl, spec, color='#1f3b73', lw=0.9)
        axin.set_xlim(1350, 1750); axin.set_ylim(-85, 12)
        axin.set_xticks([1450, 1650]); axin.set_yticks([])
        axin.tick_params(axis='x', labelsize=FS - 2, length=5, width=1.6, pad=2)
        axin.set_facecolor('white')
        for sp in axin.spines.values():
            sp.set_edgecolor('black'); sp.set_linewidth(3.0)
        axin.set_title(title, fontweight='bold', fontsize=PHASE_FS, pad=4)   # same size as the phase labels
        return axin
    ax_cw = add_spectrum_inset(cw_bounds, spec_cw, 'CW')
    ax_dks = add_spectrum_inset(dks_bounds, spec_dks, 'DKS')

    # --- 6. arrows: inset -> curve point (reward) ---
    def reward_at(t): return np.interp(t, df_plot['Stitched_Time'], df_plot['Smooth_Reward'])
    arr = dict(arrowstyle='-|>', color='black', lw=2.2, mutation_scale=26, shrinkA=0, shrinkB=4)
    from matplotlib.text import OffsetFrom
    def stub_arrow(axin, target_xy, drop_pt=48):
        """short vertical stub below the inset's tick labels, then an arrow to the curve point"""
        ref = OffsetFrom(axin, (0.5, 0.0), 'points')
        ax1_twin.annotate('', xy=(0, -drop_pt), xycoords=ref, xytext=(0, 0), textcoords=ref,
                          arrowprops=dict(arrowstyle='-', color='black', lw=2.2, shrinkA=0, shrinkB=0), zorder=7)
        ax1_twin.annotate('', xy=target_xy, xycoords='data', xytext=(0, -drop_pt), textcoords=ref,
                          arrowprops=dict(**arr, connectionstyle='arc3,rad=0.0'), zorder=7)
    for _t in (hunt_start_time - 0.03, hold_start_time + 0.30):
        ax1_twin.plot(_t, reward_at(_t), 'o', ms=13, mfc='none', mec='black', mew=2.4, zorder=8)
    stub_arrow(ax_cw, (hunt_start_time - 0.03, reward_at(hunt_start_time - 0.03)))
    dks_t = hold_start_time + 0.30
    ax1_twin.annotate('', xy=(dks_t, reward_at(dks_t)), xycoords='data',
                      xytext=(dks_bounds[0] + dks_bounds[2], dks_bounds[1] + 0.70 * dks_bounds[3]), textcoords=ax1.transData,
                      arrowprops=dict(**arr, connectionstyle='arc3,rad=-0.2'), zorder=7)

    # --- 7. which-axis arrows (double y axis): each curve is connected to its own axis ---
    # red scan voltage (calibration ramp) -> left axis; blue reward (hold plateau) -> right axis
    ax1.plot(1.0, 0.0, 'o', ms=11, color=C_RED, zorder=9)
    ax1.annotate('', xy=(0.0, 0.0), xycoords='data', xytext=(1.0, 0.0), textcoords='data',
                 arrowprops=dict(arrowstyle='-|>', color=C_RED, lw=3.4, mutation_scale=34, shrinkA=0, shrinkB=0),
                 zorder=9, annotation_clip=False)
    _tb = 6.72
    ax1_twin.plot(_tb, reward_at(_tb), 'o', ms=11, color=C_BLUE, zorder=9)
    ax1_twin.annotate('', xy=(plot_end_time, 1.0), xycoords='data', xytext=(_tb, reward_at(_tb)), textcoords='data',
                      arrowprops=dict(arrowstyle='-|>', color=C_BLUE, lw=3.4, mutation_scale=34, shrinkA=0, shrinkB=0),
                      zorder=9, annotation_clip=False)

    fig.patch.set_alpha(0)
    plt.tight_layout()
    return fig


@_figure
def fig3():
    """Fig. 3: (a) success rates, (b) hunt-to-hold transition time histogram, (c) mean hold time."""
    st = load("fig3a_success_rates.csv"); tr = load("fig3b_transition_times.csv"); hold = load("fig3c_mean_hold_time.csv")
    df_stats = wilson_rows(STAT_LABELS, st)
    tt = tr.loc[tr["success"].astype(bool), "transition_time_s"].dropna().to_numpy()
    mu, sigma, median = np.mean(tt), np.std(tt, ddof=1), np.median(tt)
    n_success_trials = len(tt)
    shape_ln, loc_ln, scale_ln = stats.lognorm.fit(tt, floc=0)
    def compute_r_squared(observed_counts, bin_edges, dist, params, n_points):
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        bin_width = bin_edges[1] - bin_edges[0]
        predicted = dist.pdf(bin_centers, *params) * n_points * bin_width
        return 1 - np.sum((observed_counts - predicted) ** 2) / np.sum((observed_counts - np.mean(observed_counts)) ** 2)
    categories = hold["condition"].tolist(); means = hold["mean_hold_time_s_plotted"].tolist()
    # --- Font Size Configuration ---
    BASE_FONT_SIZE = 30

    TITLE_FONT_SIZE = BASE_FONT_SIZE + 2
    PANEL_LABEL_FONT_SIZE = round((BASE_FONT_SIZE + 6) * 1.3)   # (a), (b), (c) panel labels (+30 %)
    LABEL_FONT_SIZE = BASE_FONT_SIZE
    TICK_FONT_SIZE = BASE_FONT_SIZE
    LEGEND_FONT_SIZE = BASE_FONT_SIZE

    plt.rcParams.update({
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': 2.0, 'xtick.major.width': 2.0, 'ytick.major.width': 2.0,
        'xtick.major.size': 8, 'ytick.major.size': 8,
        'axes.labelsize': LABEL_FONT_SIZE,
        'axes.titlesize': TITLE_FONT_SIZE,
        'xtick.labelsize': TICK_FONT_SIZE,
        'ytick.labelsize': TICK_FONT_SIZE,
        'legend.fontsize': LEGEND_FONT_SIZE,
        'font.size': BASE_FONT_SIZE
    })

    # ==========================================
    # COMBINED FIGURE (journal style)
    # ==========================================
    LOG_C = True            # panel (c): log axis (9.4 s vs 1448 s is unreadable on a linear axis)
    C_BASE = ['#9ecae1', '#6baed6', '#3182bd']     # fixed-slope linear scans: light -> dark with slower slope
    C_AIMD, C_RL = '#8c6bb1', '#2ca02c'            # AIMD scan, RL control (green = same as 'With PID' in (c))
    C_FIT, C_MEAN, C_MED = '#c0392b', '#00796b', '#e67e22'

    fig = plt.figure(figsize=(32, 13))
    gs = gridspec.GridSpec(2, 2, height_ratios=[2, 1], width_ratios=[1.4, 1], hspace=0.55, wspace=0.28)

    # --- Panel (a): success rate (Wilson 95 % CI) ---
    ax_a = fig.add_subplot(gs[0, 0])
    colors_a = (C_BASE + [C_AIMD, C_RL])[:len(df_stats)]
    rates = df_stats['Success_Rate'].to_numpy()
    err = [rates - df_stats['Lower_CI'].to_numpy(), df_stats['Upper_CI'].to_numpy() - rates]
    bars = ax_a.bar(df_stats['Label'], rates, yerr=err, capsize=9, color=colors_a, width=0.72,
                    edgecolor='black', linewidth=1.6, error_kw=dict(lw=2.2, capthick=2.2, ecolor='black'), zorder=3)
    ax_a.set_ylim(0, 128)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_ylabel('Success rate (%)', fontweight='bold')
    ax_a.set_axisbelow(True)
    ax_a.grid(axis='y', linestyle='--', alpha=0.35)
    for lab in ax_a.get_xticklabels():
        lab.set_fontweight('bold')
    for bar, passes, total, rate, hi in zip(bars, df_stats['Passes'], df_stats['Total'], rates, df_stats['Upper_CI']):
        ax_a.text(bar.get_x() + bar.get_width() / 2., hi + 2.5, f'{rate:.0f}%\n({passes}/{total})',
                  ha='center', va='bottom', fontweight='bold', linespacing=1.05)
    ax_a.set_title('(a)', fontweight='bold', loc='left', fontsize=PANEL_LABEL_FONT_SIZE, pad=14)

    # --- Panel (b): hunt-to-hold transition-time histogram + log-normal fit ---
    ax_b = fig.add_subplot(gs[0, 1])
    counts, bins, _ = ax_b.hist(tt, bins=12, facecolor=(0.12, 0.47, 0.71, 0.30), edgecolor='#1f77b4',
                                linewidth=1.8, zorder=2)          # semi-transparent bars, solid outlines
    bin_width = bins[1] - bins[0]
    x_fit = np.linspace(max(min(tt) - 0.2, 0.05), max(tt) + 0.2, 400)
    y_fit = stats.lognorm.pdf(x_fit, shape_ln, loc_ln, scale_ln) * n_success_trials * bin_width
    r2_lognorm = compute_r_squared(counts, bins, stats.lognorm, (shape_ln, loc_ln, scale_ln), n_success_trials)
    ax_b.plot(x_fit, y_fit, color=C_FIT, lw=3.2, zorder=4, label=f'Log-normal fit ($R^2$ = {r2_lognorm:.2f})')
    ax_b.axvline(mu, ymax=0.66, color=C_MEAN, ls='--', lw=3.2, zorder=5, label=f'Mean = {mu:.2f} s')
    ax_b.axvline(median, ymax=0.66, color=C_MED, ls=':', lw=3.6, zorder=5, label=f'Median = {median:.2f} s')
    ax_b.set_ylim(0, counts.max() * 1.62)
    ax_b.set_xlabel('Hunt-to-hold transition time (s)', fontweight='bold')
    ax_b.set_ylabel('Occurrences', fontweight='bold')
    ax_b.set_axisbelow(True)
    ax_b.grid(True, alpha=0.3, ls='--')
    ax_b.legend(loc='upper right', frameon=False, handlelength=1.8, labelspacing=0.25)
    ax_b.set_title('(b)', fontweight='bold', loc='left', fontsize=PANEL_LABEL_FONT_SIZE, pad=14)

    # --- Panel (c): mean hold time, with / without PID ---
    ax_c = fig.add_subplot(gs[1, :])
    colors_c = ['#d64541', C_RL]                      # without PID (muted red), with PID (green)
    bars_c = ax_c.barh(categories, means, color=colors_c, edgecolor='black', linewidth=1.6, height=0.55, zorder=3)
    if LOG_C:
        ax_c.set_xscale('log'); ax_c.set_xlim(1, max(means) * 4)
    else:
        ax_c.set_xlim(0, max(means) * 1.2)
    for bar in bars_c:
        w = bar.get_width()
        ax_c.annotate(f'{w:.1f} s', xy=(w, bar.get_y() + bar.get_height() / 2), xytext=(10, 0),
                      textcoords='offset points', ha='left', va='center', fontweight='bold')
    ax_c.set_xlabel('Mean hold time (s)' + (' (log scale)' if LOG_C else ''), fontweight='bold')
    for lab in ax_c.get_yticklabels():
        lab.set_fontweight('bold')
    ax_c.set_axisbelow(True)
    ax_c.grid(axis='x', alpha=0.3, ls='--')
    ax_c.set_title('(c)', fontweight='bold', loc='left', fontsize=PANEL_LABEL_FONT_SIZE, pad=14)

    return fig


@_figure
def fig4():
    """Fig. 4: disturbance recovery, zoomed transitions and hunt duration per episode."""
    df = load("fig4_time_series.csv").rename(columns={"time": "Stitched_Time", "scan_voltage_V": "OUT1_Voltage",
                                                      "reward_smooth": "Smooth_Reward", "mode": "Mode", "episode": "Episode"})
    metrics_df = load("fig4_hunt_transitions.csv").rename(columns={"episode": "Episode", "hunt_duration_s": "Hunt_Duration",
                                                                    "hunt_start_s": "Hunt_Start_Time", "transition_s": "Transition_Time"})
    first_ep = metrics_df.loc[metrics_df["role"] == "first_untrained"].iloc[0]
    shortest_ep = metrics_df.loc[metrics_df["role"] == "shortest_recapture"].iloc[0]
    longest_ep = metrics_df.loc[metrics_df["role"] == "longest_recapture"].iloc[0]
    trial_numbers = np.arange(len(metrics_df))
    # --- Font Size Configuration ---
    BASE_FONT_SIZE = 24

    TITLE_FONT_SIZE = BASE_FONT_SIZE
    LABEL_FONT_SIZE = BASE_FONT_SIZE
    TICK_FONT_SIZE = BASE_FONT_SIZE - 1
    LEGEND_FONT_SIZE = BASE_FONT_SIZE - 2

    plt.rcParams.update({
        'axes.labelsize': LABEL_FONT_SIZE,
        'axes.titlesize': TITLE_FONT_SIZE,
        'xtick.labelsize': TICK_FONT_SIZE,
        'ytick.labelsize': TICK_FONT_SIZE,
        'legend.fontsize': LEGEND_FONT_SIZE,
        'font.size': BASE_FONT_SIZE
    })
    # --- 4. Plotting Setup ---
    fig = plt.figure(figsize=(18, 14))
    gs = gridspec.GridSpec(3, 3, height_ratios=[1.5, 1.2, 1.2], hspace=0.55, wspace=0.35)

    # ==========================================
    # ROW 1: Macroscopic View (1 Column)
    # ==========================================
    ax1 = fig.add_subplot(gs[0, :])
    ax1_twin = ax1.twinx()

    line1, = ax1.plot(df['Stitched_Time'], df['OUT1_Voltage'], color='tab:red', alpha=0.8, label='Scan Voltage')
    line2, = ax1_twin.plot(df['Stitched_Time'], df['Smooth_Reward'], color='tab:blue', alpha=0.8, label='Reward')

    ax1.set_xlabel('Time (s)', fontweight='bold')
    ax1.set_xlim(df['Stitched_Time'].min(), df['Stitched_Time'].max())
    ax1.set_ylabel('Scan Voltage (V)', color='tab:red', fontweight='bold')
    ax1_twin.set_ylabel('Reward', color='tab:blue', fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='tab:red')
    ax1_twin.tick_params(axis='y', labelcolor='tab:blue')
    ax1.set_title('(a)', fontweight='bold', loc='left')
    ax1.grid(True, alpha=0.3)

    for t in metrics_df['Transition_Time']:
        ax1.axvline(t, color='black', linestyle=':', alpha=0.4)

    # ==========================================
    # ROW 2: Zoomed Transitions (3 Columns) + highlight boxes on ax1
    # ==========================================
    def plot_zoomed_transition(ax, ep_info, title_prefix, pre_hunt_pad=0.5, hold_duration=1.0,
                                box_color='black'):
        t_hunt_start = ep_info['Hunt_Start_Time']
        t_trans = ep_info['Transition_Time']
        dur = ep_info['Hunt_Duration']

        t_start = t_hunt_start - pre_hunt_pad
        t_end = t_trans + hold_duration

        window = df[(df['Stitched_Time'] >= t_start) &
                    (df['Stitched_Time'] <= t_end)]

        ax_twin = ax.twinx()
        ax.plot(window['Stitched_Time'], window['OUT1_Voltage'], color='tab:red')
        ax_twin.plot(window['Stitched_Time'], window['Smooth_Reward'], color='tab:blue')

        ax.axvline(t_trans, color='black', linestyle='--', alpha=0.8, label='Hunt->Hold')

        ax.set_title(f"{title_prefix} Hunt Time: {dur:.3f}s", fontweight='bold')
        ax.set_xlabel('Time (s)', fontweight='bold')
        ax.tick_params(axis='y', labelcolor='tab:red')
        ax_twin.tick_params(axis='y', labelcolor='tab:blue')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(t_start, t_end)

        # Highlight the same window as a colored box on ax1, and draw an arrow to this subplot
        y_min, y_max = ax1.get_ylim()
        rect = Rectangle((t_start, y_min), t_end - t_start, y_max - y_min,
                          facecolor=box_color, edgecolor=box_color, alpha=0.15, zorder=0)
        ax1.add_patch(rect)
        ax1.add_patch(Rectangle((t_start, y_min), t_end - t_start, y_max - y_min,
                                 facecolor='none', edgecolor=box_color, linewidth=1.5, zorder=5))

        # Arrow connecting the box midpoint in ax1 (data coords) to the top of this zoomed subplot (axes coords)
        x_mid = (t_start + t_end) / 2
        con = ConnectionPatch(
            xyA=(x_mid, y_min), coordsA=ax1.transData,
            xyB=(0.5, 1.0), coordsB=ax.transAxes,
            arrowstyle='-|>', color=box_color, linewidth=1.5,
            mutation_scale=15, alpha=0.7, zorder=10
        )
        fig.add_artist(con)

        return ax_twin, t_start, t_end

    # Distinct colors for each highlighted region so it's easy to trace which box -> which panel
    box_colors = ['#2b7a2b', '#b5651d', '#7a2b7a']  # green, orange-brown, purple

    # Plot 2.1: First Transition
    ax2 = fig.add_subplot(gs[1, 0])
    plot_zoomed_transition(ax2, first_ep, "(b.1)", box_color=box_colors[0])
    ax2.set_ylabel('Scan Voltage (V)', color='tab:red', fontweight='bold')

    # Plot 2.2: Shortest Transition
    ax3 = fig.add_subplot(gs[1, 1])
    plot_zoomed_transition(ax3, shortest_ep, "(b.2)", box_color=box_colors[1])

    # Plot 2.3: Longest Transition
    ax4 = fig.add_subplot(gs[1, 2])
    ax4_twin, _, _ = plot_zoomed_transition(ax4, longest_ep, "(b.3)", box_color=box_colors[2])
    ax4_twin.set_ylabel('Reward', color='tab:blue', fontweight='bold')

    # ==========================================
    # ROW 3: Hunt Duration per Episode (1 Column) with OLS and robust trend lines
    # ==========================================
    ax5 = fig.add_subplot(gs[2, :])
    ax5.plot(trial_numbers, metrics_df['Hunt_Duration'],
             marker='o', color='tab:green', linestyle='-', linewidth=2, markersize=8,
             label='Hunt duration')

    # Highlight the first (untrained) trial separately
    ax5.scatter(trial_numbers[0], metrics_df['Hunt_Duration'].iloc[0],
                color='darkred', s=100, zorder=5, label='Untrained first trial')

    # OLS trend line
    # ax5.plot(recapture_trial_numbers, trend_fit, color='navy', linestyle='--', linewidth=2.5,
    #          label=f'OLS trend: {slope:.3f} s/trial (p={p_value:.2e})')

    # # Theil-Sen robust trend line
    # ax5.plot(recapture_trial_numbers, ts_trend_fit, color='darkorange', linestyle='-.', linewidth=2.5,
            #  label=f'Robust trend (Theil-Sen): {ts_slope:.3f} s/trial')

    ax5.set_xlabel('Trial Number', fontweight='bold')
    ax5.set_ylabel('Hunt Duration (s)', fontweight='bold')
    ax5.set_title('(c)', fontweight='bold', loc='left')
    ax5.grid(True, alpha=0.3)
    ax5.legend(loc='upper right', framealpha=0.9)

    return fig


@_figure
def figS_aimd():
    """Supplement: (a) AIMD scan slope per trial, (b) speed versus reliability."""
    sl = load("figS_aimd_slope_vs_trial.csv"); pa = load("figS_pareto_success_vs_time.csv")
    df_slope = pd.DataFrame({"Global_Trial": sl["global_trial"], "Slope_Vs": sl["slope_V_per_s"],
                             "Status": sl["status"].map({"fail_cat1_comb_not_found": 0, "pass": 1, "fail_cat2_hold_lost": 2})})
    NT = len(df_slope)
    pareto_df = wilson_rows(STAT_LABELS, pa)
    pareto_df["Median_Time"] = pa["median_time_s"].to_numpy(); pareto_df["Q1"] = pa["q1_time_s"].to_numpy(); pareto_df["Q3"] = pa["q3_time_s"].to_numpy()

    C_BASE = ['#9ecae1', '#6baed6', '#3182bd']
    C_AIMD, C_RL = '#8c6bb1', '#2ca02c'
    C_TXT = '#222222'
    SC = 3.0                                    # drawn at 3x: 7 pt text at 12.7 cm = 21 pt here
    FS, FS_S, FS_P, FS_L, FS_H = 7.5 * SC, 7 * SC, 12 * SC, 9.5 * SC, 8 * SC   # ticks / annotations / panel letters / axis labels / titles
    LW = 0.5 * SC
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42, 'svg.fonttype': 'none',
        'font.weight': 'bold', 'axes.labelweight': 'bold',
        'axes.linewidth': LW, 'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.major.width': LW, 'ytick.major.width': LW,
        'xtick.major.size': 2.5 * SC, 'ytick.major.size': 2.5 * SC,
        'xtick.minor.size': 1.5 * SC, 'xtick.minor.width': LW * 0.8,
        'xtick.major.pad': 2 * SC, 'ytick.major.pad': 2 * SC,
        'axes.labelsize': FS_L, 'xtick.labelsize': FS, 'ytick.labelsize': FS,
        'font.size': FS, 'axes.labelpad': 2 * SC,
        'text.color': C_TXT, 'axes.labelcolor': C_TXT, 'xtick.color': C_TXT, 'ytick.color': C_TXT,
        'axes.edgecolor': C_TXT,
    })
    MINUS = lambda s: s.replace('-', '\u2212')
    GRID = dict(color='0.5', lw=LW * 0.5, alpha=0.25)

    W_CM, H_CM = 12.7, 11.6
    fig = plt.figure(figsize=(W_CM / 2.54 * SC, H_CM / 2.54 * SC))
    axcm = lambda x, y, w, h, **k: fig.add_axes([x / W_CM, y / H_CM, w / W_CM, h / H_CM], **k)

    # ---------------- (a) AIMD adaptive scan slope vs. trial ----------------
    ax_a = axcm(1.60, 7.70, 8.60, 3.40)
    ax_a.set_axisbelow(True); ax_a.grid(True, **GRID)
    ax_a.axvspan(0.5, 50.5, color='#8c6bb1', alpha=0.06, lw=0, zorder=0)
    ax_a.axvspan(50.5, NT + 0.5, color='#8c6bb1', alpha=0.12, lw=0, zorder=0)
    refs = [(-0.2, C_BASE[2], '--', 'Slope 3\n\u22120.2 V/s', -0.10),
            (-0.22, C_RL, ':', 'RL average\n\u22120.22 V/s', -0.27),
            (-0.4, C_BASE[1], '--', 'Slope 2\n\u22120.4 V/s', -0.45)]
    tr = blended_transform_factory(ax_a.transAxes, ax_a.transData)
    for yv, col, ls, txt, ytxt in refs:
        ax_a.axhline(yv, color=col, ls=ls, lw=LW * (1.5 if col == C_RL else 1.2), zorder=2)
        ax_a.annotate(txt, xy=(1.0, yv), xycoords=tr, xytext=(1.045, ytxt), textcoords=tr,
                      color=col if col != C_BASE[1] else '#2f7fb5', fontsize=FS_S, va='center', ha='left',
                      linespacing=1.0, annotation_clip=False,
                      arrowprops=dict(arrowstyle='-', color=col, lw=LW * 0.8, shrinkA=1, shrinkB=0))
    ax_a.plot(df_slope['Global_Trial'], df_slope['Slope_Vs'], color=C_AIMD, lw=LW * 1.4, zorder=3, solid_joinstyle='round')
    f1 = df_slope[df_slope['Status'] == 0]      # Cat 1: comb not found
    f2 = df_slope[df_slope['Status'] == 2]      # Cat 2: hold lost
    ax_a.scatter(f1['Global_Trial'], f1['Slope_Vs'], s=(4.2 * SC) ** 2, c='#d64541', marker='X',
                 edgecolors='black', linewidths=LW * 0.6, zorder=5)
    ax_a.scatter(f2['Global_Trial'], f2['Slope_Vs'], s=(3.8 * SC) ** 2, c='#E69F00', marker='v',
                 edgecolors='black', linewidths=LW * 0.6, zorder=5)
    ax_a.text(25.5, 0.03, 'Run 1', ha='center', va='top', color='#5b4380', fontsize=FS_S)
    ax_a.text(75.5, 0.03, 'Run 2', ha='center', va='top', color='#5b4380', fontsize=FS_S)
    ax_a.annotate('', xy=(0.06, 0.02), xytext=(0.06, 0.20), xycoords='axes fraction',
                  arrowprops=dict(arrowstyle='-|>', color='#4a90c2', lw=LW * 1.4, mutation_scale=4.5 * SC, shrinkA=0, shrinkB=0))
    ax_a.text(0.10, 0.11, 'Slope 1 (\u22122.0 V/s): off scale', transform=ax_a.transAxes, fontsize=FS_S, color='#2f6f9f',
              va='center', ha='left')
    ax_a.set_xlim(0.5, NT + 0.5); ax_a.set_ylim(-0.98, 0.07)
    ax_a.set_xticks([1, 20, 40, 60, 80, 100])
    ax_a.set_yticks([0, -0.2, -0.4, -0.6, -0.8]); ax_a.set_yticklabels([MINUS(v) for v in ('0.0', '-0.2', '-0.4', '-0.6', '-0.8')])
    ax_a.set_xlabel('Sequential trial number'); ax_a.set_ylabel('Scan slope (V/s)')
    ax_a.spines['left'].set_bounds(-0.8, 0.0)
    leg_h = [Line2D([], [], color=C_AIMD, lw=LW * 1.6, label='AIMD scan slope'),
             Line2D([], [], ls='', marker='X', mfc='#d64541', mec='black', mew=LW * 0.6, ms=4.2 * SC, label='Fail, Cat 1'),
             Line2D([], [], ls='', marker='v', mfc='#E69F00', mec='black', mew=LW * 0.6, ms=3.8 * SC, label='Fail, Cat 2')]
    fig.legend(handles=leg_h, loc='center right', bbox_to_anchor=(12.45 / W_CM, (H_CM - 0.40) / H_CM), ncol=3, frameon=False,
               fontsize=FS_S, handlelength=1.5, handletextpad=0.3, columnspacing=0.9, borderaxespad=0)

    # ---------------- (b) Pareto: speed vs. reliability ----------------

    ax_b = axcm(1.60, 1.00, 10.60, 4.80)
    ax_b.set_axisbelow(True); ax_b.grid(True, which='major', **GRID)
    cols_b = C_BASE + [C_AIMD, C_RL]
    mk_b = ['o', 's', '^', 'D', '*']
    ms_b = [3.2 * SC, 3.0 * SC, 3.4 * SC, 3.2 * SC, 5.5 * SC]
    x_lo = 0.82 * pareto_df['Q1'].min(); x_hi = 1.20 * pareto_df['Q3'].max()
    rl_row = pareto_df.loc[pareto_df['Label'].str.contains('RL')].iloc[0]
    rl_time = rl_row['Median_Time']
    next_slowest = pareto_df.loc[pareto_df['Label'].str.contains(r'0\.4'), 'Median_Time'].values[0]
    fast_boundary = np.sqrt(rl_time * next_slowest)
    ax_b.fill_between([x_lo, fast_boundary], 90, 100, color=C_RL, alpha=0.10, lw=0, zorder=0)
    ax_b.plot([x_lo, fast_boundary, fast_boundary], [90, 90, 100], color=C_RL, lw=LW * 1.0, ls=(0, (4, 2.5)), alpha=0.8, zorder=1)
    ax_b.text(x_lo * 1.04, 91.2, 'fast & reliable', fontsize=FS_S, style='italic', color='#1f7a1f', va='bottom', ha='left')
    placement = {
        'Slope 1': dict(xytext=(5.0 * SC, 0), ha='left', va='center'),
        'Slope 2': dict(xytext=(3.0 * SC, 8 * SC), ha='left', va='bottom'),
        'Slope 3': dict(xytext=(-4.6 * SC, -2.2 * SC), ha='right', va='center'),
        'Linear':  dict(xytext=(-2.2 * SC, -3.2 * SC), ha='right', va='top'),
        'RL':      dict(xytext=(0, 4.2 * SC), ha='center', va='bottom'),
    }
    for i, row in pareto_df.iterrows():
        x, y, label = row['Median_Time'], row['Success_Rate'], row['Label']
        xerr = [[max(0, x - row['Q1'])], [max(0, row['Q3'] - x)]]
        yerr = [[max(0, y - row['Lower_CI'])], [max(0, row['Upper_CI'] - y)]]
        ax_b.errorbar(x, y, xerr=xerr, yerr=yerr, fmt='none', ecolor=cols_b[i], elinewidth=LW * 1.2,
                      capsize=1.4 * SC, capthick=LW * 1.2, zorder=3)
        ax_b.plot(x, y, mk_b[i], color=cols_b[i], ms=ms_b[i], mec=C_TXT, mew=LW * 0.9, zorder=4)
        key = next(k for k in placement if label.startswith(k))
        txt = MINUS(label.replace('Linear Scan\n(AIMD)', 'AIMD scan').replace('RL Control', 'RL control'))
        tc = {'Slope 1': '#4a90c2', 'Slope 2': '#2f7fb5', 'Slope 3': '#256aa0'}.get(key, C_AIMD if key == 'Linear' else '#1f7a1f')
        ax_b.annotate(txt, (x, y), textcoords='offset points', fontsize=FS_S, color=tc, linespacing=1.0, **placement[key])
    ax_b.set_xscale('log'); ax_b.set_xlim(x_lo, x_hi); ax_b.set_ylim(0, 114)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100]); ax_b.spines['left'].set_bounds(0, 100)
    ax_b.xaxis.set_major_locator(FixedLocator([0.3, 0.5, 1, 2, 3]))
    ax_b.xaxis.set_major_formatter(ScalarFormatter()); ax_b.xaxis.set_minor_formatter(NullFormatter())
    ax_b.set_xlabel('Median lock-acquisition time (s)'); ax_b.set_ylabel('Success rate (%)')

    # key to the symbols (empty lower-middle area of the panel)
    TA = ax_b.transAxes
    ax_b.add_patch(plt.Rectangle((0.20, 0.03), 0.66, 0.27, transform=TA, fill=False, ec='0.6', lw=LW * 0.7, clip_on=False, zorder=2))
    kx, ky = 0.255, 0.165
    ax_b.plot([kx - 0.04, kx + 0.04], [ky, ky], color='0.35', lw=LW * 1.2, transform=TA, zorder=3)
    ax_b.plot([kx - 0.04, kx + 0.04], [ky, ky], ls='', marker='|', ms=3.0 * SC, mew=LW * 1.2, color='0.35', transform=TA, zorder=3)
    ax_b.plot([kx, kx], [ky - 0.085, ky + 0.085], color='0.35', lw=LW * 1.2, transform=TA, zorder=3)
    ax_b.plot([kx, kx], [ky - 0.085, ky + 0.085], ls='', marker='_', ms=3.0 * SC, mew=LW * 1.2, color='0.35', transform=TA, zorder=3)
    ax_b.plot(kx, ky, 'o', mfc='0.75', mec=C_TXT, mew=LW * 0.9, ms=3.2 * SC, transform=TA, zorder=4)
    for yy, txt in ((0.245, 'Marker: median'), (0.165, 'Horizontal bar: IQR of lock time'), (0.085, 'Vertical bar: 95 % Wilson CI of success rate')):
        ax_b.text(kx + 0.065, yy, txt, transform=TA, ha='left', va='center', fontsize=FS_S, color='0.2')

    for lab, ttl, ytop in (('(a)', 'AIMD scan slope over the trials', H_CM - 0.05), ('(b)', 'Speed versus reliability', 6.60)):
        fig.text(0.05 / W_CM, ytop / H_CM, lab, fontsize=FS_P, va='top', ha='left', color=C_TXT)
        fig.text(1.05 / W_CM, (ytop - 0.03) / H_CM, ttl, fontsize=FS_H, va='top', ha='left', color=C_TXT)

    return fig


@_figure
def figS_failure():
    """Supplement: failure modes (a-d) and the outcome of every trial (e)."""
    def _lin(name):
        g = load(name); ph = {"calibration": -1, "sweep": 0, "hold": 1}
        return pd.DataFrame({"time_ms": g["time_s"] * 1000.0, "state": g["phase"].map(ph), "v_raw": g["v_pd1_raw"],
                             "v_raw2": g["transmission_norm"], "piezo": g["scan_voltage_V"]})
    df_cat1_example, df_cat2_example = _lin("figS_failure_a_linear_cat1.csv"), _lin("figS_failure_b_linear_cat2.csv")
    _c = load("figS_failure_c_rl_timeout.csv"); _d = load("figS_failure_d_aimd_cat2.csv")
    _stat = {"pass": 1, "fail_cat1_comb_not_found": 0, "fail_cat2_hold_lost": 2}
    _out = load("figS_failure_outcomes.csv"); _out["Status"] = _out["status"].map(_stat)
    _out = _out.rename(columns={"global_trial": "Global_Trial"})
    df_base_status = _out[_out["method"] == "Fixed slope"]; df_aimd_status = _out[_out["method"] == "AIMD"]; df_rl_status = _out[_out["method"] == "RL"]
    # ==========================================
    # 3. FIGURE (12.7 x 18.65 cm, drawn at 3x so that 7 pt text = 21 pt here)
    # ==========================================
    SC = 3.0
    FS_T, FS_A, FS_L, FS_H, FS_P = 7 * SC, 6.5 * SC, 8.5 * SC, 8 * SC, 11 * SC   # ticks, annotations, axis labels, panel titles, panel letters
    LW = 0.5 * SC
    C_TXT = '#222222'
    C_T, C_V = '#0072B2', '#D55E00'                      # transmission / scan voltage
    C_PASS, C_F1, C_F2 = '#2ca02c', '#d64541', '#E69F00'
    PH = {'calib': '#7f7f7f', 'sweep': '#E69F00', 'hold': '#2ca02c'}
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42, 'svg.fonttype': 'none',
        'font.weight': 'bold', 'axes.labelweight': 'bold',
        'axes.linewidth': LW, 'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.major.width': LW, 'ytick.major.width': LW,
        'xtick.major.size': 2.5 * SC, 'ytick.major.size': 2.5 * SC,
        'xtick.major.pad': 2 * SC, 'ytick.major.pad': 2 * SC,
        'axes.labelsize': FS_L, 'xtick.labelsize': FS_T, 'ytick.labelsize': FS_T,
        'font.size': FS_T, 'axes.labelpad': 2 * SC,
        'text.color': C_TXT, 'axes.labelcolor': C_TXT, 'xtick.color': C_TXT, 'ytick.color': C_TXT,
        'axes.edgecolor': C_TXT,
    })
    MINUS = lambda s: s.replace('-', '\u2212')

    W_CM, H_CM = 12.7, 17.40
    fig = plt.figure(figsize=(W_CM / 2.54 * SC, H_CM / 2.54 * SC))
    axcm = lambda x, y, w, h, **k: fig.add_axes([x / W_CM, y / H_CM, w / W_CM, h / H_CM], **k)
    COL = [(1.75, 4.55), (7.75, 4.55)]                   # (left, width) of the two panel columns [cm]
    ROW_VY = [13.15, 8.20]                               # bottom of the voltage axes of rows 1 and 2 [cm]
    HP = 1.00; C_P = '#CC79A7'                           # height of the V_PD1 strip (row 2 only) and its colour
    HV, HT, GAP = 1.35, 1.65, 0.10

    def norm01(x):
        x = np.asarray(x, float); lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo) if hi > lo else x - lo

    def dyn_panel(r, c, letter, title, t, trans, volt, phases, xmax, stars=(), hlines=(), inset=None, pd1=None):
        x0, w = COL[c]; vy = ROW_VY[r]
        phases = [(a, min(b, xmax), k, l) for (a, b, k, l) in phases if a < xmax]   # never draw past the axis
        ax_v = axcm(x0, vy, w, HV)
        ax_t = axcm(x0, vy + HV + GAP, w, HT, sharex=ax_v)
        ax_p = axcm(x0, vy - HP - GAP, w, HP, sharex=ax_v) if pd1 is not None else None
        axes_all = [a_ for a_ in (ax_t, ax_v, ax_p) if a_ is not None]
        ax_t.plot(t, trans, color=C_T, lw=LW * 1.3, zorder=3)
        ax_v.plot(t, volt, color=C_V, lw=LW * 1.3, zorder=3)
        for ax in axes_all:
            ax.set_xlim(0, xmax); ax.set_axisbelow(True)
            ax.grid(True, color='0.5', lw=LW * 0.5, alpha=0.25)
            for (a, b, key, lab) in phases:
                ax.axvspan(a, b, color=PH[key], alpha=0.10 if key == 'calib' else 0.14, lw=0, zorder=0)
            for (a, b, key, lab) in phases[1:]:
                ax.axvline(a, color='0.45', lw=LW * 0.7, ls=(0, (3, 2)), zorder=1)
        # phase bars + labels above the transmission axis
        trT = transforms.blended_transform_factory(ax_t.transData, ax_t.transAxes)
        for (a, b, key, lab) in phases:
            ax_t.add_patch(Rectangle((a, 1.04), b - a, 0.07, transform=trT, color=PH[key], lw=0, clip_on=False))
            ax_t.text((a + b) / 2, 1.13, lab, transform=trT, ha='center', va='bottom', fontsize=FS_A, color=C_TXT)
        for (tt_, yy, lab, dx, dy) in stars:
            ax_t.plot(tt_, yy, '*', color='red', ms=8 * SC, mec='black', mew=LW * 0.7, zorder=6, clip_on=False)
            if lab:
                ax_t.annotate(lab, (tt_, yy), xytext=(dx * SC, dy * SC), textcoords='offset points', fontsize=FS_A,
                              color='#8b0000', ha='center', va='top' if dy < 0 else 'bottom', zorder=7,
                              bbox=dict(fc='white', ec='none', alpha=0.85, pad=0.6))
        for (xa, xb, yy) in hlines:
            ax_t.hlines(yy, xa, xb, color='red', ls=':', lw=LW * 1.1, zorder=5)
        if inset is not None:                       # magnified view of the lock point on the calibration trace
            axin = ax_t.inset_axes(inset['b'], zorder=8)
            axin.set_facecolor('white')
            axin.plot(t, trans, color=C_T, lw=LW * 1.3)
            for (xa, xb, yy) in hlines:
                axin.hlines(yy, xa, xb, color='red', ls=':', lw=LW * 1.1, zorder=5)
            tt_, yy = inset['pt']
            axin.plot(tt_, yy, '*', color='red', ms=7 * SC, mec='black', mew=LW * 0.7, zorder=6)
            axin.set_xlim(*inset['xl']); axin.set_ylim(*inset['yl']); axin.set_xticks([]); axin.set_yticks([])
            for sp in axin.spines.values():
                sp.set_visible(True); sp.set_edgecolor('0.35'); sp.set_linewidth(LW * 0.9)
            if inset.get('label'):
                ax_t.text(inset['b'][0] + inset['b'][2] / 2, inset['b'][1] - 0.04, inset['label'], transform=ax_t.transAxes, ha='center',
                          va='top', fontsize=FS_A, color='#8b0000', zorder=9)
            res = ax_t.indicate_inset_zoom(axin, edgecolor='0.35', alpha=1.0, lw=LW * 0.8)
            for cn in (getattr(res, 'connectors', None) or res[1]):      # window frame only, no long connector lines
                cn.set_visible(False)
        ax_t.set_ylim(-0.08, 1.08); ax_t.set_yticks([0, 0.5, 1]); ax_t.set_yticklabels(['0', '0.5', '1'])
        ax_t.spines['bottom'].set_visible(False); ax_t.tick_params(axis='x', labelbottom=False, length=0)
        ax_t.tick_params(axis='y', colors=C_T); ax_t.spines['left'].set_color(C_T)
        ax_v.tick_params(axis='y', colors=C_V); ax_v.spines['left'].set_color(C_V)
        ax_v.yaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
        ax_v.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
        if ax_p is not None:                                  # V_PD1 strip: 0 = no comb, 1 = hold level of successful trials
            ax_p.plot(t, pd1['y'], color=C_P, lw=LW * 1.3, zorder=3)
            ax_p.axhline(1, color=C_P, ls=(0, (1.5, 2)), lw=LW * 0.9, alpha=0.7, zorder=2)
            ax_p.set_ylim(-0.4, 1.5); ax_p.set_yticks([0, 1])
            ax_p.tick_params(axis='y', colors=C_P); ax_p.spines['left'].set_color(C_P)
            ax_v.tick_params(axis='x', labelbottom=False, length=0); ax_v.spines['bottom'].set_visible(False)
            if pd1.get('loss') is not None:
                tl, yl, lab = pd1['loss']
                ax_p.plot(tl, yl, 'X', color='red', ms=5 * SC, mec='black', mew=LW * 0.6, zorder=6, clip_on=False)
                ax_p.annotate(lab, (tl, yl), xytext=(-6 * SC, 6 * SC), textcoords='offset points', fontsize=FS_A,
                              color='#8b0000', ha='right', va='center', zorder=7, bbox=dict(fc='white', ec='none', alpha=0.85, pad=0.6))
        (ax_p if ax_p is not None else ax_v).set_xlabel('Time (s)')
        if c == 0:
            ax_t.set_ylabel('V$_{\\mathrm{PD2}}$\n(a.u.)', color=C_T, linespacing=1.0)
            ax_v.set_ylabel('Scan\nvoltage (V)', color=C_V, linespacing=1.0)
            ax_t.yaxis.set_label_coords(-0.95 / w, 0.5); ax_v.yaxis.set_label_coords(-0.95 / w, 0.5)
            if ax_p is not None:
                ax_p.set_ylabel('V$_{\\mathrm{PD1}}$\n(a.u.)', color=C_P, linespacing=1.0); ax_p.yaxis.set_label_coords(-0.95 / w, 0.5)
        xl = 0.05 if c == 0 else 6.45
        ytop = vy + HV + GAP + HT + 1.0
        fig.text(xl / W_CM, ytop / H_CM, letter, fontsize=FS_P, va='top', ha='left', color=C_TXT)
        fig.text((xl + 0.95) / W_CM, (ytop - 0.03) / H_CM, title, fontsize=FS_H, va='top', ha='left', color=C_TXT)
        return ax_t, ax_v

    # ---- (a) linear scan, no hold ----
    df = df_cat1_example.reset_index(drop=True)
    t = (df['time_ms'] - df['time_ms'].iloc[0]).values / 1000.0
    ic = df.index[df['state'] == -1]; isw = df.index[df['state'] == 0]
    ib = df.loc[ic, 'v_raw'].idxmax() if 'v_raw' in df.columns else ic[0]
    tr = norm01(df['v_raw2'])
    dyn_panel(0, 0, '(a)', 'Linear scan: comb not found', t, tr, df['piezo'].values,
              [(t[ic[0]], t[ic[-1]], 'calib', 'Calib.'), (t[isw[0]], t[-1], 'sweep', 'Sweep (failed)')], 3.5,
              stars=[(t[ib], tr[ib], '', 0, 0)],
              inset=dict(b=[0.74, 0.30, 0.25, 0.62], label='Lock point', pt=(t[ib], tr[ib]), xl=(t[ib] - 0.10, t[ib] + 0.10), yl=(max(tr[ib] - 0.25, -0.05), tr[ib] + 0.25)))

    # ---- (b) linear scan, hold lost ----
    df = df_cat2_example.reset_index(drop=True)
    t = (df['time_ms'] - df['time_ms'].iloc[0]).values / 1000.0
    tr = norm01(df['v_raw2'])
    ic = df.index[df['state'] == -1]; isw = df.index[df['state'] == 0]; ih = df.index[df['state'] == 1]
    lock_t, lock_y = t[ih[0]], tr[ih[0]]
    bi = ic[np.abs(tr[ic] - lock_y).argmin()]
    dyn_panel(0, 1, '(b)', 'Linear scan: hold lost', t, tr, df['piezo'].values,
              [(t[ic[0]], t[ic[-1]], 'calib', 'Calib.'), (t[isw[0]], t[isw[-1]], 'sweep', 'Sweep'), (lock_t, t[-1], 'hold', 'Hold (lost)')], 3.5,
              stars=[(t[bi], tr[bi], '', 0, 0), (lock_t, lock_y, 'Lock point', 20, -8)], hlines=[(t[bi], lock_t, lock_y)],
              inset=dict(b=[0.58, 0.46, 0.40, 0.50], pt=(t[bi], tr[bi]), xl=(t[bi] - 0.10, t[bi] + 0.10), yl=(max(tr[bi] - 0.25, -0.05), tr[bi] + 0.25)))

    # ---- (c) RL, hunt timeout ----
    df = _c
    t = df['time_s'].to_numpy()
    dyn_panel(1, 0, '(c)', 'RL control: hunt timeout', t, df['transmission_norm'], df['scan_voltage_V'].values,
              [(0, t[-1], 'sweep', 'Hunt (timeout)')], 5.0,
              pd1=dict(y=df['v_pd1_norm'].values))

    # ---- (d) AIMD, hold lost ----
    df = _d
    t = df['time_s'].to_numpy()
    tr = df['transmission_norm'].to_numpy()
    isw = df.index[df['phase'] == 'sweep']; ih = df.index[df['phase'] == 'hold']
    pd1_d = df['v_pd1_norm'].values
    dyn_panel(1, 1, '(d)', 'AIMD scan: hold lost', t, tr, df['scan_voltage_V'].values,
              [(t[isw[0]], t[isw[-1]], 'sweep', 'Sweep'), (t[ih[0]], t[-1], 'hold', 'Hold (lost)')], t[-1] * 1.15,
              stars=[(t[ih[0]], tr[ih[0]], 'Comb found', 0, 5)],
              pd1=dict(y=pd1_d, loss=(t[-1], pd1_d[-1], 'Comb lost')))

    # ---- (e) outcome of every trial ----
    EX, EW, EH = 1.75, 10.55, 1.20
    strips = [(3.65, 'Linear', df_base_status, 'linear'), (2.25, 'AIMD', df_aimd_status, 'aimd'), (0.85, 'RL', df_rl_status, 'rl')]
    ax_first = None
    for (y0, name, d, kind) in strips:
        ax = axcm(EX, y0, EW, EH, sharex=ax_first) if ax_first is not None else axcm(EX, y0, EW, EH)
        if ax_first is None: ax_first = ax
        ps, f1, f2 = d[d['Status'] == 1], d[d['Status'] == 0], d[d['Status'] == 2]
        ax.scatter(ps['Global_Trial'], [2] * len(ps), s=(3.2 * SC) ** 2, color=C_PASS, marker='o', edgecolors='black', linewidths=LW * 0.5, zorder=3)
        ax.scatter(f1['Global_Trial'], [1] * len(f1), s=(3.6 * SC) ** 2, color=C_F1, marker='X', edgecolors='black', linewidths=LW * 0.5, zorder=4)
        if len(f2):
            ax.scatter(f2['Global_Trial'], [0] * len(f2), s=(3.4 * SC) ** 2, color=C_F2, marker='v', edgecolors='black', linewidths=LW * 0.5, zorder=4)
        ax.set_xlim(-1, 178); ax.set_ylim(-0.6, 3.3)
        ax.set_yticks([2, 1, 0]); ax.set_yticklabels(['Pass', 'Cat 1', 'Cat 2'], fontsize=FS_A)
        ax.set_axisbelow(True); ax.grid(True, color='0.5', lw=LW * 0.5, alpha=0.25)
        ax.set_ylabel(name, labelpad=3 * SC)
        n = len(d)
        ax.text(0.995, 0.5, '%d/%d pass' % (len(ps), n), transform=ax.transAxes, ha='right', va='center', fontsize=FS_A, color=C_PASS)
        groups = {'linear': [(0, 50.5, 'Slope 1 (\u22122.0 V/s)'), (50.5, 100.5, 'Slope 2 (\u22120.4 V/s)'), (100.5, 150.5, 'Slope 3 (\u22120.2 V/s)')],
                  'aimd': [(0, 50.5, 'Run 1'), (50.5, 100.5, 'Run 2')],
                  'rl': [(0, 50.5, 'Run 1'), (50.5, 100.5, 'Run 2')]}[kind]
        for k, (a, b, lab) in enumerate(groups):
            if k: ax.axvline(a, color='0.45', lw=LW * 0.7, ls=(0, (3, 2)), zorder=1)
            ax.text((a + b) / 2, 2.95, lab, ha='center', va='center', fontsize=FS_A, color=C_TXT)
        if y0 > 0.9:
            ax.spines['bottom'].set_visible(False); ax.tick_params(axis='x', labelbottom=False, length=0)
        else:
            ax.xaxis.set_major_locator(FixedLocator([1, 25, 50, 75, 100, 125, 150]))
            ax.set_xlabel('Trial number (sequential)')
    leg = [Line2D([], [], marker='o', ls='', color=C_PASS, mec='black', mew=LW * 0.5, ms=3.2 * SC, label='Pass'),
           Line2D([], [], marker='X', ls='', color=C_F1, mec='black', mew=LW * 0.5, ms=3.6 * SC, label='Fail, Cat 1: comb not found'),
           Line2D([], [], marker='v', ls='', color=C_F2, mec='black', mew=LW * 0.5, ms=3.4 * SC, label='Fail, Cat 2: hold lost')]
    fig.legend(handles=leg, loc='center', bbox_to_anchor=((EX + EW / 2) / W_CM, 5.45 / H_CM), ncol=3, frameon=False,
               fontsize=FS_A, handletextpad=0.1, columnspacing=1.0, borderpad=0)
    fig.text(0.05 / W_CM, 6.20 / H_CM, '(e)', fontsize=FS_P, va='top', ha='left', color=C_TXT)
    fig.text(1.0 / W_CM, 6.17 / H_CM, 'Outcome of every trial', fontsize=FS_H, va='top', ha='left', color=C_TXT)

    return fig


FIGS = {"fig1": fig1, "fig2b": fig2b, "fig3": fig3, "fig4": fig4, "figS_aimd": figS_aimd, "figS_failure": figS_failure}

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    save = "--save" in sys.argv
    for key in args or FIGS:
        FIGS[key](save=save)
    if not save:
        plt.show()
