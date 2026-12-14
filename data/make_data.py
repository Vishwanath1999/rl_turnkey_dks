"""Regenerate the per-plot CSV files in this folder from the raw lab recordings.

Only needed if you want to rebuild `data/*.csv` from the raw acquisition files.
Anyone who just wants to plot can read the CSVs directly (see data/README.md).

Point RL_RAW_DIR at the folder holding the raw files (calib_scan.csv, `17 Aug/*.csv`, ...) and RL_OSA_NPZ at the
saved OSA sweep, then run:  RL_RAW_DIR=... RL_OSA_NPZ=... python make_data.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.optimize import curve_fit
from scipy.ndimage import median_filter, maximum_filter1d
from scipy.signal import savgol_filter, medfilt, find_peaks

import os
SRC = Path(os.environ.get("RL_RAW_DIR", "rl_fpgs_results"))            # folder with calib_scan.csv and "17 Aug/"
OSA_NPZ = Path(os.environ.get("RL_OSA_NPZ", "safe_sweep_20260226_161108.npz"))   # saved OSA sweep (CW/MI/DKS spectra)
OUT = Path(__file__).resolve().parent
RAW = SRC / "17 Aug"

STEP_INTERVAL_S = 2500e-6          # control step used by the paper's analysis scripts
LOG_STRIDE = 5                     # the RL logs record every 5th control step


def save(df, name):
    import csv
    with open(OUT / name, "w", newline="") as fh:       # plain csv writer (no dependence on pandas' lazy to_csv import)
        w = csv.writer(fh)
        w.writerow(list(df.columns))
        for row in df.itertuples(index=False):
            w.writerow(["" if (isinstance(x, float) and x != x) else (f"{x:.9g}" if isinstance(x, (float, np.floating)) else x) for x in row])
    print(f"{name:48s} {len(df):7d} rows")


# ------------------------------------------------------------------ Fig. 1(b): calibration sweep
GAIN = BIAS = 70.0
calib = pd.read_csv(SRC / "calib_scan.csv")
calib["pump_scan_voltage_V"] = GAIN * calib["Voltage_OUT1"] + BIAS
calib = calib.sort_values("pump_scan_voltage_V", ascending=False).reset_index(drop=True)
v = calib["pump_scan_voltage_V"].to_numpy()
t_ramp_ms = (1.0 / (2.0 * (1 / 4e-3))) * 1000.0
scan_time_ms = (v.max() - v) / (v.max() - v.min()) * t_ramp_ms
mm = lambda s: (s - s.min()) / (s.max() - s.min())
save(pd.DataFrame({
    "pump_scan_voltage_V": v, "scan_time_ms": scan_time_ms,
    "v_pd1_mV": 1e3 * calib["Raw_IN1"], "v_pd2_mV": 1e3 * calib["Raw_IN2"],
    "v_pd1_norm": mm(calib["Raw_IN1"]), "v_pd2_norm": mm(calib["Raw_IN2"]),
    "soft_reward": calib["Soft_Reward"]}), "fig1b_calibration_scan.csv")
save(pd.DataFrame({"key": ["zero_detuning_scan_voltage_V", "scan_start_voltage_V", "scan_stop_voltage_V"],
                   "value": [v[calib["Raw_IN2"].idxmin()], 90.0, 40.0]}), "fig1b_markers.csv")

# ------------------------------------------------------------------ Fig. 1(c) and Fig. 2(b) insets: OSA spectra
osa = np.load(OSA_NPZ, allow_pickle=True)


def get_spectrum(idx, keep_only_pump=False):          # as in the Fig. 1 notebook cell
    x = np.asarray(osa["wl_trace_osa"][idx], float)
    y = np.asarray(osa["spectra"][idx], float)
    bad = y < (np.median(y) - 30)
    if bad.any() and (~bad).sum() > 2:
        y = y.copy(); y[bad] = np.interp(x[bad], x[~bad], y[~bad])
    if keep_only_pump:
        ip = np.argmax(y); base = median_filter(y, size=101, mode="nearest")
        y = np.where(np.abs(x - x[ip]) <= 1.5, y, base)
    return x, y


def sech2_fit(x, y, excl_nm=4.0):
    ip = np.argmax(y); env = maximum_filter1d(y, size=25, mode="nearest"); floor = np.percentile(y, 10)
    m = (np.abs(x - x[ip]) > excl_nm) & (env > floor + 8) & (x > 1350) & (x < 1750)
    model = lambda xx, A, x0, w: A - 20 * np.log10(np.cosh(np.clip((xx - x0) / w, -300, 300)))
    p0 = [env[m].max(), np.average(x[m], weights=10 ** (env[m] / 10)), 40.0]
    popt, _ = curve_fit(model, x[m], env[m], p0=p0, bounds=([-200, 1350, 5], [50, 1750, 400]), maxfev=20000)
    return model, popt


def r2_teeth(x, y):                                      # R^2 quoted in the Fig. 1 caption (comb teeth > -60 dBm)
    pk, _ = find_peaks(y, height=-150.0, prominence=1, distance=2)
    xp, yp = x[pk], y[pk]; ip = np.argmax(yp)
    xf, yf = np.delete(xp, ip), np.delete(yp, ip); k = yf > -60; xf, yf = xf[k], yf[k]
    model = lambda w, p, c, d: p - 20 * np.log10(np.cosh((w - c) / d))
    popt, _ = curve_fit(model, xf, yf, p0=[yf.max(), xf[np.argmax(yf)], 40.0], maxfev=20000)
    res = yf - model(xf, *popt)
    return 1 - np.sum(res ** 2) / np.sum((yf - yf.mean()) ** 2), popt


x_cw, y_cw = get_spectrum(0, keep_only_pump=True)
_, y_mi = get_spectrum(16)
x_dks, y_dks = get_spectrum(-1)
model, popt = sech2_fit(x_dks, y_dks)
r2, popt_t = r2_teeth(x_dks, y_dks)
sel = (x_dks >= 1350) & (x_dks <= 1750)
save(pd.DataFrame({"wavelength_nm": x_dks[sel], "cw_dBm": y_cw[sel], "mi_dBm": y_mi[sel], "dks_dBm": y_dks[sel],
                   "dks_sech2_fit_dBm": model(x_dks[sel], *popt)}), "fig1c_osa_spectra.csv")
save(pd.DataFrame({"key": ["sech2_peak_dBm", "sech2_center_nm", "sech2_width_nm", "r_squared_comb_teeth",
                           "filter_band_lo_nm", "filter_band_hi_nm"],
                   "value": [*popt, r2, 1650.0, 1700.0]}), "fig1c_dks_fit_params.csv")

# Fig. 2(b) insets use the last spectrum with side peaks removed (CW) / dropouts interpolated (DKS)
wl = osa["wl_trace_osa"][-1]


def fix_dropouts(y, threshold=-70):
    ok = y > threshold; y = np.copy(y); y[~ok] = np.interp(wl[~ok], wl[ok], y[ok]); return y


def remove_side_peaks(y, spike_db=6.0, med_win=41, pad=3, pump_excl_nm=1.0):
    resid = y - medfilt(y, med_win); ip = np.argmax(y)
    pk, _ = find_peaks(resid, height=spike_db); pk = pk[np.abs(wl[pk] - wl[ip]) > pump_excl_nm]
    mask = np.zeros_like(y, bool)
    for p in pk:
        l = p
        while l > 0 and resid[l - 1] > 1.0: l -= 1
        r = p
        while r < len(y) - 1 and resid[r + 1] > 1.0: r += 1
        mask[max(l - pad, 0):r + pad + 1] = True
    y = np.copy(y); y[mask] = np.interp(wl[mask], wl[~mask], y[~mask]); return y


save(pd.DataFrame({"wavelength_nm": wl, "cw_dBm": remove_side_peaks(fix_dropouts(osa["spectra"][0])),
                   "dks_dBm": fix_dropouts(osa["spectra"][-1])}), "fig2b_osa_spectra.csv")

# ------------------------------------------------------------------ Fig. 2(b): representative run (calibration -> hunt -> hold)
run = pd.read_csv(RAW / "rl_episode_metrics_pid_test_phd.csv", comment="#")
d = run.copy()
for c in ["Time_Sec", "Mode", "Soft_Reward", "OUT1_Voltage"]:
    d[c] = pd.to_numeric(d[c], errors="coerce")
cm, rm = d["Mode"] == -1, d["Mode"] >= 0
d["t"] = 0.0
calib_end = 0.0
if cm.any():
    ct = np.arange(cm.sum()) * 0.001; d.loc[cm, "t"] = ct; calib_end = ct[-1] + 0.001
if rm.any():
    tl = d.loc[rm, "Time_Sec"]; d.loc[rm, "t"] = tl - tl.iloc[0] + calib_end
hold_start = d[d["Mode"] == 1]["t"].min()
p = d[d["t"] <= hold_start + 1.0].copy()
p["reward_smooth"] = savgol_filter(p["Soft_Reward"], window_length=21, polyorder=3)
phase = np.where(p["Mode"] == -1, "calibration", np.where(p["Mode"] == 0, "hunt", "hold"))
save(pd.DataFrame({"time_s": p["t"], "phase": phase, "scan_voltage_V": p["OUT1_Voltage"],
                   "reward": p["Soft_Reward"], "reward_smooth": p["reward_smooth"]}), "fig2b_representative_run.csv")

# ------------------------------------------------------------------ Fig. 3
linear_files = [RAW / "data_bw_fast_with_scan_result.csv", RAW / "data_bw_slow_with_scan_result.csv", RAW / "data_bw_slowww_with_scan_result.csv"]
aimd_files = [RAW / "aimd_50_trials_data.csv", RAW / "aimd_50_trials_data2.csv"]
rl_files = [RAW / "rl_episode_metrics_success_measurement.csv", RAW / "rl_episode_metrics_success_measurement_100_pc.csv"]


def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z ** 2 / n; ctr = p + z ** 2 / (2 * n)
    m = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))
    return 100 * p, 100 * max(0, (ctr - m) / den), 100 * min(1, (ctr + m) / den)


rows = []
slopes, nums = [-2.0, -0.4, -0.2], [1, 2, 3]
lin_times = []
for i, f in enumerate(linear_files):
    df = pd.read_csv(f, comment="#"); k = n = 0; times = []
    for _, g in df.groupby("scan_id"):
        n += 1
        if str(g["scan_result"].iloc[0]).strip().upper() == "PASS":
            k += 1
            lk = g[g["state"] == 1]
            if not lk.empty:
                times.append((lk["time_ms"].min() - g["time_ms"].min()) / 1000.0)
    r, lo, hi = wilson(k, n)
    rows.append(dict(method=f"Fixed slope {nums[i]}", slope_V_per_s=slopes[i], passes=k, total=n,
                     success_rate_pct=r, wilson_lower_pct=lo, wilson_upper_pct=hi))
    lin_times.append(times)
k = n = 0; aimd_times = []
for f in aimd_files:
    df = pd.read_csv(f, comment="#"); df["Event_Code"] = pd.to_numeric(df["Event_Code"], errors="coerce")
    for _, g in df.groupby("Trial"):
        n += 1
        if 2 in set(g["Event_Code"].dropna().astype(int)):
            k += 1; fd = g[g["Event_Code"] == 1]
            if not fd.empty:
                aimd_times.append((fd["Time_ms"].min() - g["Time_ms"].min()) / 1000.0)
r, lo, hi = wilson(k, n)
rows.append(dict(method="AIMD scan", slope_V_per_s=np.nan, passes=k, total=n, success_rate_pct=r, wilson_lower_pct=lo, wilson_upper_pct=hi))
k = n = 0
for f in rl_files:
    df = pd.read_csv(f, comment="#")
    for _, g in df.groupby("Episode"):
        n += 1; k += int((g["Mode"] == 1).any())
r, lo, hi = wilson(k, n)
rows.append(dict(method="RL control", slope_V_per_s=np.nan, passes=k, total=n, success_rate_pct=r, wilson_lower_pct=lo, wilson_upper_pct=hi))
stats_df = pd.DataFrame(rows)
save(stats_df, "fig3a_success_rates.csv")

# (b) hunt-to-hold transition times of the RL trials that held for >= 9.9 s
res = []; gid = 1
for f in [RAW / "rl_episode_metrics_success_measurement_100_pc.csv", RAW / "rl_episode_metrics_success_measurement.csv"]:
    df = pd.read_csv(f, comment="#")
    for ep, g in df.groupby("Episode", sort=True):
        g = g.reset_index(drop=True)
        tm = (g["Mode"].shift(1) == 0) & (g["Mode"] == 1)
        if tm.any():
            ts, has = g.loc[np.flatnonzero(tm.to_numpy())[0], "Step"], True
        elif g["Mode"].iloc[0] == 1:
            ts, has = g.loc[0, "Step"], True
        else:
            ts, has = np.nan, False
        hm = g["Mode"] == 1
        hd = (g.loc[hm, "Step"].max() - g.loc[hm, "Step"].min()) * STEP_INTERVAL_S if hm.any() else 0.0
        res.append(dict(trial_id=gid, source_file=f.name, episode=int(ep), reached_hold=has,
                        transition_time_s=ts * STEP_INTERVAL_S if has else np.nan, hold_duration_s=hd, success=hd >= 9.9))
        gid += 1
res = pd.DataFrame(res)
save(res, "fig3b_transition_times.csv")
tt = res.loc[res["success"], "transition_time_s"].dropna().to_numpy()
shape, loc, scale = stats.lognorm.fit(tt, floc=0)
counts, bins = np.histogram(tt, bins=12)
bw = bins[1] - bins[0]
pred = stats.lognorm.pdf(0.5 * (bins[:-1] + bins[1:]), shape, loc, scale) * len(tt) * bw
r2_ln = 1 - np.sum((counts - pred) ** 2) / np.sum((counts - counts.mean()) ** 2)
xf = np.linspace(max(tt.min() - 0.2, 0.05), tt.max() + 0.2, 400)
save(pd.DataFrame({"transition_time_s": xf, "lognormal_fit_counts": stats.lognorm.pdf(xf, shape, loc, scale) * len(tt) * bw}),
     "fig3b_lognormal_fit_curve.csv")
save(pd.DataFrame({"key": ["n_trials", "mean_s", "std_s", "median_s", "lognormal_shape", "lognormal_scale_s", "lognormal_r2", "histogram_bins"],
                   "value": [len(tt), tt.mean(), tt.std(ddof=1), np.median(tt), shape, scale, r2_ln, 12]}), "fig3b_summary.csv")


# (c) hold time with / without PID (per-episode hold time = logged hold samples x 5 steps x 2.5 ms)
def hold_times(path):
    df = pd.read_csv(path, comment="#").sort_values(["Episode", "Step"])
    h = df.assign(is_hold=df["Mode"].eq(1)).groupby("Episode")["is_hold"].sum()
    return (h * LOG_STRIDE * STEP_INTERVAL_S).rename("hold_time_s").reset_index()


nopid = hold_times(SRC / "rl_episode_metrics_hold_gt_1s_merged.csv"); nopid.insert(0, "condition", "Without PID")
nopid.insert(1, "source_file", "rl_episode_metrics_hold_gt_1s_merged.csv")
withpid = hold_times(RAW / "rl_episode_stab_test_new.csv"); withpid.insert(0, "condition", "With PID")
withpid.insert(1, "source_file", "rl_episode_stab_test_new.csv")
save(pd.concat([nopid, withpid]).rename(columns={"Episode": "episode"}), "fig3c_hold_time_per_episode.csv")
save(pd.DataFrame({"condition": ["Without PID", "With PID"],
                   "mean_hold_time_s_plotted": [round(nopid["hold_time_s"].mean(), 1), 1448.0],
                   "mean_hold_time_s_from_episode_file": [nopid["hold_time_s"].mean(), withpid["hold_time_s"].mean()],
                   "note": ["computed from the per-episode file (9.4 s)",
                            "1448 s is typed into the plotting notebook; it is NOT reproduced by rl_episode_stab_test_new.csv "
                            "(92.6 s, capped at 100 s) nor by any other recording checked. Confirm its source before citing."]}),
     "fig3c_mean_hold_time.csv")

# ------------------------------------------------------------------ Fig. 4: disturbance recovery
data = pd.read_csv(RAW / "rl_episode_metrics_pid_test_phd.csv", comment="#")
ok = data[data["Mode"] == 1]["Episode"].unique()
df = data[data["Episode"].isin(ok)].sort_values(["Episode", "Step"]).reset_index(drop=True)
df["dt"] = df["Time_Sec"].diff().fillna(0); med = df["dt"].median()
df.loc[df["Episode"] != df["Episode"].shift(), "dt"] = med
df["time_s"] = df["dt"].cumsum()
df["reward_smooth"] = savgol_filter(df["Soft_Reward"], window_length=51, polyorder=3)
save(pd.DataFrame({"time": df["time_s"], "episode": df["Episode"], "step": df["Step"],
                   "mode": df["Mode"], "scan_voltage_V": df["OUT1_Voltage"], "reward": df["Soft_Reward"],
                   "reward_smooth": df["reward_smooth"]}), "fig4_time_series.csv")
mt = []
for ep in ok:
    e = df[df["Episode"] == ep]
    hs = e[e["Mode"] == 0]["time_s"].min(); ho = e[e["Mode"] == 1]["time_s"].min()
    mt.append(dict(episode=int(ep), hunt_start_s=hs, transition_s=ho, hunt_duration_s=ho - hs))
mt = pd.DataFrame(mt); mt.insert(0, "trial_number", np.arange(len(mt)))
rem = mt.iloc[1:]
mt["role"] = ""
mt.loc[0, "role"] = "first_untrained"
mt.loc[rem["hunt_duration_s"].idxmax(), "role"] = "longest_recapture"
mt.loc[rem["hunt_duration_s"].idxmin(), "role"] = "shortest_recapture"
save(mt, "fig4_hunt_transitions.csv")

# ------------------------------------------------------------------ Supplement: AIMD slope and Pareto
rows = []
for run_i, f in enumerate(aimd_files, 1):
    df_a = pd.read_csv(f, comment="#")
    for tid, g in df_a.groupby("Trial"):
        fin = g[g["Event_Code"] != 0]; code = fin["Event_Code"].iloc[-1] if not fin.empty else 0
        rows.append(dict(run=run_i, trial=int(tid), slope_V_per_s=-g["Sweep_Step_V"].iloc[0] * 1000.0,
                         status={2: "pass", -2: "fail_cat2_hold_lost"}.get(code, "fail_cat1_comb_not_found")))
sl = pd.DataFrame(rows); sl.insert(0, "global_trial", np.arange(1, len(sl) + 1))
save(sl, "figS_aimd_slope_vs_trial.csv")
times = lin_times + [aimd_times] + [list(tt)]
par = stats_df.copy()
par["median_time_s"] = [np.median(t) for t in times]
par["q1_time_s"] = [np.percentile(t, 25) for t in times]
par["q3_time_s"] = [np.percentile(t, 75) for t in times]
save(par, "figS_pareto_success_vs_time.csv")

# ------------------------------------------------------------------ Supplement: failure modes and timeline
status_rows = []
ex = {}
for si, f in enumerate(linear_files):
    df = pd.read_csv(f, comment="#")
    for sid, g in df.groupby("scan_id"):
        if str(g["scan_result"].iloc[0]).strip().upper() == "PASS": st = "pass"
        elif (g["state"] == 1).any():
            st = "fail_cat2_hold_lost"
            if si == 1 and "lin2" not in ex: ex["lin2"] = g.copy()
        else:
            st = "fail_cat1_comb_not_found"
            if si == 1 and "lin1" not in ex: ex["lin1"] = g.copy()
        status_rows.append(dict(method="Fixed slope", group=f"Slope {si + 1}", original_id=int(sid), status=st))
for gi, f in enumerate(aimd_files, 1):
    df = pd.read_csv(f, comment="#")
    for tid, g in df.groupby("Trial"):
        fin = g[g["Event_Code"] != 0]; code = fin["Event_Code"].iloc[-1] if not fin.empty else 0
        st = "pass" if code == 2 else ("fail_cat2_hold_lost" if code == -2 else "fail_cat1_comb_not_found")
        if st == "fail_cat2_hold_lost" and "aimd2" not in ex: ex["aimd2"] = g.copy()
        status_rows.append(dict(method="AIMD", group=f"Run {gi}", original_id=int(tid), status=st))
for gi, f in enumerate(rl_files, 1):
    df = pd.read_csv(f, comment="#")
    for ep, g in df.groupby("Episode"):
        st = "pass" if (g["Mode"] == 1).any() else "fail_cat1_comb_not_found"
        if st != "pass" and "rl1" not in ex: ex["rl1"] = g.copy()
        status_rows.append(dict(method="RL", group=f"Run {gi}", original_id=int(ep), status=st))
so = pd.DataFrame(status_rows)
so["global_trial"] = so.groupby("method").cumcount() + 1
save(so[["method", "group", "global_trial", "original_id", "status"]], "figS_failure_outcomes.csv")


def t_s(g, col="time_ms"):
    g = g.reset_index(drop=True); return (g[col] - g[col].iloc[0]).to_numpy() / 1000.0


e1, e2 = ex["lin1"].reset_index(drop=True), ex["lin2"].reset_index(drop=True)
phase_lin = {-1: "calibration", 0: "sweep", 1: "hold"}
save(pd.DataFrame({"panel": "a_linear_comb_not_found", "time_s": t_s(e1), "phase": e1["state"].map(phase_lin),
                   "transmission_norm": mm(e1["v_raw2"]), "scan_voltage_V": e1["piezo"], "v_pd1_raw": e1["v_raw"]}), "figS_failure_a_linear_cat1.csv")
save(pd.DataFrame({"panel": "b_linear_hold_lost", "time_s": t_s(e2), "phase": e2["state"].map(phase_lin),
                   "transmission_norm": mm(e2["v_raw2"]), "scan_voltage_V": e2["piezo"], "v_pd1_raw": e2["v_raw"]}), "figS_failure_b_linear_cat2.csv")
r1 = ex["rl1"].reset_index(drop=True)
rl0 = pd.read_csv(rl_files[0], comment="#")
ref_rl = rl0.loc[rl0["Mode"] == 1, "Raw_IN1"].median(); base_rl = r1["Raw_IN1"].median()
save(pd.DataFrame({"panel": "c_rl_hunt_timeout", "time_s": np.arange(len(r1)) * 0.0125, "phase": "hunt",
                   "transmission_norm": mm(r1["Norm_IN2"]), "scan_voltage_V": r1["OUT1_Voltage"],
                   "v_pd1_norm": (r1["Raw_IN1"] - base_rl) / (ref_rl - base_rl)}), "figS_failure_c_rl_timeout.csv")
a2 = ex["aimd2"].reset_index(drop=True)
a0 = pd.read_csv(aimd_files[0], comment="#"); hold = []
for _, g in a0.groupby("Trial"):
    fin = g.loc[g["Event_Code"] != 0, "Event_Code"]
    if len(fin) and fin.iloc[-1] == 2 and (g["Mode"] == 1).any():
        hold.append(g.loc[g["Mode"] == 1, "Raw_IN1"].median())
ref_a, base_a = np.median(hold), a2.loc[a2["Mode"] == 0, "Raw_IN1"].median()
save(pd.DataFrame({"panel": "d_aimd_hold_lost", "time_s": t_s(a2, "Time_ms"), "phase": a2["Mode"].map({0: "sweep", 1: "hold"}),
                   "transmission_norm": mm(a2["Raw_IN2"]), "scan_voltage_V": a2["Voltage_OUT1"],
                   "v_pd1_norm": (a2["Raw_IN1"] - base_a) / (ref_a - base_a)}), "figS_failure_d_aimd_cat2.csv")
