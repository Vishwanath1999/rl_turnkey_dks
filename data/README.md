# Plot data for the paper figures

One CSV (or a small set) per data plot. Everything needed to redraw the figures is in this folder; no raw lab files are required.
Experimental-setup drawings and block diagrams are not data plots and are not included.

```bash
python3 -m venv .venv && source .venv/bin/activate     # from the repository root
pip install -r data/requirements.txt                   # numpy, pandas, scipy, matplotlib (pinned versions used for the committed plots)
cd data
python plot_figures.py --save                          # redraws every figure into data/plots/
```
```python
import plot_figures as pf      # run from this folder
pf.fig4()                      # or fig1, fig2b, fig3, figS_aimd, figS_failure
```
or `python plot_figures.py` (all figures) / `python plot_figures.py fig3 --save`.
`plot_figures.py` contains the plotting code that produced the paper figures (same sizes, fonts, ticks, grids, shading, arrows, annotations). Only the data loading differs: it reads these CSVs.
Pre-rendered PNG/PDF copies are in `plots/`.
`make_data.py` rebuilds the CSVs from the raw recordings (only for the authors; it has absolute paths at the top).

Time/voltage units: scan voltages are in volts at the Red Pitaya output (the laser controller applies 70 V/V + 70 V offset, see `fig1b`).

| Figure | File | Columns (keys) |
|---|---|---|
| **Fig. 1(b)** calibration sweep | `fig1b_calibration_scan.csv` | `pump_scan_voltage_V`, `scan_time_ms`, `v_pd1_mV`, `v_pd2_mV`, `v_pd1_norm`, `v_pd2_norm`, `soft_reward` |
| | `fig1b_markers.csv` | `key`,`value`: `zero_detuning_scan_voltage_V`, `scan_start_voltage_V`, `scan_stop_voltage_V` |
| **Fig. 1(c)** OSA spectra | `fig1c_osa_spectra.csv` | `wavelength_nm`, `cw_dBm`, `mi_dBm`, `dks_dBm`, `dks_sech2_fit_dBm` |
| | `fig1c_dks_fit_params.csv` | `key`,`value`: `sech2_peak_dBm`, `sech2_center_nm`, `sech2_width_nm`, `r_squared_comb_teeth`, `filter_band_lo_nm`, `filter_band_hi_nm` |
| **Fig. 2(b)** representative run | `fig2b_representative_run.csv` | `time_s`, `phase` (calibration/hunt/hold), `scan_voltage_V`, `reward`, `reward_smooth` |
| | `fig2b_osa_spectra.csv` | `wavelength_nm`, `cw_dBm`, `dks_dBm` (insets) |
| **Fig. 3(a)** success rates | `fig3a_success_rates.csv` | `method`, `slope_V_per_s`, `passes`, `total`, `success_rate_pct`, `wilson_lower_pct`, `wilson_upper_pct` |
| **Fig. 3(b)** transition times | `fig3b_transition_times.csv` | `trial_id`, `source_file`, `episode`, `reached_hold`, `transition_time_s`, `hold_duration_s`, `success` (hold >= 9.9 s; histogram uses `success==True`) |
| | `fig3b_lognormal_fit_curve.csv` | `transition_time_s`, `lognormal_fit_counts` |
| | `fig3b_summary.csv` | `key`,`value`: `n_trials`, `mean_s`, `std_s`, `median_s`, `lognormal_shape`, `lognormal_scale_s`, `lognormal_r2`, `histogram_bins` |
| **Fig. 3(c)** hold time | `fig3c_mean_hold_time.csv` | `condition`, `mean_hold_time_s_plotted`, `mean_hold_time_s_from_episode_file`, `note` |
| | `fig3c_hold_time_per_episode.csv` | `condition`, `source_file`, `episode`, `hold_time_s` |
| **Fig. 4** disturbance recovery | `fig4_time_series.csv` | `time`, `episode`, `step`, `mode` (0 hunt, 1 hold), `scan_voltage_V`, `reward`, `reward_smooth` |
| | `fig4_hunt_transitions.csv` | `trial_number`, `episode`, `hunt_start_s`, `transition_s`, `hunt_duration_s`, `role` (`first_untrained`, `shortest_recapture`, `longest_recapture`) |
| **Supp.** AIMD slope | `figS_aimd_slope_vs_trial.csv` | `global_trial`, `run`, `trial`, `slope_V_per_s`, `status` |
| **Supp.** speed vs reliability | `figS_pareto_success_vs_time.csv` | Fig. 3(a) columns + `median_time_s`, `q1_time_s`, `q3_time_s` |
| **Supp.** failure modes | `figS_failure_a_linear_cat1.csv`, `..._b_linear_cat2.csv`, `..._c_rl_timeout.csv`, `..._d_aimd_cat2.csv` | `panel`, `time_s`, `phase`, `transmission_norm`, `scan_voltage_V` (+ `v_pd1_raw` in a, b; `v_pd1_norm` in c, d) |
| | `figS_failure_outcomes.csv` | `method`, `group`, `global_trial`, `original_id`, `status` (`pass`, `fail_cat1_comb_not_found`, `fail_cat2_hold_lost`) |

Panels (b.1–b.3) of Fig. 4 are windows of `fig4_time_series.csv` around the `role` rows of `fig4_hunt_transitions.csv`
(from 0.5 s before `hunt_start_s` to 1 s after `transition_s`); panel (c) is `hunt_duration_s` against `trial_number`.

## Things to know when reusing the data

* **Success counting.** RL "success" in Fig. 3(a)/S-outcomes means the trial reached the hold phase at least once (98/100).
  Fig. 3(b) uses only trials that also held for >= 9.9 s (97 trials), so one trial that locked and was lost immediately is excluded there.
* **Fig. 3(c), "With PID" bar.** The value 1448 s is a constant typed into the original plotting notebook. It is not reproduced by the per-episode
  file shipped here (`rl_episode_stab_test_new.csv`, mean 92.6 s, runs capped at 100 s) or by any other recording we checked. Its source should be confirmed.
* **Time base.** Step counts are converted to seconds with 2.5 ms per control step (as in the original analysis scripts); the supplement quotes a
  measured median step of about 2.7 ms.
* **Logging stride.** The success-measurement RL logs record every 5th control step; per-row differences in those files are 5-step sums, not single actions.
