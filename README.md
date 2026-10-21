# PhD Experimental Work: RL-Enabled Soliton Generation in Micro-Ring Resonators

Experimental data, analysis scripts, figures, and manuscripts for reinforcement-learning-based
control of soliton ("comb") generation and locking in micro-ring resonators, implemented with an
FPGA-based hunt-to-hold control loop.

## Contents

- **Manuscripts / writeups**: conference and journal drafts (`Reinforcement_learning_enabled_turnkey_soliton_generation_in_microresonators.pdf`,
  `Reinforcement_Learning_for_Soliton_Generation_in_Micro-Ring_Resonators_conf.pdf`,
  `CLEO_2027.pdf`, supplementary material, `math_model.tex` and build artifacts).
- **Control code**: C++ sources for the FPGA control loop and scan routines
  (`rl_pid.cpp`, `rl_pid_stab_test_indefinite.cpp`, `relu_pid.cpp`, `lock_bandwith.cpp`,
  `linear_optim_success.cpp`, `binary_search_scan.cpp`).
- **Analysis scripts**: `aggregate_linear_scan_results.py`, `analyze_comb_lock_success.py`,
  and Jupyter notebooks (`fpga_rl_plot.ipynb`, `fpga_rl_plot2.ipynb`) used to process episode
  metrics and generate figures.
- **Episode metrics / scan data**: CSV logs of RL episodes and scans under various conditions
  (with/without PID, stability tests, disturbance tests, calibration scans), e.g.
  `rl_episode_metrics*.csv`, `data_bw_*_with_scan_result.csv`, `calib_scan.csv`,
  `silica_bistability.csv`, `silica_microcomb_bistability.csv`.
- **`17 Aug/`**: a dated snapshot of raw scope/scan data (`.mat`/`.png`/`.csv`) and episode
  metrics from that experiment session.
- **Figures**: generated plots (PDF/PNG/SVG) covering bistability curves, hunt-to-hold success
  rates and transition times, Pareto speed-vs-reliability tradeoffs, PSD/spectrum comparisons,
  failure-mode timelines, and RL control-loop/architecture diagrams.

## Layout

Files are grouped by type; the `17 Aug` session data is kept as a subfolder inside each type folder.

- `csv/`, `pdf/`, `svg/`, `png/`, `mat/`, `npz/`: data and figures by format
- `code/`: C++ control code, Python scripts, Jupyter notebooks
- `latex/`: `math_model.tex` and its build artifacts

Note: scripts and notebooks in `code/` use relative paths from the old flat layout and
need their paths updated before re-running.

## Notes

- Large video recordings (`.mov`/`.mp4`) and an unrelated personal document are excluded via
  `.gitignore` and not part of this repository.
- Figures are typically regenerated from the CSV episode metrics / scan data using the notebooks
  and scripts listed above.
