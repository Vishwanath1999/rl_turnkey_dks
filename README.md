# PhD Experimental Work: RL-Enabled Soliton Generation in Micro-Ring Resonators

Experimental data, analysis scripts, figures, and manuscripts for reinforcement-learning-based
control of soliton ("comb") generation and locking in micro-ring resonators, implemented with an
FPGA-based hunt-to-hold control loop.

## The main algorithm: `code/rl_pid_stab_test_indefinite.cpp`

This repository exists to test and document the algorithm in
[`code/rl_pid_stab_test_indefinite.cpp`](code/rl_pid_stab_test_indefinite.cpp). It runs on a
Red Pitaya (`rp.h` API) and loops indefinitely, alternating between a reinforcement-learning
**hunt** phase that finds a soliton comb and a **hold** phase that keeps it locked. The other
C++ files are earlier variants or baselines (see below).

**How it works**

1. **Calibration scan.** OUT1 is swept from +1 V to -1 V while IN1 (comb power) and IN2
   (transmission) are recorded. This gives the normalized ranges for both signals, the voltage
   of maximum comb power, and the RL search window (`v_at_max_power - 0.4 V` to `+ 0.3 V`). The
   scan is saved to `rl_data/calib_scan.csv` and logged to the metrics file with `Mode = -1`.
2. **RL hunt (`Mode = 0`).** An actor-critic agent steps OUT1 in small increments
   (at most 5 mV per 2.5 ms step) to find the comb.
   - State (5 values): normalized IN2, change in IN2, soft IN1, last action, and lock mode.
   - Features: 16 random Fourier features of the state.
   - Policy and value: linear in those features. The policy is Gaussian with a decaying
     exploration sigma, and the critic is a value function.
   - Learning: GAE(λ) advantages over 64-step rollouts, with γ = 0.99 and λ = 0.95.
   - Reward: `tanh`-shaped comb power, plus transmission guidance and a bias toward stepping
     voltage down.
3. **Comb detected.** When soft IN1 passes the power threshold (`POWER_WINDOW = 0.90`), the
   controller switches to hold mode and records the current IN1 as the setpoint.
4. **Hold (`Mode = 1`).** With `pid_use = true`, a PID loop on IN1 adjusts OUT1 with a
   clamped step size. With `pid_use = false`, the voltage is frozen. This second setting is the
   no-PID baseline for measuring how much the comb fluctuates on its own.
5. **Collapse and restart.** If IN1 falls below -0.5 (normalized), the comb is considered lost,
   the episode ends, and the hunt restarts. After more than 2 consecutive failed or sub-second
   episodes, the calibration scan is re-run. The hunt also restarts after
   `MAX_EPISODE_STEPS` (5000) steps without a lock.

**Output.** Every step is logged to `rl_data/rl_episode_metrics_pid_test.csv` with columns
`Time_Sec, Episode, Step, Soft_Reward, Norm_IN2, Soft_IN1, OUT1_Voltage, Mode`.
The first line is a `# METADATA` comment saying whether PID was on. Ctrl+C closes the file and
turns OUT1 off cleanly. These logs are the source of the `rl_episode_metrics_*stab_test*` and
`*pid_test*` CSVs in `csv/`, which feed the hold-time, PSD, Allan deviation and failure-mode
figures.

**Related code:** `rl_pid.cpp` and `relu_pid.cpp` are other RL + PID variants, and
`linear_optim_success.cpp`, `binary_search_scan.cpp` and `lock_bandwith.cpp` are
scan-based baselines and lock-bandwidth measurements.

## License and citation

Released under the MIT License **with a citation requirement**: any work that uses or adapts
this code, data or figures must cite this repository (see [`LICENSE`](LICENSE)). GitHub's
"Cite this repository" button uses [`CITATION.cff`](CITATION.cff).

```bibtex
@misc{sankar2026rlsoliton,
  author = {Sankar, Viswanathan},
  title  = {RL-Enabled Soliton Generation in Micro-Ring Resonators: Experimental Data and Control Code},
  year   = {2026},
  url    = {https://github.com/Vishwanath1999/phd_experimental_work}
}
```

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
