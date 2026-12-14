# RL-Enabled Soliton Generation in Micro-Ring Resonators

Control code for reinforcement-learning-based generation and locking of solitons ("combs") in
micro-ring resonators, implemented on an FPGA-based (Red Pitaya) hunt-to-hold control loop.

**Paper:** [Reinforcement learning enabled turnkey soliton generation in a 4H-SiC microresonator](https://arxiv.org/abs/2611.39622)
(arXiv:2611.39622)

<p align="center">
  <a href="data/plots/fig1.pdf"><img src="data/plots/fig1.png" alt="Calibration scan and optical spectra (CW, modulation instability, soliton)" width="720"></a>
  <br><em>Calibration scan with the optical spectra of the CW, modulation-instability and soliton states: the target the controller hunts for and holds (<a href="data/plots/fig1.pdf">PDF</a>).</em>
</p>

## Repository layout

```
code/
├── rl_pid_stab_test_indefinite.cpp   # main algorithm (hunt + hold, runs indefinitely)
├── rl_pid.cpp, relu_pid.cpp          # other RL + PID variants
├── linear_optim_success.cpp          # scan-based baseline
├── binary_search_scan.cpp            # scan-based baseline
└── lock_bandwith.cpp                 # lock-bandwidth measurement
data/                                 # CSV data behind each paper figure + plot_figures.py (see data/README.md)
videos/compressed.mp4                 # demonstration video
```

## The main algorithm: `code/rl_pid_stab_test_indefinite.cpp`

This repository documents the algorithm in
[`code/rl_pid_stab_test_indefinite.cpp`](code/rl_pid_stab_test_indefinite.cpp). It runs on a
Red Pitaya (`rp.h` API) and loops indefinitely, alternating between a reinforcement-learning
**hunt** phase that finds a soliton comb and a **hold** phase that keeps it locked. The other
C++ files are earlier variants or baselines (see below).

**Overview**

```mermaid
flowchart LR
    A["1. Calibrate<br/>scan voltage"] --> B["2. Hunt<br/>RL finds the comb"]
    B --> C["3. Hold<br/>PID keeps it locked"]
    C -- "comb lost" --> B
```

<details>
<summary>Detailed diagrams (click to expand)</summary>

**Algorithm flow**

```mermaid
flowchart TD
    A([Start]) --> B["Calibration scan<br/>OUT1 +1 V to -1 V, record IN1 and IN2<br/>(Mode = -1)"]
    B --> C["Set normalization ranges<br/>and RL search window"]
    C --> D["RL hunt (Mode = 0)<br/>actor-critic steps OUT1 (max 5 mV / 2.5 ms)"]
    D --> E{"Soft IN1 above<br/>POWER_WINDOW (0.90)?"}
    E -- "no, steps below MAX_EPISODE_STEPS" --> D
    E -- "no, MAX_EPISODE_STEPS reached" --> R
    E -- yes --> F["Comb detected<br/>store IN1 as setpoint"]
    F --> G{"pid_use?"}
    G -- true --> H["Hold (Mode = 1)<br/>PID on IN1 adjusts OUT1"]
    G -- false --> I["Hold (Mode = 1)<br/>OUT1 frozen (no-PID baseline)"]
    H --> J{"IN1 below -0.5<br/>(comb collapsed)?"}
    I --> J
    J -- no --> G
    J -- yes --> R["End episode"]
    R --> K{"More than 2 consecutive<br/>failed or sub-second episodes?"}
    K -- yes --> B
    K -- no --> D
    D -. "every step" .-> L[("Log to<br/>rl_episode_metrics_pid_test.csv")]
```

**RL agent (per hunt step)**

```mermaid
flowchart LR
    S["State (5)<br/>norm IN2, dIN2, soft IN1,<br/>last action, lock mode"] --> F["16 random<br/>Fourier features"]
    F --> P["Linear Gaussian policy<br/>(decaying sigma)"]
    F --> V["Linear critic<br/>V(s)"]
    P --> AC["Action: delta OUT1"]
    AC --> ENV["Red Pitaya<br/>OUT1 to ring, IN1/IN2 back"]
    ENV --> RW["Reward<br/>tanh(comb power) + transmission guidance<br/>+ downward-step bias"]
    ENV --> S
    RW --> U["GAE(lambda) update<br/>64-step rollouts, gamma 0.99, lambda 0.95"]
    V --> U
    U -. updates .-> P
    U -. updates .-> V
```

</details>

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
turns OUT1 off cleanly. These logs were the source of the hold-time, PSD, Allan deviation and failure-mode analyses
(the log files themselves are not included in this repository).

**Related code:** `rl_pid.cpp` and `relu_pid.cpp` are other RL + PID variants, and
`linear_optim_success.cpp`, `binary_search_scan.cpp` and `lock_bandwith.cpp` are
scan-based baselines and lock-bandwidth measurements.

## License and citation

Released under the MIT License **with a citation requirement**: any work that uses or adapts
this code, data or figures must cite this repository and the associated paper (see
[`LICENSE`](LICENSE)). Citation metadata for both is in [`CITATION.cff`](CITATION.cff).

Paper:

```bibtex
@misc{sankar2026reinforcementlearningenabledturnkey,
  title         = {Reinforcement learning enabled turnkey soliton generation in a 4H-SiC microresonator},
  author        = {Viswanathan Sankar and Alice Houard and Yongsheng Wang and Paolo Leonelli and Haiyan Ou and Arnaud Mussot and Matteo Conforti and Christophe Peucheret and Darko Zibar},
  year          = {2026},
  eprint        = {2611.39622},
  archivePrefix = {arXiv},
  primaryClass  = {physics.optics},
  url           = {https://arxiv.org/abs/2611.39622}
}
```

Repository:

```bibtex
@misc{sankar2026rlturnkeydks,
  author = {Sankar, Viswanathan},
  title  = {RL-Enabled Soliton Generation in Micro-Ring Resonators: Experimental Data and Control Code},
  year   = {2026},
  url    = {https://github.com/Vishwanath1999/rl_turnkey_dks}
}
```

## Data availability

The experimental data underlying this work is available from the author upon reasonable
request.
