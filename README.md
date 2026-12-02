# imu-gait-events

Detect **heel strike** (initial contact, IC) and **toe-off** (final contact, FC) from a single thigh-worn IMU, and compare two published signal-processing methods against force-insole reference events.

The evaluation below was produced by the commands in [Reproduce](#reproduce) on the public Lendt (2025) dataset (21 subjects, 104 walking trials, 13,817 IC and 13,831 FC reference events). Neither method is trained, so there is no train/test split and no subject leakage.

<p>
  <img src="figures/metrics_by_condition.png" alt="F1 and MAE by walking condition for both methods" width="900">
</p>

## Quick start

Python 3.10 or later. No dataset download is required for this path:

```bash
git clone https://github.com/liuzijunnn-ops/imu-gait-events.git
cd imu-gait-events
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
imu-gait-events demo        # synthetic thigh IMU; also: python -m imu_gait_events demo
pytest                      # unit tests on known-timing signals
```

The demo is a smoke test with designed event times, not the Lendt (2025) evaluation below. GitHub Actions runs `pytest` and `imu-gait-events demo` on Python 3.10 and 3.12. To reproduce the tables and figures in this README, see [Reproduce](#reproduce).

## Problem

Spatiotemporal gait metrics used in sports science and clinical monitoring — stride time, stance time, swing time, cadence — start from reliable IC and FC times. Laboratory force plates and instrumented insoles remain the reference, but they do not travel well outside the lab. A single thigh-worn accelerometer is already common in free-living activity studies. The question this repository asks, and answers with public data, is how well two literature methods recover ipsilateral IC and FC from that one sensor.

## Methods

Both detectors operate on a single trial of tri-axial thigh acceleration in units of *g*. They return IC and FC times in seconds for the instrumented leg.

### Gurchiek et al. (2020) — long-axis filtering

Implemented from:

> Gurchiek, R. D., Garabed, C. P., & McGinnis, R. S. (2020). Gait event detection using a thigh-worn accelerometer. *Gait & Posture, 80*, 214–216. https://doi.org/10.1016/j.gaitpost.2020.06.004

The thigh long-axis acceleration is low-pass filtered at the step frequency, the stride frequency, and five times the stride frequency. **Foot-off** is the larger peak in the step-frequency-filtered signal just prior to a local minimum of the stride-frequency-filtered signal. **Foot-contact** is the positive-going 1 *g* crossing of the 5×stride-frequency-filtered signal after each foot-off, with linear interpolation of the crossing time.

Implementation details that the short communication does not specify, and that were therefore fixed *a priori* (not tuned on this dataset):

- The long-axis is the accelerometer axis whose trial mean is closest to ±1 *g*. The polarity is flipped when that mean is negative, so standing gravity is approximately +1 *g*, matching the paper’s crossing rule.
- Stride period is taken from the first strong autocorrelation peak of the long-axis signal (`f_str = 1 / T_str`, `f_stp = 2 f_str`). A naïve power-spectrum peak is often the step-frequency harmonic rather than the stride fundamental, especially in slow walking.
- Filters are 4th-order, zero-phase Butterworth. Local minima are at least 0.6 stride periods apart. The “larger peak just prior” is the highest peak in the 0.8 stride-period window before each minimum.

### TKEO — Lozano-García et al. (2024)

The processing chain follows Lozano-García et al., who extended a shank Teager–Kaiser energy-operator (TKEO) detector to thigh anteroposterior acceleration. Johnson et al. (2025) applied the same chain to a thigh-worn ActivPAL.

> Lozano-García, M., Doheny, E. P., Mann, E., Morgan-Jones, P., Drew, C., Busse-Morris, M., & Lowery, M. M. (2024). Estimation of gait parameters in Huntington’s disease using wearable sensors in the clinic and free-living conditions. *IEEE Transactions on Neural Systems and Rehabilitation Engineering, 32*, 2239–2249. https://doi.org/10.1109/TNSRE.2024.3407887
>
> Johnson, T., Kuntapun, J., Childs, C., & Kerr, A. (2025). Thigh-worn sensor for measuring initial and final contact during gait in a mobility impaired population: Validation study. *JMIR Biomedical Engineering, 10*, e80308. https://doi.org/10.2196/80308

In short: high-pass the AP acceleration at 0.5 Hz, compute the discrete TKEO, smooth with a 75 ms moving maximum and a 125 ms moving average, pick two passes of energy peaks, and cluster peaks into IC and FC. The cluster whose median (time-to-next) / (time-since-previous) is smaller is labelled FC (the event followed by the shorter interval). If that assignment would make the median IC→FC interval shorter than FC→IC, the labels are swapped, because walking stance is longer than swing.

The Lendt CSVs do not name the *y*/*z* axes. The AP input is taken as the non-longitudinal axis with the largest standard deviation (a sagittal-plane proxy for a laterally mounted sensor). The discrete TKEO is the central-difference form of ψ = (dx/dt)² − x d²x/dt², which matches Lozano-García et al., Eq. (1). Johnson et al., Eq. (2) writes a minus in the last term; that sign does not follow from the expansion, so the plus form is used here.

## Dataset

[Lendt, C. (2025). Thigh-Worn Accelerometry and Gait Event Detection (1.0.0). Zenodo.](https://doi.org/10.5281/zenodo.17629131) Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Download: https://zenodo.org/records/17629131/files/zenodo.zip?download=1 (md5 `e78b5b64494031203f2b018f5aa7354c`).

Companion preprint:

> Lendt, C., Grimmer, M., Froboese, I., & Stewart, T. (2025). Gait analysis for thigh-worn accelerometry: A data processing pipeline using data-driven approaches. *medRxiv*. https://doi.org/10.1101/2025.11.18.25339671

What we use:

- **Participants:** 21 healthy adults (folders P1–P3, P6, P7, P9–P24; P7 has no outdoor trial).
- **Trials:** treadmill walking at 2, 3, 4 and 5 km/h (about 2 min each) and a preferred-speed outdoor walk of about 5 min (`walking_fl`). 104 trials in total.
- **Sensor:** Axivity AX6 IMU on the **lateral thigh of the dominant leg**, mid-thigh, sampled at **100 Hz**. Columns `x`, `y`, `z` are acceleration in *g*. The long axis is consistently `x` (trial mean ≈ −1 *g*).
- **Reference events:** vertical GRF from **loadsol pro** force-sensing insoles, sampled at 100 Hz and synchronised to the IMU. IC and FC were identified with an adaptive threshold of 25 N plus the 10th percentile of the trial GRF, checked for alternation, then **visually inspected and manually corrected**. Flags in columns `IC` and `FC` mark the instrumented (dominant) leg only.

Raw recordings are not stored in this repository. They are downloaded by the command below. Please cite Lendt (2025) if you use them.

This project does **not** use the companion preprint’s trained temporal convolutional network. The two methods evaluated here are independent, classical detectors.

## Install

See [Quick start](#quick-start) for a complete install. From an already-cloned repository:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Reproduce

First confirm the detectors on the bundled synthetic trial (no download):

```bash
imu-gait-events demo
```

On the copy shipped in this repository, that command recovers all 17 designed final-contact events with the Gurchiek detector (F1 0.944, MAE 40.0 ms) and all 17 designed initial-contact and final-contact events with the TKEO detector (F1 1.000, MAE 10.0 ms). Gurchiek initial-contact times come from a 1 *g* crossing of a filtered signal and are not recovered on this stylised waveform (see the outdoor discussion in [Results](#results)); that stage is evaluated on the force-insole dataset.

One command then downloads the Lendt (2025) archive if needed, runs both detectors on every trial, and writes the tables and figures:

```bash
imu-gait-events run
```

Equivalent two-step path:

```bash
imu-gait-events download          # → data/raw/ (gitignored)
imu-gait-events evaluate          # → results/*.csv, results/summary.md, figures/*.png
```

Optional flags: `--data-dir`, `--output-dir`, `--figure-dir`, `--tolerance-ms` (default 60).

Unit tests do not need the dataset:

```bash
pytest
```

## Results

A detection is a **true positive** if it falls within **±60 ms** of a unique reference event of the same type. Timing errors are reported only for true positives, as (detected − reference) in milliseconds. Positive values mean the detection is late. Full-precision tables are in [`results/`](results/).

### Overall (all 104 trials)

| Method | Event | N ref | Precision | Recall | F1 | Mean error (ms) | Median error (ms) | MAE (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gurchiek et al. (2020) | IC | 13817 | 0.569 | 0.567 | 0.568 | −27.2 | −31.1 | 31.3 |
| Gurchiek et al. (2020) | FC | 13831 | 0.822 | 0.818 | 0.820 | −10.3 | −10.0 | 21.1 |
| TKEO (Lozano-García et al., 2024) | IC | 13817 | 0.579 | 0.483 | 0.527 | −13.9 | −20.0 | 21.6 |
| TKEO (Lozano-García et al., 2024) | FC | 13831 | 0.557 | 0.466 | 0.508 | 20.8 | 30.0 | 30.6 |

Gurchiek et al. is the stronger overall method, mainly because **foot-off is detected reliably** (F1 0.820, MAE 21.1 ms). Overall IC performance is pulled down by outdoor walking, as the condition table shows.

### By condition

| Method | Event | Condition | N ref | Precision | Recall | F1 | MAE (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gurchiek et al. (2020) | IC | Treadmill 2 km/h | 1526 | 0.615 | 0.610 | 0.612 | 24.0 |
| Gurchiek et al. (2020) | IC | Treadmill 3 km/h | 1893 | 0.787 | 0.779 | 0.783 | 27.5 |
| Gurchiek et al. (2020) | IC | Treadmill 4 km/h | 2153 | 0.750 | 0.745 | 0.747 | 29.7 |
| Gurchiek et al. (2020) | IC | Treadmill 5 km/h | 2348 | 0.807 | 0.802 | 0.805 | 29.3 |
| Gurchiek et al. (2020) | IC | Outdoor overground | 5897 | 0.328 | 0.329 | 0.329 | 40.9 |
| Gurchiek et al. (2020) | FC | Treadmill 2 km/h | 1535 | 0.397 | 0.393 | 0.395 | 33.0 |
| Gurchiek et al. (2020) | FC | Treadmill 3 km/h | 1888 | 0.696 | 0.691 | 0.693 | 24.9 |
| Gurchiek et al. (2020) | FC | Treadmill 4 km/h | 2155 | 0.899 | 0.892 | 0.895 | 17.0 |
| Gurchiek et al. (2020) | FC | Treadmill 5 km/h | 2351 | 0.935 | 0.928 | 0.931 | 16.3 |
| Gurchiek et al. (2020) | FC | Outdoor overground | 5902 | 0.898 | 0.899 | 0.899 | 22.3 |
| TKEO (Lozano-García et al., 2024) | IC | Treadmill 2 km/h | 1526 | 0.117 | 0.047 | 0.067 | 28.8 |
| TKEO (Lozano-García et al., 2024) | IC | Treadmill 3 km/h | 1893 | 0.303 | 0.229 | 0.261 | 23.5 |
| TKEO (Lozano-García et al., 2024) | IC | Treadmill 4 km/h | 2153 | 0.637 | 0.549 | 0.590 | 17.7 |
| TKEO (Lozano-García et al., 2024) | IC | Treadmill 5 km/h | 2348 | 0.683 | 0.639 | 0.660 | 14.6 |
| TKEO (Lozano-García et al., 2024) | IC | Outdoor overground | 5897 | 0.642 | 0.591 | 0.615 | 25.5 |
| TKEO (Lozano-García et al., 2024) | FC | Treadmill 2 km/h | 1535 | 0.340 | 0.137 | 0.196 | 22.5 |
| TKEO (Lozano-García et al., 2024) | FC | Treadmill 3 km/h | 1888 | 0.659 | 0.502 | 0.570 | 26.5 |
| TKEO (Lozano-García et al., 2024) | FC | Treadmill 4 km/h | 2155 | 0.660 | 0.571 | 0.612 | 30.9 |
| TKEO (Lozano-García et al., 2024) | FC | Treadmill 5 km/h | 2351 | 0.486 | 0.456 | 0.470 | 39.2 |
| TKEO (Lozano-García et al., 2024) | FC | Outdoor overground | 5902 | 0.549 | 0.506 | 0.527 | 29.2 |

Two patterns are clear:

1. **Gurchiek foot-off is strong from 4 km/h through outdoor walking** (FC F1 0.895, 0.931, and 0.899). It is weaker at 2 km/h (FC F1 0.395), where the long-axis waveform is less peaked.
2. **Gurchiek foot-contact collapses outdoors** (IC F1 0.329), even though treadmill IC F1 is 0.61–0.81. In faster outdoor steps the 5×stride-frequency-filtered long-axis signal often crosses +1 *g* already in mid-swing, so the first crossing after foot-off is systematically early. The TKEO detector is weaker on the treadmill, especially at 2–3 km/h, but **beats Gurchiek on outdoor IC** (F1 0.615 vs 0.329).

<p>
  <img src="figures/example_treadmill.png" alt="Example traces for subject P1 walking at 4 km/h" width="900">
</p>

<p>
  <img src="figures/example_outdoor.png" alt="Example traces for subject P1 walking outdoors" width="900">
</p>

<p>
  <img src="figures/error_histograms.png" alt="True-positive timing error histograms" width="900">
</p>

On true-positive events, Gurchiek IC detections tend to be early (median −31.1 ms). TKEO IC errors are smaller in MAE (21.6 ms) but that figure is conditional on a detection falling inside the ±60 ms window. Per-trial and per-subject tables are in [`results/trial_metrics.csv`](results/trial_metrics.csv) and [`results/summary_by_subject.csv`](results/summary_by_subject.csv).

## Limitations

- The dataset covers **healthy-adult walking** only. Running, pathological gait, and other placements are out of scope.
- Events are for the **dominant / instrumented leg**. The methods do not estimate the contralateral side from this one sensor.
- The published Gurchiek 1 *g* IC rule is sensitive to mid-swing long-axis acceleration above 1 *g*. That is a property of the rule, not a hidden parameter we “fixed” after seeing the outdoor numbers.
- The TKEO AP axis is inferred from variance, and the original papers used anterior-thigh or explicitly AP channels. Some of the slow-walking failures may come from that difference, from energy peaks that are weak at 2 km/h, or from clustering errors.
- Reference IC/FC come from insole GRF rather than laboratory force plates. The dataset authors applied an adaptive threshold and manual review; residual labelling error is still possible.
- Filters are zero-phase (non-causal) and use the whole trial to estimate stride period, so the implementation is for **offline** analysis.
- Subject P7 has treadmill trials only.

## Project layout

```
src/imu_gait_events/   # installable package
  data.py              # Zenodo download, CSV loader
  gurchiek.py          # Gurchiek et al. (2020) detector
  tkeo.py              # Lozano-García et al. (2024) TKEO detector
  metrics.py           # ±tolerance matching, F1, timing error
  evaluate.py          # batch evaluation and figure writers
  synthetic.py         # known-timing thigh IMU for the demo and tests
  cli.py               # imu-gait-events demo | download | evaluate | run
tests/                 # unit tests and a CLI demo smoke test (no download)
.github/workflows/     # pytest + demo on Python 3.10 and 3.12
figures/               # example traces, error histograms, condition bars
results/               # CSV tables from the evaluation in this README
```

## Licence

The **code** in this repository is [MIT](LICENSE). The **dataset** is CC BY 4.0 and remains copyright Claas Lendt; it is not redistributed here. If you use the data, cite Lendt (2025) and the companion preprint.

## 中文简介

本仓库从单侧大腿 IMU 检测着地（initial contact / 足跟着地）和离地（final contact / 足尖离地），并在公开的 Lendt（2025）数据集上比较两种文献方法。参考事件来自压力鞋垫地面反力，经过自适应阈值和人工校对。两种方法都无需训练，因此不存在被试泄漏。

在全部 104 次试验、约 1.4 万个参考事件上，Gurchiek 等（2020）的长轴滤波方法整体更好，离地检测 F1 为 0.820（真阳性时间误差 MAE 21.1 ms）；4–5 km/h 跑台和户外离地 F1 分别达到 0.895、0.931 和 0.899。其着地检测在户外明显下降（F1 0.329），因为摆动中期长轴加速度已经越过 1 *g*，与论文中的过零规则冲突。基于 Teager–Kaiser 能量算子的方法整体较弱，但户外着地（F1 0.615）好于 Gurchiek。两种方法在 2 km/h 慢走时都明显变差。原始数据需按 CC BY 4.0 引用后自行下载，不包含在本仓库中。安装后可先运行 `imu-gait-events demo`：它只使用仓库内的合成大腿 IMU，不下载数据集，用来确认两条检测链路可以跑通。
