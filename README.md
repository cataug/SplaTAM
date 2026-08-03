<div align="center">

# SplatGuard

### Reliability-Aware Failure Prediction and Intervention for 3D Gaussian SLAM

An experimental reliability layer for
**[SplaTAM: Splat, Track & Map 3D Gaussians for Dense RGB-D SLAM](https://github.com/spla-tam/SplaTAM)**

<br>

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python\&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3-EE4C2C?logo=pytorch\&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.1-76B900?logo=nvidia\&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Base](https://img.shields.io/badge/Base-SplaTAM%20CVPR%202024-blue)](https://github.com/spla-tam/SplaTAM)
[![License](https://img.shields.io/badge/License-BSD--3--Clause-lightgrey)](LICENSE)

<br>

**Detect degradation before trajectory collapse.
Estimate risk from temporal diagnostics.
Intervene only when the expected reliability gain justifies the cost.**

</div>

---

## Overview

SplatGuard extends SplaTAM with a reproducible framework for studying **failure prediction, calibrated risk estimation, and selective intervention in Gaussian SLAM**.

Standard SLAM evaluation normally reports accuracy after a sequence has finished. SplatGuard instead asks a more operational question:

> Can an online system recognize that tracking or mapping is becoming unreliable early enough to take a useful corrective action?

The framework instruments the SplaTAM tracking and mapping loop, records frame-level diagnostics, constructs future-failure labels, trains temporal risk models, and evaluates intervention policies under synthetic corruptions and real RGB-D disturbances.

The repository contains:

* an instrumented SplaTAM runner;
* frame-level diagnostic collection;
* corruption-aware experiment generation;
* future-failure label construction;
* temporal risk-model training;
* fixed and NSGA-II policy optimization;
* baseline and final evaluation manifests;
* resumable experiment execution;
* partial-result extraction;
* paper-ready tables and visualizations.

---

## Motivation

A Gaussian SLAM system may continue producing plausible renderings even while its pose estimate is degrading. A reliability layer should therefore distinguish between:

* normal variation that does not require intervention;
* recoverable degradation that benefits from additional refinement;
* severe instability for which continued map updates may be harmful.

SplatGuard treats intervention as a constrained decision problem rather than a binary failure detector.

The current action space is:

| Action     | Meaning                                 |
| ---------- | --------------------------------------- |
| **Accept** | Continue normal tracking and mapping    |
| **Refine** | Allocate additional optimization effort |
| **Freeze** | Temporarily suppress unsafe map updates |

The framework does **not** claim to implement a full relocalization subsystem. Its purpose is to evaluate whether diagnostic evidence can support safer online decisions using interventions available within the current SplaTAM execution loop.

---

## System Architecture

```mermaid
flowchart LR
    A[RGB-D Stream] --> B[Corruption Layer]
    B --> C[SplaTAM Tracking]
    C --> D[SplaTAM Mapping]

    C --> E[Frame Diagnostics]
    D --> E

    E --> F[Temporal Window]
    F --> G[Risk Model]
    G --> H[Calibrated Failure Risk]

    H --> I{Intervention Policy}
    I -->|Low risk| J[Accept]
    I -->|Recoverable risk| K[Refine]
    I -->|Unsafe update| L[Freeze]

    J --> C
    K --> C
    L --> D

    E --> M[Trajectory and Runtime Metrics]
    I --> M
    M --> N[Reports, Tables and Figures]
```

---

## Core Research Questions

SplatGuard is designed around four questions:

1. **Early warning**
   Can frame-level tracking and mapping diagnostics predict future trajectory degradation?

2. **Calibration**
   Does the reported risk correspond to the observed probability of failure?

3. **Selective intervention**
   Can a policy reduce false-safe behavior without intervening on every frame?

4. **Generalization**
   Do failure predictors and policies transfer across scenes, corruption types, severities, and real RGB-D sequences?

---

## Evaluated Disturbances

The experiment generator supports several failure regimes:

| Disturbance        | Purpose                                              |
| ------------------ | ---------------------------------------------------- |
| `clean`            | Reference operation without injected corruption      |
| `motion_blur`      | Tests sensitivity to degraded visual evidence        |
| `depth_noise`      | Tests robustness to corrupted geometric observations |
| `rgb_depth_desync` | Tests temporal misalignment between RGB and depth    |
| `missing_depth`    | Tests incomplete geometric evidence                  |
| Real TUM sequences | Tests camera kidnapping, motion, and dynamic content |

Corruptions are evaluated at multiple severity levels. The default protocol separates scenes into training, validation, test, cross-scene, and real-sequence groups.

---

## Experimental Protocol

The default manifest uses the following roles:

| Dataset / scene               | Role                              |
| ----------------------------- | --------------------------------- |
| Replica `room0`               | Training                          |
| Replica `office0`             | Training                          |
| Replica `room1`               | Validation                        |
| Replica `office1`             | Test                              |
| Replica `office2`             | Additional cross-scene evaluation |
| TUM RGB-D kidnapping sequence | Real disturbance evaluation       |
| TUM RGB-D person sequence     | Dynamic-scene evaluation          |

The repository does not include raw Replica or TUM RGB-D data.

Dataset locations are controlled by the generated experiment configurations and data YAML files.

---

## Repository Structure

```text
SplaTAM/
├── splatguard/
│   ├── cli.py
│   ├── pipeline.py
│   ├── runtime.py
│   └── ...
│
├── scripts/
│   ├── splatam.py
│   ├── splatguard_slam.py
│   ├── patch_splatam.py
│   ├── smoke_splatguard.py
│   ├── collect_partial_statistics.py
│   ├── make_wow_stats_figures.py
│   ├── make_wow_qual_panels.py
│   └── ...
│
├── configs/
│   ├── data/
│   ├── replica/
│   ├── tum/
│   └── ...
│
├── datasets/
│   └── gradslam_datasets/
│
├── splatguard_artifacts/
│   ├── generated_configs/
│   ├── experiment_manifest.csv
│   ├── final_experiment_manifest.csv
│   ├── partial_statistics_*/
│   └── paper_ready_partial_*/
│
├── figures_stats_wow/
├── figures_qualitative_wow/
├── constraints_splatguard.txt
├── requirements.txt
└── LICENSE
```

### Important runners

* `scripts/splatam.py`
  Base SplaTAM execution script.

* `scripts/splatguard_slam.py`
  Instrumented runner used by SplatGuard experiments.

* `splatguard/pipeline.py`
  Experiment generation, execution, status handling, and artifact management.

* `splatguard/runtime.py`
  Online diagnostic collection and intervention logic.

* `splatguard/cli.py`
  Command-line interface for the complete workflow.

---

## Installation

### 1. Clone the repository

```bash
git clone --recursive git@github.com:cataug/SplaTAM.git
cd SplaTAM
```

If the repository was cloned without submodules:

```bash
git submodule update --init --recursive
```

### 2. Create the environment

```bash
conda create -n splatguard python=3.10 -y
conda activate splatguard
```

### 3. Install PyTorch

The development environment uses PyTorch 2.3 with CUDA 12.1:

```bash
pip install \
    torch==2.3.0 \
    torchvision==0.18.0 \
    --index-url https://download.pytorch.org/whl/cu121
```

### 4. Install Python dependencies

```bash
pip install \
    -r requirements.txt \
    -c constraints_splatguard.txt
```

The supplied constraints keep the tested NumPy and OpenCV versions compatible with the SLAM and evaluation stack.

### 5. Build the Gaussian rasterizer

```bash
pip install ./diff-gaussian-rasterization-w-depth
```

For a local CUDA 12.1 installation, a compatible build environment can be configured as follows:

```bash
export CUDA_HOME=/usr/local/cuda-12.1
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

export CC=gcc-12
export CXX=g++-12
export CUDAHOSTCXX=g++-12

export TORCH_CUDA_ARCH_LIST="8.0"
export MAX_JOBS=8
```

Change `TORCH_CUDA_ARCH_LIST` for a different GPU architecture.

---

## Dataset Setup

### Replica

The expected structure is:

```text
data/
└── Replica/
    ├── room0/
    ├── room1/
    ├── room2/
    ├── office0/
    ├── office1/
    ├── office2/
    ├── office3/
    └── office4/
```

Replica can also be downloaded using the upstream helper:

```bash
bash bash_scripts/download_replica.sh
```

### TUM RGB-D

Download the required sequences from the TUM RGB-D benchmark or use the upstream helper:

```bash
bash bash_scripts/download_tum.sh
```

The project currently targets Freiburg2 camera intrinsics. The corresponding configuration is stored under:

```text
configs/data/TUM/
```

Raw datasets, downloaded archives, local environments, model weights, and large run directories are intentionally excluded from Git.

---

## Environment Check

Run the project doctor before starting experiments:

```bash
python -m splatguard.cli doctor
```

A valid environment should report successful checks for:

* project root;
* base and instrumented runners;
* dataset availability;
* PyTorch;
* NumPy and analysis dependencies;
* CUDA;
* Gaussian rasterizer.

---

## Smoke Tests

### CPU-level framework test

```bash
python scripts/smoke_splatguard.py
```

This validates the SplatGuard runtime and synthetic diagnostic path without launching a complete SLAM sequence.

### GPU integration test

```bash
python -m splatguard.cli smoke-gpu
```

The GPU smoke test runs a short corrupted Replica sequence and verifies:

* RGB-D loading;
* tracking;
* mapping;
* Gaussian rasterization;
* final evaluation;
* frame diagnostics;
* trajectory summary generation.

A successful smoke test reports:

```text
[OK] GPU smoke rows=40 missing_columns=[]
```

---

## Complete Experiment Workflow

### 1. Generate the baseline manifest

```bash
python -m splatguard.cli build-baseline
```

This creates the baseline experiment configurations and manifest.

### 2. Run baseline experiments

```bash
python -m splatguard.cli run-baseline \
    --max-hours 18 \
    --retry-failed
```

Completed runs are skipped automatically. Runs with a previous failure marker are retried when `--retry-failed` is supplied.

### 3. Construct future-failure labels

```bash
python -m splatguard.cli label --horizon 10
```

The label horizon defines how far into the future the diagnostic window should anticipate degradation.

### 4. Train temporal risk models

```bash
python -m splatguard.cli train --window 10
```

The temporal window controls the amount of recent diagnostic history available to the model.

### 5. Run ablations

```bash
python -m splatguard.cli ablate
```

Ablations measure the contribution of diagnostic groups and model components.

### 6. Optimize the intervention policy

```bash
python -m splatguard.cli optimize
```

The optimizer searches for policies that balance:

* failure exposure;
* false-safe decisions;
* intervention frequency;
* additional computational cost;
* trajectory quality.

The optimized policy is compared with a fixed policy.

### 7. Generate final experiments

```bash
python -m splatguard.cli build-final
```

### 8. Run policy evaluation

```bash
python -m splatguard.cli run-final \
    --max-hours 5 \
    --retry-failed
```

### 9. Generate the report

```bash
python -m splatguard.cli report
```

---

## Monitoring and Resuming

Check the current experiment state with:

```bash
python -m splatguard.cli status
```

Run directories use explicit markers:

```text
DONE.json
FAILED.json
```

A completed run should also contain its frame diagnostics and trajectory summary.

The execution pipeline is designed to be resumable:

* `DONE.json` runs are skipped;
* `FAILED.json` runs can be retried;
* pending configurations remain in the manifest;
* result extraction can run while another experiment is active.

---

## Collected Diagnostics

The instrumented runner records frame-level signals associated with tracking, mapping, and intervention decisions.

Depending on the configuration, artifacts may include:

* frame index and timestamp;
* tracking and mapping losses;
* RGB and depth residuals;
* pose-change statistics;
* Gaussian-map statistics;
* keyframe behavior;
* corruption metadata;
* temporal risk score;
* selected action;
* intervention state;
* per-frame runtime;
* direct translational and rotational errors.

The exact columns are stored in each run’s `frame_diagnostics.csv`.

---

## Evaluation Metrics

### Trajectory metrics

* ATE RMSE;
* median ATE;
* 95th-percentile ATE;
* translational RPE;
* rotational RPE;
* direct translation error;
* direct rotation error.

### Reliability metrics

* future-failure detection;
* false-safe rate;
* risk calibration;
* intervention rate;
* refine rate;
* freeze rate.

### Computational metrics

* mean frame runtime;
* optimization overhead;
* intervention frequency;
* policy cost.

### Reconstruction metrics

Where available, the underlying SplaTAM evaluation also reports:

* PSNR;
* depth RMSE;
* depth L1;
* MS-SSIM;
* LPIPS.

---

## Result Artifacts

A completed run generally follows this layout:

```text
splatguard_artifacts/runs/<stage>/<run_id>/
├── frame_diagnostics.csv
├── trajectory_summary.json
├── DONE.json
└── SplaTAM output files
```

The principal experiment-level artifacts are:

```text
splatguard_artifacts/
├── experiment_manifest.csv
├── final_experiment_manifest.csv
├── generated_configs/
├── partial_statistics_*/
└── paper_ready_partial_*/
```

Large raw run outputs are not committed to the repository.

Compact CSV, JSON, LaTeX, and figure artifacts are retained when suitable for reproducibility and paper preparation.

---

## Partial Statistics

A read-only snapshot can be created while the main experiment process is still running:

```bash
python scripts/collect_partial_statistics.py
```

The collector does not modify active runs.

It produces a timestamped folder containing files such as:

```text
partial_statistics_YYYYMMDD_HHMMSS/
├── run_status.csv
├── status_counts.csv
├── completed_runs.csv
├── partial_and_running_runs.csv
├── failed_runs.csv
├── key_metrics_per_run.csv
├── numeric_statistics_per_run.csv
├── numeric_statistics_pooled.csv
├── json_metrics_all.csv
├── merged_csv/
├── runs/
└── logs/
```

Only runs with valid completed artifacts should be used for scientific comparisons.

A stale `FAILED.json` created by an earlier launcher or configuration error is not equivalent to an algorithmic SLAM failure.

---

## Paper-Ready Statistics

Paper-ready summaries are derived from completed `trajectory_summary.json` records only.

Typical outputs include:

```text
paper_ready_partial_YYYYMMDD_HHMMSS/
├── complete_trajectory_runs.csv
├── table_by_scene.csv
├── table_by_split.csv
├── table_by_corruption.csv
├── table_scene_corruption.csv
├── paired_clean_comparison.csv
├── top10_ate_failures.csv
├── table_by_scene.tex
├── table_by_corruption.tex
├── summary.json
└── SUMMARY.txt
```

Running, partial, empty, and launcher-failed configurations are excluded from the paper-ready trajectory tables.

---

## Visualization

### Quantitative figures

```bash
python scripts/make_wow_stats_figures.py
```

Generated files are written to:

```text
figures_stats_wow/
```

The visualization suite includes:

1. scene-level accuracy/runtime trade-off;
2. corruption and severity heatmap;
3. ranked hard-run analysis;
4. split-wise grouped comparison;
5. runtime–accuracy frontier;
6. scene-level run distribution.

Both PNG and PDF outputs are generated for paper use.

### Qualitative panels

```bash
python scripts/make_wow_qual_panels.py
```

Generated files are written to:

```text
figures_qualitative_wow/
```

The script searches completed run directories for representative visual outputs and produces:

* challenging-case gallery;
* strongest-case gallery;
* clean-reference gallery;
* qualitative image manifest.

---

## Current Status

The committed artifacts contain a **partial baseline snapshot**, including completed clean and corrupted Replica runs across training, validation, and part of the test protocol.

The final fixed-policy and NSGA-II policy comparison should be treated as incomplete until corresponding runs contain valid:

```text
trajectory_summary.json
DONE.json
```

Accordingly:

* baseline trajectory results can be analyzed from completed runs;
* frame-level diagnostic data can be used for label construction and model training;
* final intervention claims should not be made from old failure markers;
* final tables should be regenerated after the policy runs finish.

---

## Reproducibility Notes

The default experiment protocol uses deterministic configuration generation and an explicit random seed.

For reproducible execution:

1. preserve the generated manifest;
2. retain the generated Python configuration for every run;
3. record CUDA, PyTorch, compiler, and GPU versions;
4. distinguish algorithmic failures from launcher failures;
5. aggregate only runs with valid completion artifacts;
6. report incomplete protocol coverage explicitly.

Recommended environment snapshot:

```bash
python --version
python -c "import torch; print(torch.__version__, torch.version.cuda)"
nvidia-smi
gcc --version
pip freeze > environment_freeze.txt
```

---

## Known Limitations

* The current intervention set is limited to accept, refine, and freeze.
* A full relocalization module is not implemented.
* Results may depend on scene characteristics and camera trajectory.
* Some corruption settings require additional completed test runs.
* The default protocol currently relies primarily on a single experiment seed.
* Real RGB-D generalization requires completed TUM policy runs.
* Partial baseline results should not be interpreted as evidence that an optimized intervention policy is effective.
* Compatibility modifications for recent PyTorch and CUDA stacks may differ from the original SplaTAM environment.

---

## Relationship to SplaTAM

This repository is built on the official SplaTAM implementation:

> Nikhil Keetha, Jay Karhade, Krishna Murthy Jatavallabhula, Gengshan Yang, Sebastian Scherer, Deva Ramanan, and Jonathon Luiten.
> **SplaTAM: Splat, Track & Map 3D Gaussians for Dense RGB-D SLAM.**
> CVPR 2024.

SplatGuard adds reliability instrumentation, corruption protocols, temporal risk modeling, intervention-policy evaluation, experiment orchestration, and analysis utilities around the original system.

The original SplaTAM source and attribution are preserved.

---

## Citation

When using the underlying SLAM system, cite the original SplaTAM paper:

```bibtex
@inproceedings{keetha2024splatam,
  title     = {SplaTAM: Splat, Track \& Map 3D Gaussians for Dense RGB-D SLAM},
  author    = {Keetha, Nikhil and
               Karhade, Jay and
               Jatavallabhula, Krishna Murthy and
               Yang, Gengshan and
               Scherer, Sebastian and
               Ramanan, Deva and
               Luiten, Jonathon},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2024}
}
```

A separate citation for SplatGuard will be added when the accompanying paper is available.

---

## License

This repository retains the BSD 3-Clause license of the upstream SplaTAM project.

See [LICENSE](LICENSE) for details.

---

## Acknowledgements

SplatGuard builds on the work of the SplaTAM authors and the projects used by the upstream implementation, including:

* 3D Gaussian Splatting;
* Dynamic 3D Gaussians;
* GradSLAM;
* ConceptFusion;
* NICE-SLAM;
* Point-SLAM.

We thank the original authors for releasing their code and datasets to the research community.

---

<div align="center">

### SplatGuard

**From post-hoc SLAM evaluation to online reliability-aware decision making.**

</div>
