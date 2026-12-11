# DTU Two-View Reconstruction

**Daniah Mohammed | ELG 5163 — Machine Vision | Fall 2026**

## Overview

I use calibrated image pairs from DTU scans 1 and 6 to compare SIFT, ORB and ORB with learned match filtering (ORB_ML). The experiment examines the effect of viewpoint separation and Gaussian blur on sparse 3D reconstruction, including reconstruction success, image coverage, surface accuracy and processing time. Python handles feature matching and evaluation; MATLAB handles the common geometric reconstruction.

## Requirements and setup

- 64-bit Python 3.11 (the local environment uses 3.11.9).
- MATLAB with an active license (R2026b was detected on the local system).
- DTU SampleSet, including rectified images, calibration files and corresponding reference scans.
- Python dependencies listed in `requirements.txt`.

Extract the code and dataset into separate folders. Open PowerShell in `dtu` and create a local Python environment if one does not already exist:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip check
```

Set `data_root` in `config.json` to the location of `SampleSet/MVS Data`. For this repository layout, `../datasets/SampleSet/MVS Data` is the configured relative location when executing from `dtu/`. The Windows launcher was tested on December 10, 2026 with the earlier sibling-directory layout; the dataset location alone has changed here. For a different layout, use the full path on the current computer. Keep `camera_folder` set to `Calibration/cal18`. Set `matlab_executable` to `matlab` if MATLAB is on PATH, or supply its full executable path using forward slashes in JSON. Open MATLAB once if a license sign-in is required.

## Execution

Run the pilot before the batch experiment:

```powershell
.\.venv\Scripts\python.exe .\run.py pilot
.\.venv\Scripts\python.exe .\run.py batch
```

Alternatively, use `run_windows.cmd pilot` and `run_windows.cmd batch` (prefix each with `./` in PowerShell). The launcher installs dependencies and invokes the runner. The pilot checks scan 1, views 001 and 002, against the earlier manual reconstruction. The batch selects up to ten pairs from each third of the within-scene camera-baseline distribution, adds pairs for uncovered views and includes the pilot pair. The reported experiment consists of 85 pairs, two image conditions and three methods (510 attempts).

The optional `all-pairs` mode evaluates every unordered pair at the configured lighting and is not necessary to reproduce the paper. The code discovers all available scenes; use the same two scans as the reported experiment. Rerunning a mode can resume existing work. For an independent rerun, preserve the old `work/` and `results/` directories under different names and start with empty directories. Run only one instance per mode; close open result archives before rebuilding them.

## Implementation

| File | Purpose |
|---|---|
| `config.json` | Dataset, calibration, lighting, blur, seed and MATLAB settings |
| `run.py` | Experiment execution and result packaging |
| `python/dataset.py` | DTU image and calibration discovery; pair selection |
| `python/features.py` | Feature detection, matching, deduplication and learned filtering |
| `matlab/run_geometry.m` | Fundamental matrix, RANSAC, relative pose and triangulation |
| `python/evaluation.py` | Scale recovery, reference distances and coverage |
| `python/report.py` | Tables, figures and paired comparisons |

The dataset is read in place. Rectified images follow `rect_VVV_L_r5000.png` and camera matrices follow `pos_VVV.txt`. The reference loader supports PLY and previously converted little-endian float64 XYZ triplets.

## Experimental configuration

The target is 2,000 features per image. View 1 remains clean; view 2 is either clean or blurred with Gaussian sigma 2 px. SIFT uses L2 distance and ORB uses Hamming distance. Classical matching uses a nearest-to-second-nearest ratio below 0.80, followed by coordinate deduplication. All methods use the same normalized eight-point estimator with 1,500 RANSAC trials, seed 42, a square-root Sampson threshold of 1.5 px, one consensus refit, positive-depth pose selection and linear triangulation. Points must have positive depth and reprojection error no greater than 3 px in each image. There is no parallax cutoff. A successful run retains at least eight points. Known baseline length and the first calibrated pose place the result in scan coordinates; reference motion is not used to select the estimated pose.

ORB_ML uses a wider ratio gate of 0.95 and class-balanced standardized logistic regression. The four inputs are best Hamming distance, nearest-neighbour ratio, absolute log scale change and wrapped orientation change. Candidates with scores of at least 0.50 are retained, with higher scores prioritized during deduplication. Each test scene is excluded from training: scan 1 is evaluated with a model trained on scan 6 and vice versa. Training uses up to two seeded pairs per separation group and both blur conditions; labels are based on agreement with reference epipolar geometry within 1.5 px. Insufficient labels make the learned method unavailable. This comparison tests the combined wider gate and learned filter, not the isolated contribution of learning.

## Evaluation and results

Surface accuracy is measured by one-way nearest-neighbour distances to the reference scan (median, P90 and fraction above 5 scan units by default). Approximate reference visibility uses 4 x 4 pixel bins and a 5-scan-unit depth tolerance in both views. Coverage measures the fraction of eligible 64 x 64 pixel cells in the first image containing retained points. Pose errors compare estimated rotation and translation direction with reference motion. Surface distance alone does not establish correspondence correctness.

| Output | Description |
|---|---|
| `results/pilot_results.zip` | Pilot measurements and manual comparison |
| `results/batch_results.zip` | Batch tables, figures and selected point clouds |
| `pairs.csv` | Evaluated pair IDs, baseline, optical-axis angle and group |
| `per_run.csv` | One record per attempt, including failures, accuracy, coverage and timing |
| `summary.csv` | Grouped results and success rates |
| `paired_differences.csv` | Comparisons on identical cases |
| `protocol.json` | Configuration, versions, cache identity and training folds |
| `pilot_vs_manual.csv` | Comparison with the manual pilot |
| `batch_comparison.png`, `examples/` | Summary plot and representative reconstructions |

Accuracy summaries use successful runs; counts, coverage and time include attempts where the metric is defined. Missing values indicate undefined metrics. Core time combines feature processing and MATLAB geometry, excluding I/O, blur preparation, training, reference evaluation and rendering. Cached extraction time is charged to each corresponding case. Results from repeated views and blur conditions are dependent observations.

To inspect a saved MATLAB example, load its `.mat` file and display the columns of `world_xyz` with `scatter3`. The file also contains `pixels_view1`, `distance_to_reference`, `F`, `R`, `t` and camera-frame points.

## Reference and implementation notes

R. Jensen, A. Dahl, G. Vogiatzis, E. Tola and H. Aanæs, “Large Scale Multi-view Stereopsis Evaluation,” CVPR, 2014. Dataset: https://roboimagedata.compute.dtu.dk/?page_id=36

The implementation builds on my earlier TwoView matcher and MATLAB pilot. Integration, learned filtering and evaluation code were developed with AI assistance. Preserve the original dataset terms and cite the source when using its images or scans.

## Archived results

See the [results index](../results/README.md) for the archived DTU experiments. Downloaded archives may be stored locally in `../results/`; fresh runs create separate local output files in `dtu/results/`.
