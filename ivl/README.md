# IVL Two-View Reconstruction

**Daniah Mohammed | ELG 5163 — Machine Vision | Fall 2026**

## Overview

I extended the DTU experiment to IVL-SYNTHSFM v2 to evaluate two-view sparse reconstruction under controlled viewpoint changes and image degradations. The synthetic dataset provides reference meshes and camera poses, allowing me to examine surface accuracy and the effect of pose estimation separately from feature matching. The comparison includes SIFT, ORB, ORB with learned filtering (ORB_ML), and a wider-ratio ORB control.

## Requirements and setup

Use 64-bit Python 3.11 or 3.12 (the local environment uses 3.11.9). The dependencies, including OpenCV, NumPy, SciPy, scikit-learn and Open3D, are specified in `requirements.txt`. Base MATLAB R2019a or later with an active license is supported; no specialized toolbox is required according to the original implementation documentation. The standalone NumPy backend does not require MATLAB.

Download the official IVL-SYNTHSFM v2 dataset from https://doi.org/10.17632/fnxy8z8894.1. The runner accepts the original ZIP or extracted dataset directory and does not modify source data. Allow sufficient disk space and memory for the meshes and output cache.

Open PowerShell inside `ivl`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip check
```

## Execution

If the dataset is extracted inside the repository’s `datasets/` directory:

```powershell
.\.venv\Scripts\python.exe .\run_all.py --dataset-root "..\datasets\IVL-SYNTHSFM-v2" --engine matlab
```

The original ZIP may also be passed directly as `--dataset-root "..\datasets\IVL-SYNTHSFM-v2.zip"`; the runner extracts it into its output cache. Use the actual dataset path if the directory layout differs. If MATLAB is not on PATH, append `--matlab-executable` followed by its full executable path. The program launches one MATLAB batch process for pending geometry jobs. For the NumPy implementation, use `--engine python` instead. Auto mode selects MATLAB when available and otherwise uses Python. Numerical differences between the engines can change RANSAC inlier counts; use MATLAB to reproduce the paper’s reported results.

The default output is `IVL_TwoView_Output/`. Specify a new directory with `--output` for an independent experiment or a different backend. For example:

```powershell
.\.venv\Scripts\python.exe .\run_all.py --dataset-root "..\datasets\IVL-SYNTHSFM-v2" --engine matlab --output .\IVL_MATLAB_Fresh
```

The same command resumes an interrupted run. Checkpoints cover feature extraction, masks, geometry and evaluation. Do not run two writers into the same output directory. See `logs/run.log` and `logs/matlab.txt` for execution diagnostics. A Windows helper is available at `scripts/run_windows.cmd` and takes the dataset path as its argument (auto backend).

For basic numerical and end-to-end fixture checks:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\verify_fixture.py
```

The fixture uses its own synthetic scene and does not require the benchmark dataset. See `VERIFICATION.md` for previously recorded tests. On Linux, create the environment using `python3.11 -m venv .venv` and use `.venv/bin/python` instead of the Windows executable; Open3D may require system OpenGL and OpenMP libraries.

## Implementation

| File or directory | Purpose |
|---|---|
| `run_all.py` | Experiment orchestration, backend selection, checkpoints and reports |
| `config/default.json` | Experimental protocol and geometric thresholds |
| `python/dataset.py`, `objio.py` | Dataset discovery, camera poses and OBJ loading |
| `python/design.py`, `surface.py` | Pair selection, reference visibility, masks and surface evaluation |
| `python/features.py`, `prepare.py` | Descriptors, match filtering, training and job preparation |
| `matlab/ivl_geometry.m`, `run_geometry.m` | Eight-point RANSAC, essential matrix decomposition and DLT |
| `python/geometry.py`, `evaluation.py` | NumPy geometry, reconstruction validation and PLY export |
| `python/plots.py`, `report.py` | Figures and comparative summaries |
| `tests/`, `scripts/` | Verification and execution utilities |
| `PROVENANCE.md`, `VERIFICATION.md` | Implementation origins and verification record |

## Experimental protocol

The five objects are Empire Vase, Jeep, Statue, Bicycle and Hydrant. I use four pairs per object in each camera-separation interval (5–15, 15–30 and 30–50 degrees), with pair selection performed before matching. The selection requires at least 64 jointly visible reference samples, 15% overlap relative to the smaller visible set and 1 degree of median reference parallax. Pair IDs and orientation are kept consistent across methods and conditions; unavailable cases and selection shortfalls are recorded. For asymmetric native motion blur, the blurred image is preferred as view 2.

The six object-focused conditions are clean fixed sun, Gaussian blur (sigma 2 px on view 2), half resolution, moving sun, native motion blur and depth of field. The full protocol contains 60 pairs and 1,080 primary attempts, plus 180 clean unmasked primary-method controls and 420 wider-ratio ORB controls (1,680 jobs in total at full availability).

Each detector requests 2,000 keypoints. SIFT uses L2 distance; ORB uses Hamming distance. Classical matching uses a ratio below 0.80 and the wider ORB control uses 0.95. ORB_ML uses the wider gate and accepts a logistic-regression score of at least 0.50. Greedy coordinate deduplication uses distance for classical methods and score for learned filtering.

The learned model uses best Hamming distance, nearest-neighbour ratio, absolute log scale change and wrapped orientation difference divided by 180. Standardization and class-balanced L2-regularized logistic regression (C=1) are fitted using the four non-test objects. Each training object contributes up to two pairs per separation interval under clean and Gaussian conditions. Labels are based on agreement with training reference epipolar geometry at 1.5 px. A missing model is recorded as a failure.

Geometry uses seed 42, 1,500 normalized eight-point RANSAC trials, a 1.5 px square-root Sampson threshold, rank-two enforcement and one consensus refit. The essential matrix is constrained to two equal nonzero singular values. The relative pose is selected by positive depth from four hypotheses. Linear triangulation and per-view reprojection checks (maximum 3 px) determine retained points. A run succeeds with at least eight retained points. The exact-pose diagnostic repeats triangulation using the same RANSAC correspondences but known camera poses; common retained IDs support the direct accuracy comparison. No similarity fit or ICP is used.

## Calibration and reference evaluation

The nominal 1920 x 1080 camera uses a 35 mm focal length and 32 x 18 mm sensor, giving focal lengths of 2,100 px and principal point (960, 540). The model assumes square pixels, zero skew and no distortion. Half-resolution images use pixel-centre-aware scaling and halved geometric thresholds and grid size. Camera quaternions use WXYZ order; Blender camera coordinates are converted to the computer vision convention. The known baseline supplies metric scale and the first reference pose defines world alignment; primary relative motion is estimated from correspondences.

OBJ faces are tessellated, and mesh alignment is checked against metadata, rendered views and projection overlays. Supplied masks are validated where available; otherwise the reference mesh is raycast to construct foreground masks. These privileged reference-derived masks are shared across methods, and the unmasked control measures behavior without them.

Surface accuracy uses closest distance to the reference triangle mesh. Normalized distance is expressed as a fraction or percentage of the object bounding-box diagonal. Coverage is evaluated with 60,000 deterministic area-weighted surface samples and proximity thresholds of 0.5%, 1% and 2% of that diagonal. Joint visibility is evaluated by first ray intersections with a tolerance of 0.01% of the diagonal. Image-grid coverage measures sampling in eligible first-view cells (64 px at full resolution). These metrics do not guarantee physical correspondence correctness.

Core runtime includes feature extraction, matching, selection and primary geometry; it excludes I/O, mask generation, model fitting, reference evaluation, exact-pose diagnostics, plotting and MATLAB startup. Accuracy summaries are conditional on success; paired comparisons use common successes where appropriate. Shared views and objects limit the independence of observations.

## Results

| Location (relative to output directory) | Contents |
|---|---|
| `configuration/`, `calibration_validation/` | Configuration and reference alignment checks |
| `pair_selection/` | Pair and condition manifests and selection shortfalls |
| `tables/per_run.csv` | Primary-method attempts; filter protocol to `object_focused` for the main experiment |
| `tables/per_method_summary.csv`, `per_condition_summary.csv`, `per_viewpoint_summary.csv`, `per_object_summary.csv` | Grouped results |
| `tables/ml_ablation.csv`, `paired_summary.csv` | Wider-ratio control and paired comparisons |
| `tables/pose_diagnostic.csv` | Estimated and exact-pose comparison |
| `tables/training_summary.csv`, `models/` | Model folds, parameters and training information |
| `geometry/`, `reconstructions/` | Matrices, observations, validation masks and RGB PLY clouds |
| `feature_matching/`, `coverage/`, `reference_overlays/`, `pose_diagnostics/`, `figures/` | Visual results |
| `runtime/`, `logs/` | Timing, environment and execution records |
| `report/presentation_results.md` | Automatically generated experimental summary |
| `results_to_share.zip` | Compact archive of results (not all intermediate files or individual PLYs) |

Empire Vase and Jeep are the predetermined illustration objects. Additional examples are selected using the documented clean-coverage rule. Reference overlays use common axes and error scales; the numerical distances include points outside the displayed object window.

## References and provenance

- D. Marelli, S. Bianco and G. Ciocca, IVL-SYNTHSFM-v2, *Data in Brief*, vol. 29, 105041. https://doi.org/10.1016/j.dib.2019.105041
- Official dataset release: https://doi.org/10.17632/fnxy8z8894.1
- S. Bianco, G. Ciocca and D. Marelli, Evaluating the Performance of Structure from Motion Pipelines. https://doi.org/10.3390/jimaging4080098
- D. Marelli, S. Bianco, L. Celona and G. Ciocca, A Blender plug-in for comparing Structure from Motion pipelines. https://doi.org/10.1109/ICCE-Berlin.2018.8576196

The IVL implementation adapts the DTU geometric reconstruction pipeline. See `PROVENANCE.md` for reused components, external methods and implementation assistance. The original dataset and object licenses remain applicable to the images, meshes and generated visualizations.

## Archived results

See the [results index](../results/README.md) for the archived IVL experiments. Downloaded archives may be stored locally in `../results/`; fresh runs create separate local output files.
