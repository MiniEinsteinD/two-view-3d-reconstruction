# Verification record

## Windows reproduction — December 10, 2026

I reran the DTU pilot and batch and the full IVL protocol with separate MATLAB and NumPy output directories on Windows using Python 3.11.9 and MATLAB R2026b. The portable DTU configuration and revised Windows launcher were also tested with a fresh pilot.

| Check | Outcome |
|---|---|
| DTU pilot | 6 attempts; original SIFT and ORB anchor metrics reproduced |
| DTU batch | 510 attempts over 85 pairs; reported success counts reproduced |
| IVL MATLAB | 1,680 jobs; reported success counts, rounded median surface errors and exact-pose diagnostic reproduced |
| IVL NumPy | 1,680 jobs; independent backend completed, with different numerical outcomes |
| Python numerical tests | 6 of 6 passed |
| Synthetic CLI fixture | 126 main/control rows and 42 ablation rows; 49 successful main/control jobs; resume completed |

The MATLAB IVL run reproduced the reported masked success counts (SIFT 95, ORB 79, ORB+ML 95), the 95 wider-ratio ORB successes, and the exact-pose improvement in 415 of 417 comparable cases. The median normalized surface errors were 2.54%, 10.02% and 14.06%, respectively. The fresh MATLAB median core times were 0.767 s, 0.185 s and 0.220 s. The final research paper reports these fresh MATLAB timing measurements. The NumPy run is a supplementary backend check, not the source of the main paper tables.

The four archived result bundles are listed in the [results index](../results/README.md); downloaded copies may be stored under `../results/`. The licensed MATLAB full benchmark ran successfully; the standalone MATLAB-language unit test has not yet been documented as executed in MATLAB on Windows.

## Historical verification — November 27, 2026

## Published benchmark

The implementation was exercised using the official **IVL-SYNTHSFM-v2.zip** (Mendeley/Bicocca Data, doi:10.17632/fnxy8z8894.1). Its SHA-256 digest was verified against the archive service:

```
3696530ed0dd882d7efc73b50620f576fc1048c1a352e54c5d3e80ede4051d6c
```

The release has one scene.csv per object, one cameras.csv per acquisition folder, 100 images per object-condition folder and five separate reference OBJs. All 4,000 JPEGs and 40 pose tables were inventoried. The 60 designed pairs covered all five objects and all three separation bins. Each held-out fold trained a model with data from all four other objects.

All five objects passed the numerical camera, silhouette and mesh alignment checks. The metadata and image evidence supported the OBJ Y-up to world Z-up conversion. The position-only reader retained 589,057 triangles for Empire Vase, 4,145,606 for Jeep, 121,091 for Statue, 550,770 for Bicycle and 18,048 for Hydrant after tessellation. Handling OBJ quad faces and ignoring unused texture indices were both necessary on this release.

| Full-protocol Python verification | Observed count |
|---|---:|
| Object-focused SIFT, ORB and ORB+ML attempts | 1,080 |
| Unmasked clean attempts with the same three methods | 180 |
| Wide-ratio ORB ablation attempts, all protocols | 420 |
| Total distinct jobs / pose diagnostic records | 1,680 |
| Estimated and exact RGB PLY files, including valid empty clouds | 3,360 |
| Invalid reference evaluations | 0 |

These counts describe execution and bookkeeping. Reconstruction failures are retained in the tables. Do not equate an executed job with a successful reconstruction. The full protocol ran through preparation, geometric estimation, evaluation and report generation in a Linux verification harness. Geometry jobs were parallelized for this verification, so these harness timings should not serve as presentation runtime measurements. The distributed CLI uses serial per-job execution and one engine per run. The original source-only ZIP excluded measured IVL results; the final submission includes separate experimental archives.

## Numerical and integration tests

- Six Python test groups exercise quaternion order and axes, nominal and resized intrinsics, known-point projection, eight-point F, reference E, cheirality and pose, outlier handling, exact triangulation, unit-baseline scaling, world transformation, point-to-triangle distance, ray occlusion, visibility-aware coverage, duplicate handling, held-out-object isolation, filename parsing and degenerate inputs.
- Python dependencies in requirements.txt were installed and tested on Linux x86-64 / Python 3.12. A synthetic two-object fixture ran the **normal CLI**, including positive and negative outcomes, report and figure generation, all four matcher policies, an available held-out model for each object, the return ZIP, resume without rewriting geometry, and rejection of a changed seed in the same output.
- On that pinned fixture the three main methods produced 126 rows across masked and unmasked protocols, with 42 separate ablation rows. Both success and failure categories and their denominators were checked.
- The actual MATLAB-language source passed tests/test_ivl_matlab.m in GNU Octave 9.4.0 for ideal 3-D points, known relative pose, final E constraints, a deficient input and rank-degenerate samples. The unchanged .m batch interface then ran 20 real clean IVL inputs: one pair per object, four policies, 1,500 trials per input. All returned the required matrix and array shapes. A second batch invocation recognized completed checkpoints.
- At the time of the November 27 verification, a licensed MATLAB installation and Windows desktop were unavailable. The December 10 full MATLAB run above subsequently verified execution on Windows. Compatible Windows x86-64 Python 3.11 wheels were confirmed for the direct pinned dependencies. The operating system, engine and numerical library versions are recorded locally with every new run.

## How to reproduce the checks

Run the two Python verification commands in README.md. If MATLAB is installed, run the additional geometry self-test from the project folder:

```powershell
matlab -batch "addpath('tests'); test_ivl_matlab"
```

Then launch run_all.py with the dataset location for the complete protocol on your computer. For a direct cross-engine comparison, choose separate output directories with --engine matlab and --engine python. A fixed seed supports reproducibility within the same engine and versions. Sampling streams and SVD details can differ between engines.
