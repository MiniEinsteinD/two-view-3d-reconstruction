# Implementation and attribution record

I extended the DTU two-view experiment to the IVL-SYNTHSFM-v2 dataset as part of ELG 5163.

## Project background and reused components

The submitted ELG 5163 abstract, the research project description, the course outline, the existing DTU package and its archived pilot and batch results informed the adaptation. The abstract's chain from feature correspondences to F, pose and sparse 3-D points, and the professor's emphasis on independently evaluated accuracy, coverage, pair selection and a classical-versus-learned comparison guided the experimental design. 

| Source in DTU_TwoView.zip | Use in this implementation |
|---|---|
| matlab/run_geometry.m | The Hartley normalization, eight-point system and null-space extraction, rank-two projection, Sampson residual and DLT routines are retained in matlab/ivl_geometry.m. The original random seed, trial count, consensus refit, hypothesis order and positive-depth pose choice are preserved. The revised driver exports intermediate quantities, separates timings, records degeneracies and adds an exact-pose branch. |
| python/features.py | OpenCV detector constructors, two-neighbour distances, four learned features, strict/wide ratio gates, score threshold, stable ranking and exact-coordinate deduplication are adapted into python/features.py. The new loader supplies masks and scaled images. Fold construction is now by IVL object. |
| python/dataset.py, evaluation.py, report.py, and run.py | Reviewed for pair design, metric-scale recovery, scan-grid definitions, conditional success summaries and batch scheduling. IVL cameras, meshes, reference visibility, caching and report generation require new implementations. |
| Archived report/per_run.csv and pilot_vs_manual.csv | Reviewed the 510 DTU rows and the clean scan-1 anchor. The former supplies the six empirical rows in reference/dtu_observed_summary.csv. The course pilot recorded 444 vs 458 geometric inliers but 119 vs 40 shared cells for SIFT vs ORB. These are historical DTU observations. The IVL report computes its own figures. |

Original member SHA-256 values:

```
8fc1fc9506fa1186516ac1a3104bb688833f08bc3bf3eac90847b80889ba7254  python/features.py
c87c67e4248e38d48902371f478882c83ce3aac533930e8038e3cc2826dd7ffc  matlab/run_geometry.m
9b93d9b0193e6e5f30608a343969ba69d5448ab95aa26b980fc4fb6d0c04a979  work/batch_0cdd6dcdd2f0/report/per_run.csv
```

## Newly implemented with assistance

IVL discovery and archive support, quaternion and pose checks, OBJ polygon handling, alignment checks, object masks, visibility-aware surface evaluation, geometry-led pair selection, the wide-ratio control, held-out-object fold assembly, exact and common-retained comparisons, the NumPy fallback, checkpoint identity, plotting, automated analysis, packaging and the tests are new or substantially adapted for this release. The experimental archives contain observations and fitted coefficients generated during the benchmark runs. The original source-only distribution did not include fitted IVL coefficients or precomputed rankings.

## Library and algorithm boundaries

| Library or algorithm | Responsibility |
|---|---|
| OpenCV | SIFT and ORB detection/description, brute-force L2/Hamming kNN, Gaussian blur, area resize and image operations |
| scikit-learn | StandardScaler and balanced LogisticRegression fits. Numeric coefficients and training-only scaling are exported for inference. |
| MATLAB base and NumPy | Linear algebra for the project's explicit normalized eight-point estimator, essential decomposition and DLT. The Python port batches independent trial SVDs. |
| SciPy | Quaternion conversion, MAT-file I/O and nearest reconstructed sample queries for coverage |
| Open3D | CPU ray–triangle BVH, first intersection, primitive normals and closest point-to-triangle distance |
| mapbox-earcut | Tessellation of OBJ faces with more than four vertices |
| Pillow, pandas, Matplotlib, Python standard library | EXIF checks, tabulation, static charts, manifests and orchestration |

Geometry references include Hartley, “In Defense of the Eight-Point Algorithm” (doi:10.1109/34.601246), Lowe, “Distinctive Image Features from Scale-Invariant Keypoints” (doi:10.1023/B:VISI.0000029664.99615.94), Rublee et al., “ORB” (doi:10.1109/ICCV.2011.6126544), and Hartley & Zisserman, *Multiple View Geometry in Computer Vision*, 2nd edition. Dataset, plug-in and evaluation-paper citations appear in README.md and in the generated report.

## Interpretation details

The reference mesh supplies foreground regions, visibility and distance truth. Pixel masks constrain keypoint centres; descriptor patches close to a silhouette can still include background pixels. The 0.5%/1%/2% coverage ball, 64-pixel image grid, one-degree small-parallax indicator and consensus conditioning indicator are experimental conventions. Epipolar labels have false positives along the reference epipolar line. The exact-pose branch isolates a pose change on fixed correspondences, while residual error still includes wrong matches, image localization, and triangulation sensitivity. Neither branch performs an object-specific post-fit alignment.
