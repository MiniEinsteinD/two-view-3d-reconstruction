# Robust Two-View Sparse 3D Reconstruction

**Daniah Mohammed | ELG 5163 — Machine Vision | Fall 2026**

## Project overview

I investigate the effect of local feature matching on two-view sparse 3D reconstruction using SIFT, ORB and learned ORB match filtering. The project compares reconstruction success, spatial coverage, geometric accuracy and processing time on real DTU photographs and synthetic IVL-SYNTHSFM v2 images. The IVL experiment also includes a wider-ratio ORB control and an exact-camera-pose diagnostic.

## Package organization

| Location | Contents |
|---|---|
| [`dtu/`](dtu/) | DTU experiment, Python/MATLAB source and configuration |
| [`ivl/`](ivl/) | IVL experiment, both geometric backends, configuration and tests |
| [`results/`](results/) | Results index and archive download instructions |
| [`datasets/`](datasets/) | Official dataset sources and setup instructions |

The research paper and presentation are submitted separately and are not tracked in this repository.

Place the downloaded datasets inside `datasets/` as described below; the raw files are external inputs and are not tracked in Git. See [dataset setup](datasets/README.md) for the required local directory layout and download links. Obtain DTU SampleSet from https://roboimagedata.compute.dtu.dk/?page_id=36 and IVL-SYNTHSFM v2 from https://doi.org/10.17632/fnxy8z8894.1. Preserve the original directory layouts, camera files and reference geometry. The reported DTU experiment uses scans 1 and 6; the IVL experiment uses Empire Vase, Jeep, Statue, Bicycle and Hydrant.

## Running the experiments

Use 64-bit Python 3.11 and MATLAB with an active license for the DTU implementation. The IVL implementation also supports a standalone NumPy geometry backend. Create a separate environment inside each implementation because the dependency sets differ. On Windows with Python 3.11, use `requirements-lock.txt` for the recorded environment; `requirements.txt` describes the original dependency constraints. From the extracted package, open PowerShell.

### DTU

```powershell
cd .\dtu
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

Set `data_root` in `config.json` to the extracted DTU `datasets/SampleSet/MVS Data` directory (relative to the repository root) and verify `matlab_executable`. Run:

```powershell
.\.venv\Scripts\python.exe .\run.py pilot
.\.venv\Scripts\python.exe .\run.py batch
```

The reported batch design comprises 510 attempts. Results are saved under `results/`. The optional exhaustive `all-pairs` mode is not required for this experiment. See [DTU instructions](dtu/README.md) for further details.

### IVL

From the package root:

```powershell
cd .\ivl
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe .\run_all.py --dataset-root "..\datasets\IVL-SYNTHSFM-v2" --engine matlab --output .\IVL_MATLAB_Fresh
```

Replace the dataset path as needed. To run the standalone backend, change `--engine matlab` to `--engine python` and use a different output directory. Use MATLAB for direct comparisons with the paper; MATLAB and NumPy need not produce identical numerical results. The full IVL design contains 1,080 masked primary attempts and 600 controls. The default results directory is `IVL_TwoView_Output/` unless `--output` is provided. See [IVL instructions](ivl/README.md) for numerical checks and details.

## Reviewing the results

The completed archives (`DTU_Pilot.zip`, `DTU_Batch.zip`, `IVL_MATLAB.zip`, `IVL_Python.zip`) are listed in the [results index](results/README.md). Obtain the archives through the repository Releases page if published, or from the separately supplied results package. Store downloaded archives under `results/` if desired. They are not tracked in Git. The MATLAB archive supplies the IVL results reported in the final paper; timing varies between runs. The Python archive is a supplementary backend comparison. The individual project READMEs describe the output files, accuracy metrics, experimental parameters and resume behavior. Preserve the original reported results separately from new execution outputs.

The software versions, configuration and backend are important for reproducibility; recorded runtimes depend on the machine. Refer to the research paper for the experimental interpretation and to the [implementation provenance](ivl/PROVENANCE.md) and [verification records](ivl/VERIFICATION.md) for component origins, assistance and validation history.
