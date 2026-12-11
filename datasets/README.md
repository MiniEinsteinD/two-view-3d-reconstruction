# Datasets

**Daniah Mohammed | ELG 5163 — Machine Vision | Fall 2026**

The experiments use two calibrated image datasets with reference 3D geometry. Raw datasets are external inputs and are not tracked in this repository. The following instructions describe the repository’s local dataset layout, with unchanged dataset contents and experimental settings.

## 1. DTU Multi-View Stereo (MVS), 2014

Download **SampleSet** from the [official DTU dataset page](https://roboimagedata.compute.dtu.dk/?page_id=36). The sample includes scans 1 and 6, calibration and reference data. The full benchmark is not required. Extract the archive inside `datasets/`, retaining the `SampleSet/MVS Data` structure.

The DTU experiment uses scans 1 and 6, lighting setting 3, rectified images, projection matrices from `Calibration/cal18`, and the structured-light reference point clouds. The runner discovers scans in `Rectified`, so retain only the two reported scans in that directory for this experiment. The required inputs include:

```text
SampleSet/
  MVS Data/
    Calibration/cal18/pos_001.txt (and remaining camera files)
    Rectified/scan1/rect_001_3_r5000.png (and remaining views)
    Rectified/scan6/ (rectified images)
    Points/stl/stl001_total.ply
    Points/stl/stl006_total.ply
```

The loader also supports the corresponding `.xyzbin` files if previously converted. If either reference PLY is missing, obtain it from the official **Points** archive and place it under `Points/stl/`. Preserve the remaining original dataset files and notices. The configuration in `dtu/config.json` uses:

```json
"data_root": "../datasets/SampleSet/MVS Data",
"camera_folder": "Calibration/cal18",
"lighting": 3
```

Run the DTU commands from `dtu/`. If the dataset is stored elsewhere, change only `data_root` to its actual location (use forward slashes in JSON). Keep the other experimental settings unchanged to reproduce the reported design of 85 image pairs and 510 attempts.

## 2. IVL-SYNTHSFM-v2

Download version 2 of the [official dataset release](https://doi.org/10.17632/fnxy8z8894.1), published by Davide Marelli, Simone Bianco and Gianluigi Ciocca. The experiment uses all five objects: Empire Vase, Jeep, Statue, Bicycle and Hydrant. Preserve the original object directory names, reference OBJ meshes, `scene.csv` files, acquisition-condition images and `cameras.csv` pose tables.

Extract the dataset inside `datasets/` so that it is located at `datasets/IVL-SYNTHSFM-v2/`. The runner also accepts the original dataset ZIP as input and extracts it into its output cache; in that case use `--dataset-root "..\datasets\IVL-SYNTHSFM-v2.zip"`. The primary experiment uses clean fixed-sun images, Gaussian blur, half resolution, moving sun, native motion blur and depth of field. The full protocol includes 60 pairs, 1,080 primary attempts and 600 control jobs.

From `ivl/`, after installing the dependencies described in its README, run:

```powershell
.\.venv\Scripts\python.exe .\run_all.py --dataset-root "..\datasets\IVL-SYNTHSFM-v2" --engine matlab
```

Use the actual path if the dataset is stored elsewhere. MATLAB is the primary backend for reproducing the paper; the NumPy backend is an independent alternative (`--engine python`, with a separate `--output` directory).

## 3. Local directory layout

```text
project-root/
  README.md
  dtu/
  ivl/
  datasets/
    README.md               # tracked by Git
    SampleSet/MVS Data/     # local DTU data, not tracked by Git
    IVL-SYNTHSFM-v2/        # local IVL data, not tracked by Git
```

Only `datasets/README.md` is tracked in Git. Both raw datasets belong inside `datasets/` locally, and are excluded from Git by `.gitignore`. Alternatively, configure external dataset paths to avoid duplicating large downloads. See the individual implementation READMEs for environment setup and execution.

## 4. Attribution and usage

The datasets remain subject to their original terms. The IVL repository lists CC BY 4.0; preserve the supplied copyright notice and any applicable original model licences. Consult the DTU usage terms before redistributing its data. The official sources above should be used to obtain the inputs. No raw dataset files are distributed through this source repository.

## References

- R. Jensen, A. Dahl, G. Vogiatzis, E. Tola and H. Aanæs, “Large scale multi-view stereopsis evaluation,” CVPR, 2014. https://doi.org/10.1109/CVPR.2014.59
- D. Marelli, S. Bianco and G. Ciocca, “IVL-SYNTHSFM-v2: A synthetic dataset with exact ground truth for the evaluation of 3D reconstruction pipelines,” Data in Brief, vol. 29, 105041, 2020. https://doi.org/10.1016/j.dib.2019.105041
- D. Marelli, S. Bianco and G. Ciocca, IVL-SYNTHSFM-v2, dataset version 1, 2020. https://doi.org/10.17632/fnxy8z8894.1
