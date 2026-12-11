import argparse
import hashlib
import importlib.metadata as packages
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Fix inner numerical threading before loading NumPy or OpenCV.
for name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"
import cv2
import numpy as np
import pandas as pd
from python.common import atomic, read_json, write_json
from python.dataset import dataset_root, discover
from python.evaluation import evaluate_job, primary_after_reference_error
from python.geometry import estimate
from python.plots import cameras, dataset_figures, examples
from python.prepare import build_jobs, prepare_features, table
from python.report import produce
from python.surface import load_reference
from scipy.io import loadmat, savemat

DIRS = (
    "configuration",
    "calibration_validation",
    "pair_selection",
    "dataset_overview",
    "feature_matching",
    "geometry",
    "reconstructions",
    "reference_overlays",
    "coverage",
    "pose_diagnostics",
    "runtime",
    "figures",
    "tables",
    "models",
    "logs",
    "report",
    "work",
    "cache",
)


@contextmanager
def exclusive(path):
    f = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            if not path.stat().st_size:
                f.write(b"0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise SystemExit(
            "Another run is using this output directory. Select a different --output or wait for it to finish."
        )
    try:
        yield
    finally:
        f.close()


def engine_choice(cfg):
    exe = shutil.which(cfg["matlab_executable"])
    if not exe and Path(cfg["matlab_executable"]).is_file():
        exe = str(Path(cfg["matlab_executable"]).resolve())
    if cfg["engine"] == "matlab" and not exe:
        raise ValueError(
            "MATLAB executable not found. Set --matlab-executable or use --engine python."
        )
    return ("matlab", exe) if cfg["engine"] != "python" and exe else ("python", None)


def environment(engine):
    info = dict(
        platform=platform.platform(),
        machine=platform.machine(),
        processor=platform.processor() or platform.uname().machine,
        logical_cpus=os.cpu_count(),
        python=sys.version,
        geometry_engine=engine,
        cv_threads=cv2.getNumThreads(),
    )
    if sys.platform.startswith("linux") and Path("/proc/cpuinfo").exists():
        info["cpu_model"] = next(
            (
                r.split(":", 1)[1].strip()
                for r in Path("/proc/cpuinfo").read_text().splitlines()
                if r.startswith("model name")
            ),
            None,
        )
    for n in (
        "numpy",
        "scipy",
        "pandas",
        "opencv-python-headless",
        "open3d",
        "open3d-cpu",
        "matplotlib",
        "scikit-learn",
        "Pillow",
        "mapbox-earcut",
        "threadpoolctl",
    ):
        try:
            info[n] = packages.version(n)
        except packages.PackageNotFoundError:
            pass
    return info


def fingerprint(root, cfg, engine, env):
    h = hashlib.sha256()
    h.update(json.dumps([str(root), cfg, engine, env], sort_keys=True).encode())
    for p in sorted(
        [
            *ROOT.glob("*.py"),
            *(ROOT / "python").glob("*.py"),
            *(ROOT / "matlab").glob("*.m"),
            *(ROOT / "reference").glob("*.csv"),
        ]
    ):
        h.update(p.read_bytes())
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (
            ".jpg",
            ".jpeg",
            ".obj",
            ".csv",
            ".png",
            ".bmp",
            ".tif",
            ".tiff",
        ):
            continue
        st = p.stat()
        h.update(str((str(p.relative_to(root)), st.st_size, st.st_mtime_ns)).encode())
        if p.suffix.lower() == ".csv":
            h.update(p.read_bytes())
    return h.hexdigest()


def check_output(path, source):
    if (
        path == source
        or source.is_relative_to(path)
        or (source.is_dir() and path.is_relative_to(source))
    ):
        raise ValueError("Choose an output directory separate from the dataset tree.")
    if path.exists() and not (path / "configuration/identity.json").exists():
        unknown = [
            p
            for p in path.iterdir()
            if p.name not in (".running.lock", "configuration", "cache", "logs")
        ]
        if unknown:
            raise ValueError(
                f"Output directory already contains unrelated files: {path}. Select a new --output."
            )


def python_job(work, jid):
    dest = work / "geometry" / (jid + ".mat")
    if dest.exists():
        return
    d = loadmat(work / "matches" / (jid + ".mat"))
    for k in ("seed", "trials", "threshold"):
        d[k] = d[k].item()
    try:
        result = estimate(d)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError) as e:
        result = dict(status="geometry_exception", detail=str(e))
    atomic(dest, lambda p: savemat(str(p), result, appendmat=False))


def geometry_batch(out, jobs, engine, exe):
    work = out / "work"
    if not jobs:
        return
    if engine == "matlab":
        esc = lambda p: str(p).replace("'", "''")
        cmd = f"addpath('{esc(ROOT / 'matlab')}'); disp(version); run_geometry('{esc(work)}')"
        with (out / "logs/matlab.txt").open("a", encoding="utf8") as f:
            subprocess.run(
                [exe, "-batch", cmd], stdout=f, stderr=subprocess.STDOUT, check=True
            )
    else:
        for i, r in enumerate(jobs, 1):
            python_job(work, r["job"])
            if i % 50 == 0 or i == len(jobs):
                logging.info("Geometry %d/%d", i, len(jobs))
    missing = [
        r["job"]
        for r in jobs
        if not (work / "geometry" / (r["job"] + ".mat")).is_file()
    ]
    if missing:
        raise RuntimeError(
            f"Missing geometry checkpoints: {missing[:4]}. Check logs and resume."
        )


def evaluated(out, scenes, meshes, jobs, cfg):
    records = []
    diagnostics = []
    indices = []
    manifest = pd.read_csv(out / "pair_selection/pair_manifest.csv")
    dataset_figures(out, scenes, manifest, cfg)
    for name, sc in scenes.items():
        logging.info("Evaluating surface distances, coverage and figures: %s", name)
        s = load_reference(meshes[name], name, sc["fs"], cfg, out)
        group = []
        for row in (r for r in jobs if r["object"] == name):
            p = out / "work/evaluated" / (row["job"] + ".json")
            if p.exists():
                m, diag = read_json(p)
            else:
                try:
                    m, diag = evaluate_job(row, sc, s, cfg, out)
                except (
                    ValueError,
                    RuntimeError,
                    FloatingPointError,
                    np.linalg.LinAlgError,
                ) as err:
                    logging.exception("Reference evaluation failed for %s", row["job"])
                    m = primary_after_reference_error(row, out, cfg, err)
                    diag = {
                        k: row[k]
                        for k in (
                            "job",
                            "method",
                            "role",
                            "object",
                            "condition",
                            "protocol",
                            "pair",
                            "group",
                        )
                    }
                write_json(p, [m, diag])
            group.append(m)
            diagnostics.append(diag)
        records += group
        df = pd.DataFrame([r for r in group if r["role"] == "main"])
        if not df.empty:
            if "coverage_0.01" not in df:
                df["coverage_0.01"] = np.nan
            indices += examples(out, name, s, sc, df, cfg)
        cameras(out, name, s, sc, manifest, cfg)
        del s
    produce(out, records, diagnostics, indices, cfg)


def return_bundle(out):
    dst = out / "results_to_share.zip"

    def create(p):
        with zipfile.ZipFile(
            p, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4
        ) as z:
            for folder in (
                "configuration",
                "pair_selection",
                "dataset_overview",
                "tables",
                "models",
                "runtime",
                "figures",
                "report",
                "pose_diagnostics",
                "coverage",
                "feature_matching",
                "reference_overlays",
                "logs",
                "calibration_validation",
            ):
                for item in sorted((out / folder).rglob("*")):
                    if item.is_file() and "masks" not in item.relative_to(out).parts:
                        z.write(item, item.relative_to(out))
            z.write(out / "README.md", "README.md")

    atomic(dst, create)


def run(args):
    cfg = read_json(ROOT / "config/default.json")
    if args.config:
        extra = read_json(args.config)
        unknown = set(extra) - set(cfg)
        if unknown:
            raise ValueError(f"Unknown configuration fields: {unknown}")
        cfg.update(extra)
    if args.engine:
        cfg["engine"] = args.engine
    if args.matlab_executable:
        cfg["matlab_executable"] = args.matlab_executable
    if cfg["engine"] not in ("auto", "python", "matlab"):
        raise ValueError("Invalid engine")
    if len(cfg["objects"]) < 2 or len(set(cfg["objects"])) != len(cfg["objects"]):
        raise ValueError(
            "Leave-one-object-out evaluation needs distinct objects (five by default)."
        )
    if 0.01 not in cfg["coverage_fraction"]:
        raise ValueError(
            "The primary coverage tolerance 0.01 is required for comparisons."
        )
    if (
        cfg["pairs_per_bin"] < 1
        or cfg["trials"] < 1
        or cfg["surface_samples"] < 1
        or cfg["plot_dpi"] < 1
    ):
        raise ValueError("Counts and plot resolution must be positive.")
    source = Path(args.dataset_root).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    check_output(out, source)
    out.mkdir(parents=True, exist_ok=True)
    with exclusive(out / ".running.lock"):
        cv2.setNumThreads(1)
        cv2.setRNGSeed(int(cfg["seed"]))
        (out / "logs").mkdir(exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(message)s",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(out / "logs/run.log", encoding="utf8"),
            ],
            force=True,
        )
        logging.getLogger("fontTools").setLevel(logging.WARNING)
        root = dataset_root(source, out / "cache")
        engine, exe = engine_choice(cfg)
        env = environment(engine)
        sig = fingerprint(root, cfg, engine, env)
        identity = out / "configuration/identity.json"
        if identity.exists() and read_json(identity)["signature"] != sig:
            raise ValueError(
                "Dataset, software, code, config or engine changed. Use a new --output directory to avoid mixing results."
            )
        for d in DIRS:
            (out / d).mkdir(parents=True, exist_ok=True)
        write_json(identity, dict(signature=sig, root=root, source=source))
        write_json(
            out / "configuration/experiment_configuration.json",
            {
                **cfg,
                "resolved_engine": engine,
                "resolved_matlab_executable": exe,
                "classical_ratio": 0.80,
                "wide_ratio": 0.95,
                "ml_acceptance": 0.50,
                "gaussian_sigma_view2_px": 2,
                "learning": {
                    "class_weight": "balanced",
                    "regularization_C": 1,
                    "max_iter": 500,
                    "fold": "leave_one_object_out",
                    "training_conditions": ["clean", "gaussian"],
                },
                "principal_point": "centered",
                "resize_pixel_center": "s*(u+0.5)-0.5",
                "consensus_refits": 1,
                "distance_units": "metres",
            },
        )
        (out / "runtime/environment_info.txt").write_text(
            json.dumps(env, indent=2), encoding="utf8"
        )
        shutil.copyfile(ROOT / "README.md", out / "README.md")
        logging.info(
            "Reading IVL metadata and validating camera poses; geometry engine %s",
            engine,
        )
        scenes, meshes = discover(root, cfg)
        inventory = []
        for name, sc in scenes.items():
            from python.dataset import CONDITIONS, image_info

            for c in CONDITIONS:
                vv = list(sc[c].views.values()) if c in sc else []
                inventory.append(
                    dict(
                        object=name,
                        condition=c,
                        images=len(vv),
                        available=bool(vv),
                        mesh=meshes[name],
                        max_look_error_deg=max(
                            (v.axis_error for v in vv), default=None
                        ),
                        exif_focal_available=sum(
                            image_info(v.path)[1] is not None for v in vv
                        ),
                    )
                )
        table(out / "configuration/dataset_inventory.csv", inventory)
        p = out / "work/job_metadata.json"
        if p.exists():
            jobs = read_json(p)
        else:
            cases, models = prepare_features(out, scenes, meshes, cfg)
            jobs = build_jobs(out, cases, models, cfg)
        if not jobs:
            raise ValueError(
                "No eligible pairs. Inspect pair_selection/shortfalls.csv and condition_manifest.csv."
            )
        logging.info("Geometry jobs: %d (including controls).", len(jobs))
        geometry_batch(out, jobs, engine, exe)
        evaluated(out, scenes, meshes, jobs, cfg)
        return_bundle(out)
        logging.info(
            "Experiment completed. Results archive: %s",
            out / "results_to_share.zip"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        required=True,
        help="Extracted IVL dataset directory or official ZIP",
    )
    parser.add_argument("--output", default=str(ROOT / "IVL_TwoView_Output"))
    parser.add_argument("--config", type=Path, help="JSON overrides for default.json")
    parser.add_argument("--engine", choices=["auto", "matlab", "python"])
    parser.add_argument("--matlab-executable")
    try:
        run(parser.parse_args())
    except (ValueError, OSError, subprocess.CalledProcessError) as err:
        sys.exit(str(err))
