"""Generate an independent, tiny IVL-like two-object fixture and exercise the normal CLI."""

import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from itertools import product
from types import SimpleNamespace

from python.common import intrinsic, read_json, unit, write_json
from python.surface import Surface, image_save, rays


def csvfile(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def fixture(root):
    names = ["Empire Vase", "Jeep"]
    cfg = read_json(ROOT / "config/default.json")
    cfg.update(
        objects=names,
        image_size=[640, 360],
        pairs_per_bin=1,
        trials=250,
        features=600,
        surface_samples=700,
        min_shared_samples=5,
        training_pairs_per_bin=1,
        representatives=["Empire Vase"],
        plot_dpi=50,
        engine="python",
    )
    K = intrinsic(cfg)
    w, h = cfg["image_size"]
    vertices = np.array(list(product([-1.0, 1.0], repeat=3)))
    faces = []
    for d in range(3):
        for sign in [-1, 1]:
            vs = np.flatnonzero(vertices[:, d] == sign)
            faces.extend([vs[[0, 1, 3]], vs[[0, 3, 2]]])
    s = Surface(vertices, np.array(faces), cfg, "fixture")
    yy, xx = np.mgrid[:h, :w]
    pix = np.column_stack([xx.ravel(), yy.ravel()])
    rng = np.random.default_rng(19)
    textures = []
    for face in range(6):
        noise = rng.integers(0, 256, (160, 160), dtype=np.uint8)
        tex = cv2.GaussianBlur(cv2.resize(noise, (480, 480)), (3, 3), 0.6)
        for _ in range(180):
            x, y = rng.integers(0, 480, 2)
            cv2.circle(
                tex, (x, y), int(rng.integers(2, 10)), int(rng.integers(0, 256)), -1
            )
        textures.append(tex)
    names_xyz = lambda n, v: {n + k: float(x) for k, x in zip("xyz", v)}
    for j, n in enumerate(names):
        obj = root / n.upper()
        obj.mkdir(parents=True)
        with (obj / (n + ".OBJ")).open("w") as f:
            for v in vertices:
                f.write("v %g %g %g\n" % tuple(v))
            for face in faces:
                f.write("f %d %d %d\n" % tuple(face + 1))
        scene = dict(
            scene_name=n,
            images_count=8,
            unit_system="METRIC",
            unit_length="METERS",
            scene_width=2,
            scene_height=2,
            scene_depth=2,
            **names_xyz("scene_center_", np.zeros(3)),
        )
        for cond in ["FS", "MS", "FS-MB", "FS-DOF"]:
            folder = obj / cond
            folder.mkdir()
            rows = []
            ranges = []
            for i, az in enumerate([0, 10, 20, 35, 45, 70, 110, 160], 1):
                a = np.deg2rad(az)
                C = np.array([5 * np.cos(a), 5 * np.sin(a), 1.7])
                look = unit(-C)
                right = unit(np.cross(look, [0, 0, 1]))
                down = np.cross(look, right)
                R = np.stack([right, down, look])
                q = Rotation.from_matrix(R.T @ np.diag([1, -1, -1])).as_quat()
                v = SimpleNamespace(C=C, R=R)
                ray = rays(v, pix, K)
                depth = s.hit(ray)
                ok = np.isfinite(depth)
                Q = ray[ok, :3] + depth[ok, None] * ray[ok, 3:]
                ranges.append(s.hit(np.array([np.r_[C, look]]))[0])
                img = np.zeros((h * w, 3), np.uint8) + 25
                face_axis = np.argmax(abs(Q), axis=1)
                intensity = np.zeros(len(Q), np.uint8)
                for axis in range(3):
                    for sign in range(2):
                        ids = (face_axis == axis) & ((Q[:, axis] > 0) == bool(sign))
                        uv = (
                            np.clip(np.delete(Q[ids], axis, axis=1) * 0.5 + 0.5, 0, 1)
                            * 479
                        )
                        u, v = uv.T.round().astype(int)
                        intensity[ids] = textures[2 * axis + sign][v, u]
                img[ok] = np.repeat(intensity[:, None], 3, axis=1)
                img = img.reshape(h, w, 3)
                mb = "MB" in cond and i % 2 == 0
                if mb or "DOF" in cond:
                    img = cv2.GaussianBlur(img, (3, 3), 0.65)
                if cond == "MS":
                    img[:] = (
                        110  # Deliberate featureless stress case for failure accounting.
                    )
                image_save(folder / f"Frame_{i:05d}.JPG", img)
                rows.append(
                    dict(
                        image_number=i,
                        **names_xyz("position_", C),
                        rotation_w=q[3],
                        **names_xyz("rotation_", q[:3]),
                        **names_xyz("lookat_", look),
                        depth_of_field="DOF" in cond,
                        motion_blur=mb,
                        sun_azimuth=a if cond == "MS" else 0.2,
                        sun_inclination=0.8,
                    )
                )
            csvfile(folder / "CAMERAS.csv", rows)
        scene["mean_cam_dist_obj"] = np.mean(ranges)
        csvfile(obj / "SCENE.csv", [scene])
    return cfg


def main():
    import pandas as pd

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = fixture(root / "data")
        write_json(root / "small.json", cfg)
        out = root / "results"
        cmd = [
            sys.executable,
            str(ROOT / "run_all.py"),
            "--dataset-root",
            str(root / "data"),
            "--output",
            str(out),
            "--config",
            str(root / "small.json"),
        ]
        subprocess.run(cmd, check=True)
        df = pd.read_csv(out / "tables/per_run.csv")
        ab = pd.read_csv(out / "tables/ml_ablation.csv")
        assert len(df) == 3 * len(ab) > 0 and set(df.method) == {
            "SIFT",
            "ORB",
            "ORB+ML",
        }
        assert not df.duplicated(["object", "pair", "condition", "method"]).any()
        print(df.groupby(["method", "status"]).size(), flush=True)
        assert df.success.any() and (~df.success).any(), (
            "fixture should exercise success and failure"
        )
        for p in [
            "results_to_share.zip",
            "report/presentation_results.md",
            "tables/pose_diagnostic.csv",
            "figures/success_by_method.pdf",
            "models/jeep.json",
        ]:
            assert (out / p).stat().st_size > 0, p
        checkpoint = next((out / "work/geometry").glob("*.mat"))
        mtime = checkpoint.stat().st_mtime_ns
        subprocess.run(cmd, check=True)
        assert checkpoint.stat().st_mtime_ns == mtime
        pd.testing.assert_frame_equal(df, pd.read_csv(out / "tables/per_run.csv"))
        changed = {**cfg, "seed": cfg["seed"] + 1}
        write_json(root / "small.json", changed)
        rejected = subprocess.run(cmd, capture_output=True, text=True)
        assert rejected.returncode and "new --output" in rejected.stderr
        print(
            f"Fixture complete: {len(df)} main/control rows, {len(ab)} ablation rows, {df.success.sum()} successful main/control jobs."
        )


if __name__ == "__main__":
    main()
