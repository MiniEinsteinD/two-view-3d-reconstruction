"""IVL metadata, safe archive extraction and Blender-to-CV conversion."""

import csv
import re
import shutil
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .common import angles, atomic, rotation_angle, write_json


def key(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        sample = f.read(8192)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        return [
            {key(k): str(v).strip() for k, v in row.items() if k}
            for row in csv.DictReader(f, dialect=dialect)
        ]


def field(row, *names):
    for n in names:
        if key(n) in row:
            return row[key(n)]
    raise ValueError(f"Missing field {names[0]}. Available columns: {list(row)}")


def vector(row, bases, axes="xyz"):
    return np.array([float(field(row, *[base + a for base in bases])) for a in axes])


def boolean(s):
    if s.lower() in ("true", "1", "yes"):
        return True
    if s.lower() in ("false", "0", "no"):
        return False
    raise ValueError(f"Unrecognized Boolean {s!r}")


def index(path):
    match = re.search(r"(\d+)(?:[^\d]*)$", path.stem)
    return int(match.group(1)) if match else None


def extract_archive(source, target):
    marker = target / ".extracted.json"
    signature = [
        str(source.resolve()),
        source.stat().st_size,
        source.stat().st_mtime_ns,
    ]
    import json

    if marker.exists() and json.loads(marker.read_text()) == signature:
        return target
    if marker.exists():
        raise ValueError(
            f"Archive changed. Select a fresh --output directory: {source}"
        )
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as z:
        for item in z.infolist():
            rel = Path(item.filename.replace("\\", "/"))
            if (
                item.is_dir()
                or "__MACOSX" in rel.parts
                or rel.suffix.lower()
                not in (
                    ".jpg",
                    ".jpeg",
                    ".obj",
                    ".csv",
                    ".png",
                    ".bmp",
                    ".tif",
                    ".tiff",
                    ".zip",
                )
            ):
                continue
            dest = (target / rel).resolve()
            if not dest.is_relative_to(target.resolve()):
                raise ValueError(f"Invalid archive member {rel}")
            # Geometry-only OBJ is distributed separately from original art archives.
            if rel.suffix.lower() == ".zip" and any(
                w in key(rel.stem) for w in ("original", "texture", "material")
            ):
                continue

            def unpack(p):
                with z.open(item) as a, p.open("wb") as b:
                    shutil.copyfileobj(a, b)

            atomic(dest, unpack)
    write_json(marker, signature)
    return target


def dataset_root(source, cache):
    if source.is_file():
        if not zipfile.is_zipfile(source):
            raise ValueError(
                "Dataset file must be a ZIP or specify the extracted directory"
            )
        root = extract_archive(source, cache / "dataset")
    else:
        root = source
    if not root.is_dir():
        raise ValueError(f"Dataset root does not exist: {root}")
    if not any(p.name.lower() == "cameras.csv" for p in root.rglob("*.[cC][sS][vV]")):
        archives = [
            p
            for p in root.rglob("*")
            if p.suffix.lower() == ".zip"
            and not any(x in key(p.stem) for x in ("original", "texture", "material"))
        ]
        if not archives:
            raise ValueError(f"No cameras.csv or dataset archives under {root}")
        dest = cache / "expanded"
        for idx, p in enumerate(sorted(archives)):
            extract_archive(p, dest / f"{idx}_{p.stem}")
        return dataset_root(dest, cache / "nested")
    return root


@dataclass
class View:
    id: int
    path: Path
    C: np.ndarray
    R: np.ndarray
    look: np.ndarray
    dof: bool
    mb: bool
    az: float
    inc: float
    mask: Path | None
    axis_error: float


@dataclass
class Scene:
    folder: Path
    meta: dict
    views: dict


CONDITIONS = (
    "fs",
    "fs-dof",
    "fs-mb",
    "fs-dof-mb",
    "ms",
    "ms-dof",
    "ms-mb",
    "ms-dof-mb",
)


def condition_name(path, overrides):
    for part in reversed(path.parts):
        if part in overrides:
            return overrides[part]
        words = re.findall("[a-z0-9]+", part.lower())
        for i, t in enumerate(words):
            if t in ("fs", "ms"):
                return "-".join([t] + [v for v in ("dof", "mb") if v in words[i + 1 :]])
        if key(part) in {key(c) for c in CONDITIONS}:
            return next(c for c in CONDITIONS if key(c) == key(part))
    return None


def object_name(text, cfg):
    text = key(text)
    aliases = {
        "Empire Vase": ["vase"],
        "Bicycle": ["bike"],
        "Statue": ["statue"],
        "Hydrant": ["hydrant"],
        "Jeep": ["jeep"],
    }
    names = [
        n
        for n in cfg["objects"]
        if any(
            key(a) in text
            for a in [n, *aliases.get(n, []), *cfg["object_aliases"].get(n, [])]
        )
    ]
    return names[0] if len(names) == 1 else None


@lru_cache(maxsize=8192)
def image_info(path):
    with Image.open(path) as im:
        ex = im.getexif()
        sub = ex.get_ifd(34665) if 34665 in ex else {}
        f = sub.get(37386, ex.get(37386))
        return (
            im.size,
            None if f is None else float(f),
            str(ex.get(272, "")),
            int(ex.get(274, 1)),
        )


def read_scene(folder, camfile, meta, cfg, cond):
    images = {}
    masks = {}
    for p in sorted(folder.rglob("*")):
        ext = p.suffix.lower()
        if ext not in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"):
            continue
        ident = index(p)
        if ident is None:
            continue
        ismask = (
            "mask" in str(p.relative_to(folder)).lower()
            or "silhouette" in str(p.relative_to(folder)).lower()
        )
        if not ismask and ext not in (".jpeg", ".jpg"):
            continue
        dest = masks if ismask else images
        if ident in dest:
            raise ValueError(f"Ambiguous image or mask {ident}: {dest[ident]} and {p}")
        dest[ident] = p
    views = {}
    for row in rows(camfile):
        ident = int(field(row, "image_number", "image", "frame"))
        if ident not in images or ident in views:
            raise ValueError(f"{camfile}: missing JPG or duplicate ID {ident}")
        C = vector(row, ["cam_position", "position", "camera_position"])
        q = vector(row, ["cam_rotation", "rotation", "camera_rotation"], "wxyz")
        if abs(np.linalg.norm(q) - 1) > 1e-3:
            raise ValueError(f"Invalid quaternion {camfile}:{ident}")
        R = np.diag([1, -1, -1]) @ Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix().T
        look = vector(row, ["cam_lookat", "lookat", "camera_lookat"])
        err = float(angles(R[2], look))
        if (
            not np.isfinite([*C, *look, err]).all()
            or not np.allclose(R @ R.T, np.eye(3), atol=1e-8)
            or abs(np.linalg.det(R) - 1) > 1e-8
            or err > cfg["validate_look_deg"]
        ):
            raise ValueError(
                f"Invalid camera convention, {camfile} image {ident}, optical-axis disagreement {err:.3f} degrees"
            )
        size, focal, model, orientation = image_info(images[ident])
        if (
            list(size) != cfg["image_size"]
            or (focal is not None and abs(focal - cfg["focal_mm"]) > 0.1)
            or orientation != 1
        ):
            raise ValueError(
                f"{images[ident]}: unexpected size {size}, focal length {focal} or EXIF orientation {orientation}"
            )
        sensor = re.search(r"blender\s*([0-9.]+)", model, re.I)
        if sensor and abs(float(sensor[1]) - cfg["sensor_mm"][0]) > 0.1:
            raise ValueError(f"EXIF sensor width disagrees: {model}")
        v = View(
            ident,
            images[ident],
            C,
            R,
            look,
            boolean(field(row, "depth_of_field", "dof")),
            boolean(field(row, "motion_blur", "mb")),
            float(field(row, "sun_azimuth")),
            float(field(row, "sun_inclination")),
            masks.get(ident),
            err,
        )
        if (
            not np.isfinite([v.az, v.inc]).all()
            or v.dof != ("dof" in cond)
            or (v.mb and "mb" not in cond)
        ):
            raise ValueError(
                f"Condition/metadata disagreement {cond} {camfile}:{ident}"
            )
        views[ident] = v
    if set(views) != set(images) or len(views) != int(
        field(meta, "images_count", "image_count")
    ):
        raise ValueError(f"Image, row and declared counts disagree: {folder}")
    if field(meta, "unit_system").upper() != "METRIC" or field(
        meta, "unit_length"
    ).upper() not in ("METERS", "METRES", "METER"):
        raise ValueError(f"Unsupported units: {folder}")
    return Scene(folder, meta, views)


def discover(root, cfg):
    allfiles = sorted(
        p for p in root.rglob("*") if p.is_file() and "__MACOSX" not in p.parts
    )
    scenes = {n: {} for n in cfg["objects"]}
    for p in allfiles:
        if p.name.lower() != "cameras.csv":
            continue
        sc = []
        for parent in (p.parent, *p.parent.parents):
            if not parent.is_relative_to(root):
                break
            sc = [q for q in parent.iterdir() if q.name.lower() == "scene.csv"]
            if sc:
                break
        if len(sc) != 1:
            raise ValueError(f"Missing scene.csv beside {p}")
        meta_rows = rows(sc[0])
        if len(meta_rows) != 1:
            raise ValueError(f"Expected one metadata row in {sc[0]}")
        meta = meta_rows[0]
        name = object_name(
            field(meta, "scene_name") + " " + str(p.parent.relative_to(root)), cfg
        )
        if name is None:
            continue
        cond = condition_name(p.parent, cfg["condition_overrides"])
        if cond not in CONDITIONS or cond in scenes[name]:
            raise ValueError(f"Unknown or ambiguous acquisition folder: {p.parent}")
        scenes[name][cond] = read_scene(p.parent, p, meta, cfg, cond)
    meshes = {}
    for name, data in scenes.items():
        if "fs" not in data:
            raise ValueError(
                f"No clean fs scene for {name}. Check the root or object_aliases."
            )
        opt = cfg["mesh_overrides"].get(name, {})
        files = [
            p
            for p in allfiles
            if p.suffix.lower() == ".obj"
            and object_name(str(p.relative_to(root)), cfg) == name
        ]
        if opt.get("path"):
            files = [root / opt["path"]]
        if len(files) > 1:
            primary = [
                p
                for p in files
                if not any(
                    w in str(p.relative_to(root)).lower()
                    for w in ["original", "texture", "material"]
                )
            ]
            if len(primary) == 1:
                files = primary
        if len(files) != 1 or not files[0].is_file():
            raise ValueError(
                f"Expected one geometry-only OBJ for {name}; found {files}. Set mesh_overrides.{name}.path relative to the dataset root."
            )
        meshes[name] = files[0]
    return scenes, meshes


def same_pose(a, b, diagonal, cfg):
    return (
        np.linalg.norm(a.C - b.C) <= cfg["position_tolerance_fraction"] * diagonal
        and rotation_angle(a.R @ b.R.T) <= cfg["pose_tolerance_deg"]
    )
