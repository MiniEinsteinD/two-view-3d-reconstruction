"""Disk formats, cache identity and deterministic numerical helpers."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def plain(x):
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, np.generic):
        return plain(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, Path):
        return str(x)
    return x


def atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=path.suffix) as f:
        tmp = Path(f.name)
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, data):
    atomic(
        path,
        lambda p: p.write_text(
            json.dumps(plain(data), indent=2, allow_nan=False), encoding="utf8"
        ),
    )


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def save_npz(path, **data):
    atomic(path, lambda p: np.savez_compressed(p, **data))


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f.items())


def stable_seed(*items):
    return int(hashlib.sha256(repr(items).encode()).hexdigest()[:8], 16)


def unit(x):
    x = np.asarray(x, float)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)


def angles(a, b):
    return np.degrees(np.arccos(np.clip((unit(a) * unit(b)).sum(axis=-1), -1, 1)))


def rotation_angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def project(X, R, C, K):
    q = (X - C) @ R.T
    pix = q @ K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = pix[:, :2] / pix[:, 2:3]
    return xy, q[:, 2]


def skew(t):
    x, y, z = t
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def reference(a, b, K):
    R = b.R @ a.R.T
    t = b.R @ (a.C - b.C)
    E = skew(t) @ R
    ki = np.linalg.inv(K)
    F = ki.T @ E @ ki
    return R, t, E, F / max(np.linalg.norm(F), 1e-30)


def sampson(F, xy):
    a = np.column_stack([xy[:, :2], np.ones(len(xy))])
    b = np.column_stack([xy[:, 2:4], np.ones(len(xy))])
    l2 = a @ F.T
    l1 = b @ F
    den = np.sqrt((l2[:, :2] ** 2 + l1[:, :2] ** 2).sum(axis=1))
    return np.divide(
        abs((b * l2).sum(axis=1)), den, out=np.full(len(xy), np.inf), where=den > 1e-15
    )


def intrinsic(cfg, scale=1):
    w, h = cfg["image_size"]
    sw, sh = cfg["sensor_mm"]
    f = cfg["focal_mm"]
    # OpenCV area resize maps a pixel centre u to s*(u+.5)-.5.
    return np.array(
        [
            [w * f / sw * scale, 0, (w / 2 + 0.5) * scale - 0.5],
            [0, h * f / sh * scale, (h / 2 + 0.5) * scale - 0.5],
            [0, 0, 1.0],
        ]
    )


def slug(s):
    return "".join(c.lower() if c.isalnum() else "_" for c in s)


def grid_ids(xy, shape, cell):
    xy = np.asarray(xy).reshape(-1, 2)
    w, h = shape
    inside = np.isfinite(xy).all(1) & (xy >= 0).all(1) & (xy[:, 0] < w) & (xy[:, 1] < h)
    bins = (xy[inside] / cell).astype(int)
    return np.unique(bins[:, 1] * int(np.ceil(w / cell)) + bins[:, 0])


def safe_stat(fn, values):
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    return float(fn(a)) if len(a) else np.nan
