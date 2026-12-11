"""CPU BVH over original triangles. Area sampling is used only for coverage."""

from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from .common import (
    atomic,
    grid_ids,
    intrinsic,
    load_npz,
    project,
    safe_stat,
    save_npz,
    slug,
    stable_seed,
    unit,
    write_json,
)
from .dataset import field, vector


def image_read(path, flag=cv2.IMREAD_COLOR):
    data = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flag)
    if data is None:
        raise ValueError(f"Cannot decode {path}")
    return data


def image_save(path, data):
    ext = Path(path).suffix
    ok, encoded = cv2.imencode(ext, data)
    if not ok:
        raise IOError(f"Encoding failed {path}")
    atomic(path, lambda p: encoded.tofile(p))


def rays(view, xy, K):
    coords = np.column_stack([xy, np.ones(len(xy))]) @ np.linalg.inv(K).T @ view.R
    return np.ascontiguousarray(
        np.column_stack([np.broadcast_to(view.C, coords.shape), coords]),
        dtype=np.float32,
    )


class Surface:
    def __init__(self, v, f, cfg, name):
        self.v = np.ascontiguousarray(v, np.float32)
        self.f = np.ascontiguousarray(f, np.uint32)
        self.scene = o3d.t.geometry.RaycastingScene(nthreads=cfg.get("ray_threads", 4))
        self.scene.add_triangles(o3d.core.Tensor(self.v), o3d.core.Tensor(self.f))
        self.center = (self.v.min(0) + self.v.max(0)) / 2
        self.diag = float(np.linalg.norm(np.ptp(self.v, axis=0)))
        if self.diag <= 0:
            raise ValueError("Reference mesh has zero extent")
        rng = np.random.default_rng(stable_seed(cfg["seed"], name, "surface"))
        areas = np.empty(len(f))
        for i in range(0, len(f), 150000):
            t = self.v[self.f[i : i + 150000]]
            areas[i : i + len(t)] = (
                np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
                / 2
            )
        ids = rng.choice(len(f), size=cfg["surface_samples"], p=areas / areas.sum())
        t = self.v[self.f[ids]]
        a, b = rng.random((2, len(ids)))
        a = np.sqrt(a)
        self.samples = (
            t[:, 0] * (1 - a[:, None])
            + t[:, 1] * (a * (1 - b))[:, None]
            + t[:, 2] * (a * b)[:, None]
        ).astype(np.float32)
        self.threads = cfg.get("ray_threads", 4)

    def hit(self, r):
        return self.scene.cast_rays(
            o3d.core.Tensor(np.ascontiguousarray(r, np.float32)), nthreads=self.threads
        )["t_hit"].numpy()

    def distances(self, X):
        if not len(X):
            return np.empty(0)
        return self.scene.compute_distance(
            o3d.core.Tensor(np.ascontiguousarray(X, np.float32)), nthreads=self.threads
        ).numpy()

    def mask(self, view, K, size):
        w, h = size
        mask = np.zeros((h, w), np.uint8)
        for i in range(0, h, 48):
            yy, xx = np.mgrid[i : min(h, i + 48), :w]
            ray = rays(view, np.column_stack([xx.ravel(), yy.ravel()]), K)
            mask[i : i + len(yy)] = 255 * np.isfinite(self.hit(ray)).reshape(xx.shape)
        return mask

    def visible(self, view, K, size, tol):
        xy, z = project(self.samples, view.R, view.C, K)
        valid = (z > 0) & (xy >= 0).all(1) & (xy[:, 0] < size[0]) & (xy[:, 1] < size[1])
        ids = np.flatnonzero(valid)
        d = self.samples[ids] - view.C
        ray = np.column_stack([np.broadcast_to(view.C, d.shape), d])
        depth = self.hit(ray)
        valid[ids] = np.abs(1 - depth) * np.linalg.norm(d, axis=1) <= tol * self.diag
        return valid

    def world_hits(self, view, xy, K):
        ray = rays(view, xy, K)
        if not len(ray):
            return np.empty((0, 3))
        d = self.hit(ray)
        xyz = np.full((len(ray), 3), np.nan)
        ok = np.isfinite(d)
        xyz[ok] = ray[ok, :3] + ray[ok, 3:] * d[ok, None]
        return xyz


def mask_agreement(a, b):
    return np.count_nonzero((a > 0) & (b > 0)) / max(
        1, np.count_nonzero((a > 0) | (b > 0))
    )


def supplied(view, size):
    m = image_read(view.mask, cv2.IMREAD_GRAYSCALE)
    if tuple(m.shape[::-1]) != tuple(size):
        raise ValueError(f"Wrong mask size {view.mask}")
    return (m > 127).astype(np.uint8) * 255


def load_reference(path, name, clean, cfg, out):
    from .objio import load_obj

    cached = out / "cache" / slug(name) / "obj.npz"
    if cached.exists():
        data = load_npz(cached)
        raw, faces = data["vertices"], data["faces"]
    else:
        raw, faces = load_obj(path)
        save_npz(cached, vertices=raw, faces=faces)
    expected = vector(clean.meta, ["scene_center"])
    dims = np.array(
        [float(field(clean.meta, "scene_" + a)) for a in ("width", "depth", "height")]
    )
    opt = cfg["mesh_overrides"].get(name, {})
    transforms = {
        "world_z_up": np.eye(4),
        "obj_y_up": np.array(
            [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]]
        ),
    }
    if "matrix" in opt:
        transforms = {"documented_export_transform": np.array(opt["matrix"], float)}
    candidates = []
    for convention, M in transforms.items():
        if (
            M.shape != (4, 4)
            or not np.allclose(M[3], [0, 0, 0, 1])
            or abs(np.linalg.det(M[:3, :3])) < 1e-12
        ):
            raise ValueError("Invalid mesh export matrix")
        v = raw @ M[:3, :3].T + M[:3, 3]
        box = np.ptp(v, axis=0)
        ctr = (v.min(0) + v.max(0)) / 2
        score = (np.linalg.norm(box - dims) + np.linalg.norm(ctr - expected)) / max(
            np.linalg.norm(dims), 1e-12
        )
        candidates.append((score, convention, M))
    score, conv, M = min(candidates, key=lambda it: it[0])
    v = raw @ M[:3, :3].T + M[:3, 3]
    s = Surface(v, faces, cfg, name)
    d = out / "calibration_validation" / slug(name)
    K = intrinsic(cfg)
    w, h = cfg["image_size"]
    evidence = []
    for i in np.linspace(0, len(clean.views) - 1, min(5, len(clean.views)), dtype=int):
        view = list(sorted(clean.views.items()))[i][1]
        img = image_read(view.path)
        mask = s.mask(view, K, (w, h))
        xy, z = project(s.samples, view.R, view.C, K)
        front = (z > 0).mean()
        boundary = (
            cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        )
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 35, 100)
        edist = cv2.distanceTransform((edges == 0).astype("uint8"), cv2.DIST_L2, 5)
        others = edist[boundary]
        edge_support = float((others <= max(2, w / 480)).mean()) if len(others) else 0.0
        overlay = img.copy()
        overlay[boundary] = [30, 40, 250]
        sample = xy[:: max(1, len(xy) // 1000)]
        for x, y in sample[np.isfinite(sample).all(1)].round().astype(int):
            cv2.circle(overlay, (int(x), int(y)), 1, (40, 200, 255), -1)
        image_save(d / f"view_{view.id}_projection.jpg", overlay)
        iou = mask_agreement(mask, supplied(view, (w, h))) if view.mask else None
        evidence.append(
            dict(
                image=view.id,
                fraction_in_front=front,
                silhouette_image_fraction=np.mean(mask > 0),
                edge_support=edge_support,
                mask_iou=iou,
                optical_axis_error_deg=view.axis_error,
            )
        )
    all_views = list(clean.views.values())
    center_ray = np.array([np.r_[c.C, unit(c.look)] for c in all_views], np.float32)
    center_hits = s.hit(center_ray)
    finite_hits = center_hits[np.isfinite(center_hits)]
    measured = float(np.mean(finite_hits)) if len(finite_hits) else np.nan
    declared = float(field(clean.meta, "mean_cam_dist_obj"))
    # Blender scene bounds may enclose empty space of transformed component boxes.
    outside = np.maximum(abs(s.center - expected) + (np.ptp(s.v, axis=0) - dims) / 2, 0)
    excess = float(np.linalg.norm(outside) / np.linalg.norm(dims))
    record = dict(
        center_ray_mean_m=measured,
        metadata_center_ray_mean_m=declared,
        center_ray_hit_fraction=len(finite_hits) / len(center_hits),
        outside_scene_fraction=excess,
        triangle_count=len(faces),
        mesh=path,
        axes=conv,
        transform=M,
        scene_extent=dims,
        scene_center=expected,
        mesh_center=s.center,
        mesh_extent=np.ptp(s.v, axis=0),
        bbox_discrepancy_fraction=score,
        candidates=[(a, b) for a, b, _ in candidates],
        K=K,
        views=evidence,
    )
    write_json(d / "alignment.json", record)
    bad = any(
        e["fraction_in_front"] < 0.98
        or not 0.0005 < e["silhouette_image_fraction"] < 0.96
        or (e["mask_iou"] is not None and e["mask_iou"] < cfg["mask_iou_min"])
        for e in evidence
    )
    if (
        bad
        or excess > 0.05
        or score > 0.50
        or (
            len(finite_hits) > 0.8 * len(all_views)
            and abs(measured - declared) > 0.12 * s.diag
        )
        or np.median([e["edge_support"] for e in evidence])
        < cfg.get("min_edge_support", 0.24)
    ):
        raise ValueError(
            f"{name}: mesh/image/scene alignment failed. Review {d}/alignment.json and overlays. Check the geometry-only OBJ and exporter axes; mesh_overrides accepts a documented 4x4 transform. No geometry was fitted."
        )
    return s


def visibility(s, view, cfg, cache):
    p = cache / f"visible_{view.id}.npz"
    if p.exists():
        return load_npz(p)["visible"]
    result = s.visible(
        view, intrinsic(cfg), cfg["image_size"], cfg["visibility_depth_fraction"]
    )
    save_npz(p, visible=result)
    return result


def object_mask(s, view, cfg, cache):
    p = cache / f"mask_{view.id}.png"
    if not p.exists():
        m = s.mask(view, intrinsic(cfg), cfg["image_size"])
        if view.mask:
            actual = supplied(view, cfg["image_size"])
            if mask_agreement(actual, m) < cfg["mask_iou_min"]:
                raise ValueError(f"Mask/mesh mismatch {view.mask}")
            m = actual
        image_save(p, m)
    return p


def evaluate_cloud(s, shared, X, xy, a, K, size, cell, tolerances):
    dist = s.distances(X)
    Q = s.samples[shared]
    support = grid_ids(project(Q, a.R, a.C, K)[0], size, cell)
    hits = grid_ids(xy, size, cell)
    nearest = cKDTree(X).query(Q)[0] if len(X) and len(Q) else np.full(len(Q), np.inf)
    result = dict(
        eligible_cells=len(support),
        sampled_cells=len(np.intersect1d(support, hits)),
        shared_visible_samples=len(Q),
        occupied_retained_cells=len(hits),
    )
    result["shared_grid_pct"] = (
        100 * result["sampled_cells"] / len(support) if len(support) else np.nan
    )
    for frac in tolerances:
        result[f"coverage_{frac:g}"] = (
            100 * np.mean(nearest <= s.diag * frac) if len(Q) else np.nan
        )
    for k, fn in [
        ("mean", np.mean),
        ("median", np.median),
        ("rmse", lambda x: np.sqrt(np.mean(x * x))),
        ("p90", lambda x: np.percentile(x, 90)),
        ("p95", lambda x: np.percentile(x, 95)),
    ]:
        result["surface_" + k + "_m"] = safe_stat(fn, dist)
        result["surface_" + k + "_pct_diagonal"] = (
            result["surface_" + k + "_m"] * 100 / s.diag
        )
    return result, dist, nearest
