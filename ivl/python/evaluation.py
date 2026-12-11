"""Put unit-baseline points into world metres, then evaluate against the original mesh."""

from time import perf_counter

import numpy as np
from scipy.io import loadmat

from .common import (
    angles,
    atomic,
    load_npz,
    rotation_angle,
    safe_stat,
    sampson,
    save_npz,
    slug,
    unit,
)
from .features import read_variant
from .geometry import triangulate, validate
from .surface import evaluate_cloud


def ply(path, xyz, color):
    xyz = np.asarray(xyz, np.float32).reshape(-1, 3)
    color = np.asarray(color, np.uint8).reshape(-1, 3)

    def write(p):
        with p.open("wb") as f:
            f.write(
                (
                    "ply\nformat binary_little_endian 1.0\nelement vertex "
                    + str(len(xyz))
                    + "\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
                ).encode()
            )
            data = np.empty(len(xyz), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
            data["xyz"] = xyz
            data["rgb"] = color
            f.write(data.tobytes())

    atomic(path, write)


def to_world(X, baseline, a):
    return X * baseline @ a.R + a.C


def colors(img, xy):
    ij = np.rint(xy).astype(int)
    return img[
        np.clip(ij[:, 1], 0, img.shape[0] - 1),
        np.clip(ij[:, 0], 0, img.shape[1] - 1),
        ::-1,
    ]


def read_geom(path):
    d = loadmat(path)
    return {
        k: (
            str(np.asarray(v).ravel()[0])
            if k in ("status", "detail") and np.asarray(v).size
            else ""
            if k in ("status", "detail")
            else v
        )
        for k, v in d.items()
        if not k.startswith("_")
    }


def geometric_status(row, g, n, ret, cfg):
    if row["training_unavailable"]:
        return "training_fold_unavailable"
    if min(row["kp1"], row["kp2"]) < 8:
        return "insufficient_detected_features"
    if row["knn_candidates"] < 8:
        return "insufficient_candidates"
    if row["unique"] < 8:
        return "insufficient_unique_matches"
    if g["status"] != "ok":
        return {
            "few_inliers": "insufficient_ransac_inliers",
            "few_matches": "insufficient_unique_matches",
        }.get(g["status"], g["status"])
    if n < 8:
        return "insufficient_ransac_inliers"
    if ret.get("finite", 0) < cfg["success_points"]:
        return "insufficient_finite_points"
    if ret.get("positive", 0) < cfg["success_points"]:
        return "insufficient_positive_depth"
    if ret.get("retained", 0) < cfg["success_points"]:
        return (
            "excessive_reprojection_error"
            if ret.get("rejected_reprojection", 0)
            else "insufficient_retained_points"
        )
    return "ok"


def evaluate_job(row, sc, s, cfg, out):
    refdir = out / "cache/cases" / row["case"]
    ref = load_npz(refdir / "reference.npz")
    g = read_geom(out / "work/geometry" / (row["job"] + ".mat"))
    method = row["method"]
    src = "SIFT" if method == "SIFT" else "ORB"
    raw = load_npz(refdir / (src + ".npz"))
    sel = load_npz(refdir / (slug(method) + "_select.npz"))
    xy = raw["rows"][sel["keep"], :4]
    n = len(xy)
    ii = np.asarray(g.get("inliers", np.zeros(n)), bool).reshape(-1)
    obs = xy[ii]
    K = ref["K"]
    Rref = ref["Rref"]
    tref = ref["tref"].reshape(3)
    baseline = np.linalg.norm(tref)
    a, b = [sc[row["source"]].views[k] for k in (row["view1"], row["view2"])]
    scale = row["scale"]
    size = np.round(np.array(cfg["image_size"]) * scale).astype(int)
    f = g.get("F", np.full((3, 3), np.nan))
    R = g.get("R", np.full((3, 3), np.nan))
    t = g.get("t", np.full(3, np.nan)).reshape(-1)
    rref = sampson(ref["Fref"], obs)
    rest = sampson(f, obs)
    m = {
        **row,
        "status_detail": g.get("detail", ""),
        "ransac_inliers": int(ii.sum()),
        "outliers": n - int(ii.sum()),
        "inlier_ratio": ii.mean() if n else None,
        "sampson_est_median_px": safe_stat(np.median, rest),
        "sampson_est_p90_px": safe_stat(lambda x: np.percentile(x, 90), rest),
        "sampson_ref_median_px": safe_stat(np.median, rref),
        "inlier_reference_agreement": int(np.sum(rref <= row["sampson_threshold_px"])),
        "inlier_reference_precision": np.mean(rref <= row["sampson_threshold_px"])
        if len(obs)
        else None,
    }
    if not np.isfinite(f).all():
        m["outliers"] = None
        m["inlier_ratio"] = None
    for k in (
        "ransac_s",
        "pose_s",
        "tri_s",
        "exact_s",
        "condition8",
        "degenerate_draws",
    ):
        m[k] = float(np.asarray(g[k]).item()) if k in g else np.nan
    m["ill_conditioned_consensus"] = (
        bool(m["condition8"] > 1e4) if np.isfinite(m["condition8"]) else None
    )
    m["rotation_error_deg"] = (
        rotation_angle(R @ Rref.T) if np.isfinite(R).all() else np.nan
    )
    m["translation_direction_error_deg"] = (
        float(angles(t, tref)) if np.isfinite(t).all() else np.nan
    )
    start = perf_counter()
    XYZ = {}
    valid = {}
    normdist = {}
    details = {}
    shared = ref["shared"]
    thresholds = cfg["coverage_fraction"]
    diag = {}
    cloud_dir = out / "reconstructions" / slug(row["object"]) / row["case"]
    io_start = perf_counter()
    img = read_variant(a.path, scale, 0.0)
    io_s = perf_counter() - io_start
    archive = dict(
        F=f,
        E=g.get("E", np.full((3, 3), np.nan)),
        R=R,
        t=t,
        xy=xy,
        inliers=ii,
        ref_sampson=rref,
        est_sampson=rest,
        **{k: v for k, v in ref.items() if k != "shared"},
    )
    val_s = 0.0
    for label, rot, tr in [("est", R, t), ("exact", Rref, unit(tref))]:
        X = np.asarray(g.get("X_" + label, np.empty((0, 3)))).reshape(-1, 3)
        if label == "exact" and len(obs) >= 8 and not len(X):
            X = triangulate(obs[:, :2], obs[:, 2:4], K, rot, tr)
        associated = obs if len(X) else obs[:0]
        timer = perf_counter()
        keep, q, arr = validate(X, associated, K, rot, tr, scale, cfg)
        if label == "est":
            val_s = perf_counter() - timer
        all_world = to_world(X, baseline, a)
        world = all_world[keep]
        surf, dist, near = evaluate_cloud(
            s,
            shared,
            world,
            associated[keep, :2],
            a,
            K,
            size,
            cfg["grid_px"] * scale,
            thresholds,
        )
        XYZ[label] = all_world
        valid[label] = keep
        normdist[label] = dist
        details[label] = {**q, **surf}
        archive.update(
            {
                label + "_world": all_world,
                label + "_valid": keep,
                label + "_validation": arr,
                label + "_distance": dist,
            }
        )
        io_start = perf_counter()
        ply(
            cloud_dir / (slug(method) + "_" + label + ".ply"),
            world,
            colors(img, associated[keep, :2]),
        )
        io_s += perf_counter() - io_start
        # All finite inliers (before validity filtering) provide a second diagnostic.
        fin = np.isfinite(all_world).all(1)
        diag[label + "_all_finite_surface_median_m"] = safe_stat(
            np.median, s.distances(all_world[fin])
        )
        diag[label + "_all_finite_count"] = int(fin.sum())
    diag.update({"est_" + k: v for k, v in details["est"].items()})
    diag.update({"exact_" + k: v for k, v in details["exact"].items()})
    common = np.zeros(len(obs), bool)
    if len(valid["est"]) == len(valid["exact"]) == len(obs):
        common = valid["est"] & valid["exact"]
    diag["common_retained"] = int(common.sum())
    for label in ("est", "exact"):
        comparable = XYZ[label][common] if common.any() else np.empty((0, 3))
        diag[label + "_common_median_m"] = safe_stat(np.median, s.distances(comparable))
    diag["common_delta_exact_minus_est_m"] = (
        diag["exact_common_median_m"] - diag["est_common_median_m"]
    )
    archive["common_retained"] = common
    hits1 = s.world_hits(a, obs[:, :2], K)
    hits2 = s.world_hits(b, obs[:, 2:4], K)
    raydist = np.linalg.norm(hits1 - hits2, axis=1)
    ray_ok = np.isfinite(raydist)
    archive["reference_ray_pair_distance_m"] = raydist
    m.update(
        reference_double_hits=int(ray_ok.sum()),
        ray_pair_median_m=safe_stat(np.median, raydist),
        ray_agreement_1pct_among_double_hits=float(
            np.mean(raydist[ray_ok] <= s.diag * 0.01)
        )
        if ray_ok.any()
        else np.nan,
    )
    m.update(details["est"])
    m.update(
        validation_s=val_s,
        small_parallax_flag=m["parallax_median_deg"] < 1
        if np.isfinite(m["parallax_median_deg"])
        else None,
    )
    m["status"] = geometric_status(row, g, len(obs), m, cfg)
    m["success"] = m["retained"] >= cfg["success_points"]
    m["core_s"] = (
        m["extract_s"]
        + m["match_s"]
        + m["selection_s"]
        + m["ransac_s"]
        + m["pose_s"]
        + m["tri_s"]
        + val_s
    )
    m["evaluation_status"] = "ok" if shared.any() else "invalid_reference_evaluation"
    m["evaluation_s"] = max(0.0, perf_counter() - start - val_s - io_s)
    save_npz(out / "geometry" / (row["job"] + ".npz"), **archive)
    return m, {
        **{
            k: row[k]
            for k in (
                "job",
                "object",
                "condition",
                "protocol",
                "source",
                "pair",
                "group",
                "method",
                "role",
            )
        },
        "same_ransac_inliers": len(obs),
        "estimated_success": m["success"],
        "exact_success": details["exact"]["retained"] >= cfg["success_points"],
        **diag,
    }


def primary_after_reference_error(row, out, cfg, err):
    """A failed reference query must not erase a completed image-based reconstruction."""
    geom = read_geom(out / "work/geometry" / (row["job"] + ".mat"))
    src = loadmat(out / "work/matches" / (row["job"] + ".mat"))
    xy = src["xy"]
    ii = np.asarray(geom.get("inliers", np.zeros(len(xy))), bool).reshape(-1)
    X = np.asarray(geom.get("X_est", np.empty((0, 3)))).reshape(-1, 3)
    R = geom.get("R", np.eye(3))
    t = np.asarray(geom.get("t", np.zeros(3))).reshape(3)
    obs = xy[ii] if len(X) else xy[:0]
    _, m, _ = validate(X, obs, src["K1"], R, t, row["scale"], cfg)
    return {
        **row,
        **m,
        "success": m["retained"] >= cfg["success_points"],
        "status": geometric_status(row, geom, int(ii.sum()), m, cfg),
        "evaluation_status": "invalid_reference_evaluation",
        "status_detail": str(err),
    }
