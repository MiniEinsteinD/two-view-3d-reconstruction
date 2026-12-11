"""Image-pair selection based on camera geometry and shared visibility."""

from itertools import combinations

import numpy as np

from .common import (
    angles,
    intrinsic,
    project,
    reference,
    rotation_angle,
    sampson,
    stable_seed,
    unit,
)
from .dataset import same_pose
from .surface import visibility


def variants(cfg):
    return [
        ("clean", "fs", 1.0, 0.0, True),
        ("gaussian", "fs", 1.0, 2.0, True),
        ("half", "fs", 0.5, 0.0, True),
        ("unmasked", "fs", 1.0, 0.0, False),
    ] + [(s, s, 1.0, 0.0, True) for s in cfg["native_conditions"]]


def sun_delta(a, b):
    # Record circular azimuth and inclination separately so their conventions remain explicit.
    return np.degrees(np.arctan2(np.sin(b.az - a.az), np.cos(b.az - a.az))), np.degrees(
        b.inc - a.inc
    )


def pair_state(sc, cond, i, j, s, cfg):
    fs = sc["fs"].views
    if cond not in sc:
        return "missing_condition"
    vv = sc[cond].views
    if i not in vv or j not in vv:
        return "missing_image_id"
    if not all(same_pose(fs[k], vv[k], s.diag, cfg) for k in (i, j)):
        return "different_camera_pose"
    if cond.startswith("fs") and any(
        max(abs(x) for x in sun_delta(fs[k], vv[k])) > 0.02 for k in (i, j)
    ):
        return "different_fixed_sun"
    if "mb" in cond and not (vv[i].mb or vv[j].mb):
        return "neither_view_motion_blurred"
    return "available"


def select_pairs(name, sc, s, cfg, cache):
    clean = sc["fs"].views
    ids = sorted(clean)
    center = s.center
    vis = {k: visibility(s, clean[k], cfg, cache) for k in ids}
    dirs = {k: unit(clean[k].C - center) for k in ids}
    bins = {g: [] for g in cfg["angle_bins"]}
    rng = np.random.default_rng(stable_seed(cfg["seed"], name, "pairs"))
    for i, j in combinations(ids, 2):
        theta = float(angles(dirs[i], dirs[j]))
        for g, (lo, hi) in cfg["angle_bins"].items():
            if lo <= theta < hi:
                mb = sc.get("fs-mb")
                asymmetric = False
                if mb and pair_state(sc, "fs-mb", i, j, s, cfg) == "available":
                    asymmetric = mb.views[i].mb != mb.views[j].mb
                    if mb.views[i].mb and not mb.views[j].mb:
                        i, j = j, i
                bins[g].append((i, j, theta, asymmetric, float(rng.random())))
                break
    selected = []
    short = []
    for group, options in bins.items():
        used = set()
        directions = []
        count = 0
        while options and count < cfg["pairs_per_bin"]:

            def priority(opt):
                i, j, _, mb, tie = opt
                mid = unit(dirs[i] + dirs[j])
                separation = min(
                    (1 - float(np.dot(mid, d)) for d in directions), default=1.0
                )
                return (int(i not in used) + int(j not in used), mb, separation, tie)

            item = max(options, key=priority)
            options.remove(item)
            i, j, theta, mb, _ = item
            a, b = clean[i], clean[j]
            shared = vis[i] & vis[j]
            N = int(shared.sum())
            overlap = N / max(1, min(vis[i].sum(), vis[j].sum()))
            if N < cfg["min_shared_samples"] or overlap < cfg["min_overlap_fraction"]:
                continue
            Q = s.samples[shared]
            parallax = float(np.median(angles(Q - a.C, Q - b.C)))
            if parallax < cfg["min_reference_parallax_deg"]:
                continue
            K = intrinsic(cfg)
            R, t, E, F = reference(a, b, K)
            Q = Q[:: max(1, N // 250)]
            xy = np.column_stack([project(Q, v.R, v.C, K)[0] for v in (a, b)])
            eps = float(np.max(sampson(F, xy)))
            if not np.isfinite(eps) or eps > 1e-5:
                raise ValueError(
                    f"{name}, views {i},{j}: inconsistent projected reference epipolar geometry"
                )
            row = dict(
                object=name,
                pair=f"{i:04d}_{j:04d}",
                view1=i,
                view2=j,
                group=group,
                rank=count + 1,
                separation_deg=theta,
                baseline_m=np.linalg.norm(t),
                axis_angle_deg=float(angles(a.look, b.look)),
                reference_rotation_deg=rotation_angle(R),
                shared_samples=N,
                visible1=int(vis[i].sum()),
                visible2=int(vis[j].sum()),
                overlap_smaller_pct=100 * overlap,
                shared_fraction_total_pct=100 * N / len(shared),
                ref_parallax_deg=parallax,
                synthetic_epipolar_max_px=eps,
            )
            for c in [*cfg["native_conditions"], "fs"]:
                row[c + "_availability"] = pair_state(sc, c, i, j, s, cfg)
            selected.append(row)
            used.update((i, j))
            directions.append(unit(dirs[i] + dirs[j]))
            count += 1
        if count < cfg["pairs_per_bin"]:
            short.append(
                dict(
                    object=name,
                    group=group,
                    requested=cfg["pairs_per_bin"],
                    selected=count,
                    reason="no more eligible distinct pairs in predefined interval",
                )
            )
    return selected, short
