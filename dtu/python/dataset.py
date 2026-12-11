"""DTU inventory, projection matrices and feature-independent pair selection."""
from itertools import combinations
from pathlib import Path
import re

import cv2
import numpy as np


def cameras_and_scenes(cfg):
    root = Path(cfg["data_root"])
    rectified = root / "Rectified"
    if not rectified.is_dir():
        raise FileNotFoundError(f"Check data_root in config.json: {rectified}")
    scenes, cameras = {}, {}
    pattern = re.compile(rf"rect_(\d+)_{int(cfg['lighting'])}_r5000\.png", re.I)
    for directory in sorted(rectified.iterdir()):
        scan = re.fullmatch(r"scan(\d+)", directory.name, re.I)
        if not scan or not directory.is_dir():
            continue
        views = {}
        for path in sorted(directory.iterdir()):
            match = pattern.fullmatch(path.name)
            if match:
                view = int(match[1])
                views[view] = path
                if view not in cameras:
                    p = np.loadtxt(root / cfg["camera_folder"] / f"pos_{view:03d}.txt")
                    if p.shape != (3, 4) or not np.isfinite(p).all():
                        raise ValueError(f"Invalid projection for {view}")
                    k, r, center, *_ = cv2.decomposeProjectionMatrix(p if np.linalg.det(p[:,:3]) > 0 else -p)
                    cameras[view] = (p, k/k[2,2], r, center[:3,0]/center[3,0])
        if len(views) < 2:
            raise ValueError(f"{directory}: need two views at light {cfg['lighting']}")
        scenes[int(scan[1])] = views
    if not scenes:
        raise ValueError("No scan folders found under Rectified.")
    return scenes, cameras


def scene_pairs(scan, views, cameras, cfg, mode):
    items = []
    for a,b in combinations(sorted(views), 2):
        _, _, r1, c1 = cameras[a]
        _, _, r2, c2 = cameras[b]
        baseline = float(np.linalg.norm(c2-c1))
        angle = float(np.degrees(np.arccos(np.clip(r1[2] @ r2[2], -1, 1))))
        items.append(dict(scan=scan, view1=a, view2=b, baseline=baseline, angle_deg=angle))
    items.sort(key=lambda row: (row["baseline"], row["view1"], row["view2"]))
    groups = np.array_split(np.arange(len(items)), 3)
    chosen = set()
    rng = np.random.default_rng(cfg["seed"] + scan)
    for name, ids in zip(("short","medium","long"), groups):
        for i in ids:
            items[i]["separation"] = name
        if len(ids):
            count = min(len(ids), cfg["pairs_per_separation_group"])
            chosen.update(rng.choice(ids, size=count, replace=False).tolist())
    if mode == "batch":
        # Include each view at least once and retain the pilot pair.
        seen = {items[i][v] for i in chosen for v in ("view1","view2")}
        for i,row in enumerate(items):
            if (row["view1"],row["view2"]) == (1,2) or not {row["view1"],row["view2"]} <= seen:
                chosen.add(i)
                seen.update((row["view1"],row["view2"]))
        items = [items[i] for i in sorted(chosen)]
    if mode == "pilot":
        items = [row for row in items if (scan,row["view1"],row["view2"]) == (1,1,2)]
    return sorted(items,key=lambda row:(row["view1"],row["view2"]))
