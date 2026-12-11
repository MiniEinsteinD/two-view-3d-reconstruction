"""Adapted from DTU_TwoView/python/features.py. All three ORB rules share descriptors."""

from time import perf_counter

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import load_npz, save_npz
from .surface import image_read


def read_variant(path, scale, sigma, gray=False):
    img = image_read(path, cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if scale != 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if sigma:
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=float(sigma))
    return img


def describe(view, method, scale, sigma, maskpath, cfg, cache):
    key = f"{view.id}_{method}_{scale}_{sigma}_{int(maskpath is not None)}"
    p = cache / (key + ".npz")
    if p.exists():
        return load_npz(p)
    img = read_variant(view.path, scale, sigma, True)
    mask = None if maskpath is None else image_read(maskpath, cv2.IMREAD_GRAYSCALE)
    if mask is not None and scale != 1:
        mask = cv2.resize(
            mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST
        )
    start = perf_counter()
    det = (
        cv2.SIFT_create(nfeatures=cfg["features"])
        if method == "SIFT"
        else cv2.ORB_create(nfeatures=cfg["features"])
    )
    kp, desc = det.detectAndCompute(img, mask)
    sec = perf_counter() - start
    if desc is None:
        desc = (
            np.empty((0, 128), np.float32)
            if method == "SIFT"
            else np.empty((0, 32), np.uint8)
        )
    data = dict(
        kp=np.array([(*k.pt, k.size, k.angle) for k in kp], float).reshape(-1, 4),
        desc=desc,
        seconds=sec,
    )
    save_npz(p, **data)
    return data


def match(a, b, method):
    start = perf_counter()
    rows = []
    if len(a["desc"]) and len(b["desc"]) >= 2:
        norm = cv2.NORM_L2 if method == "SIFT" else cv2.NORM_HAMMING
        for first, second in cv2.BFMatcher(norm).knnMatch(a["desc"], b["desc"], k=2):
            if second.distance == 0:
                continue
            x, y = a["kp"][first.queryIdx], b["kp"][first.trainIdx]
            delta = abs(x[3] - y[3])
            rows.append(
                (
                    *x[:2],
                    *y[:2],
                    first.distance,
                    first.distance / second.distance,
                    abs(np.log(y[2] / x[2])),
                    min(delta, 360 - delta) / 180,
                )
            )
    return np.array(rows, float).reshape(-1, 8), perf_counter() - start


def select(rows, method, model):
    wide = method in ("ORB+ML", "ORB_095")
    pool = np.flatnonzero(rows[:, 5] < (0.95 if wide else 0.80))
    inference = 0.0
    if method == "ORB+ML":
        if model is None:
            raise ValueError("Training fold unavailable")
        start = perf_counter()
        X = (rows[pool, 4:8] - model["mean"]) / model["scale"]
        logits = X @ model["coef"] + model["intercept"]
        # Logistic score >= 0.50 is exactly logit >= 0.
        accepted = pool[logits >= 0]
        order = np.argsort(-logits[logits >= 0], kind="stable")
        inference = perf_counter() - start
    else:
        accepted = pool
        order = np.argsort(rows[accepted, 4], kind="stable")
    used1, used2, keep = set(), set(), []
    for i in accepted[order]:
        a, b = tuple(rows[i, :2]), tuple(rows[i, 2:4])
        if a not in used1 and b not in used2:
            used1.add(a)
            used2.add(b)
            keep.append(i)
    return pool, accepted, np.asarray(keep, int), inference


def fold_model(target, blocks, cfg):
    start = perf_counter()
    train = [n for n in cfg["objects"] if n != target]
    parts = [blocks[n] for n in train if len(blocks[n])]
    data = np.vstack(parts) if parts else np.empty((0, 5))
    y = data[:, -1]
    model = None
    if len(parts) == len(train) and len(train) > 0 and len(np.unique(y)) == 2:
        fit = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced", max_iter=500, random_state=cfg["seed"]
            ),
        )
        fit.fit(data[:, :4], y)
        scaler, reg = fit.steps[0][1], fit.steps[1][1]
        model = dict(
            mean=scaler.mean_,
            scale=scaler.scale_,
            coef=reg.coef_[0],
            intercept=float(reg.intercept_[0]),
        )
    summary = dict(
        held_out=target,
        training_objects="|".join(train),
        samples=len(data),
        positives=int(y.sum()),
        negatives=int(len(y) - y.sum()),
        positive_fraction=float(y.mean()) if len(y) else None,
        available=model is not None,
        fit_s=perf_counter() - start,
    )
    return model, summary
