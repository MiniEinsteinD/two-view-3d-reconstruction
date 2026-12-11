"""NumPy port of the DTU MATLAB estimator, plus shared geometric point validation."""

from time import perf_counter

import numpy as np

from .common import angles, safe_stat, sampson, unit


def normalized(p):
    center = p.mean(axis=-2)
    d = p - center[..., None, :]
    s = np.sqrt(2) / np.maximum(
        np.linalg.norm(d, axis=-1).mean(axis=-1), np.finfo(float).eps
    )
    T = np.broadcast_to(np.eye(3), (*s.shape, 3, 3)).copy()
    T[..., 0, 0] = T[..., 1, 1] = s
    T[..., :2, 2] = -s[..., None] * center
    return d * s[..., None, None], T


def eight_point(a, b):
    x, T = normalized(a)
    y, U = normalized(b)
    u, v = x[..., 0], x[..., 1]
    p, q = y[..., 0], y[..., 1]
    A = np.stack((p * u, p * v, p, q * u, q * v, q, u, v, np.ones_like(u)), axis=-1)
    _, S, V = np.linalg.svd(A, full_matrices=A.shape[-2] == 8)
    valid = S[..., 7] > S[..., 0] * max(A.shape[-2:]) * np.finfo(float).eps
    L, D, H = np.linalg.svd(V[..., -1, :].reshape(*A.shape[:-2], 3, 3))
    D[..., -1] = 0
    F = U.swapaxes(-1, -2) @ ((L * D[..., None, :]) @ H) @ T
    F /= np.maximum(np.linalg.norm(F, axis=(-2, -1), keepdims=True), 1e-30)
    return F, valid, S[..., 0] / np.maximum(S[..., 7], 1e-30)


def triangulate(a, b, K, R, t):
    x = np.column_stack([a, np.ones(len(a))]) @ np.linalg.inv(K).T
    y = np.column_stack([b, np.ones(len(b))]) @ np.linalg.inv(K).T
    P = np.eye(3, 4)
    Q = np.column_stack([R, t])
    A = np.stack(
        (
            x[:, 0, None] * P[2] - P[0],
            x[:, 1, None] * P[2] - P[1],
            y[:, 0, None] * Q[2] - Q[0],
            y[:, 1, None] * Q[2] - Q[1],
        ),
        axis=1,
    )
    h = np.linalg.svd(A)[2][:, -1]
    return np.divide(
        h[:, :3],
        h[:, 3, None],
        out=np.full((len(a), 3), np.nan),
        where=np.abs(h[:, 3, None]) > np.finfo(float).eps,
    )


def estimate(d):
    xy = d["xy"]
    a, b = xy[:, :2], xy[:, 2:]
    n = len(a)
    K = d["K1"]
    out = dict(
        status="few_matches",
        detail="",
        F=np.full((3, 3), np.nan),
        E=np.full((3, 3), np.nan),
        R=np.full((3, 3), np.nan),
        t=np.full(3, np.nan),
        inliers=np.zeros(n, bool),
        X_est=np.empty((0, 3)),
        X_exact=np.empty((0, 3)),
        ransac_s=0.0,
        pose_s=0.0,
        tri_s=0.0,
        exact_s=0.0,
        degenerate_draws=0,
        condition8=np.nan,
    )
    if n < 8:
        return out
    start = perf_counter()
    rng = np.random.default_rng(int(d["seed"]))
    x = np.column_stack([a, np.ones(n)])
    y = np.column_stack([b, np.ones(n)])
    best = np.zeros(n, bool)
    for first in range(0, int(d["trials"]), 32):
        count = min(32, int(d["trials"]) - first)
        samples = np.array([rng.choice(n, 8, replace=False) for _ in range(count)])
        fs, valid, _ = eight_point(a[samples], b[samples])
        l2 = x @ fs.swapaxes(1, 2)
        l1 = y @ fs
        num = np.abs((y * l2).sum(2))
        den = np.sqrt((l2[:, :, :2] ** 2 + l1[:, :, :2] ** 2).sum(2))
        keep = (num <= d["threshold"] * den) & (den > 1e-15) & valid[:, None]
        out["degenerate_draws"] += int((~valid).sum())
        k = np.argmax(keep.sum(1))
        if keep[k].sum() > best.sum():
            best = keep[k].copy()
    out["status"] = (
        "fundamental_failure"
        if out["degenerate_draws"] == d["trials"]
        else "few_inliers"
    )
    if best.sum() >= 8:
        F, ok, _ = eight_point(a[best], b[best])
        if ok:
            out["F"] = F
            out["inliers"] = sampson(F, xy) <= d["threshold"]
        else:
            out["status"] = "fundamental_failure"
    out["ransac_s"] = perf_counter() - start
    ii = out["inliers"]
    if ii.sum() < 8:
        return out
    start = perf_counter()
    a, b = a[ii], b[ii]
    _, _, out["condition8"] = eight_point(a, b)
    U, S, V = np.linalg.svd(d["K2"].T @ out["F"] @ K)
    if S[:2].mean() <= np.finfo(float).eps:
        out["status"] = "essential_failure"
        return out
    U[:, 2] *= np.sign(np.linalg.det(U))
    V[2] *= np.sign(np.linalg.det(V))
    out["E"] = (U * np.array([S[:2].mean(), S[:2].mean(), 0])) @ V
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    best = 0
    for R in (U @ W @ V, U @ W.T @ V):
        for sign in (-1, 1):
            t = sign * U[:, 2]
            X = triangulate(a, b, K, R, t)
            Y = X @ R.T + t
            positive = np.count_nonzero(
                np.isfinite(X).all(1) & (X[:, 2] > 0) & (Y[:, 2] > 0)
            )
            if positive > best:
                best = positive
                out.update(R=R, t=t)
    out["pose_s"] = perf_counter() - start
    if best:
        start = perf_counter()
        out["X_est"] = triangulate(a, b, K, out["R"], out["t"])
        out["tri_s"] = perf_counter() - start
        out["status"] = "ok"
    else:
        out["status"] = "invalid_pose"
    start = perf_counter()
    out["X_exact"] = triangulate(a, b, K, d["Rref"], unit(d["tref"].reshape(3)))
    out["exact_s"] = perf_counter() - start
    return out


def validate(X, xy, K, R, t, scale, cfg):
    X = np.asarray(X).reshape(-1, 3)
    Y = X @ R.T + t
    finite = np.isfinite(X).all(1) & np.isfinite(Y).all(1)
    front = finite & (X[:, 2] > 0) & (Y[:, 2] > 0)

    def error(P, obs):
        p = P @ K.T
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.linalg.norm(p[:, :2] / p[:, 2:] - obs, axis=1)

    e1 = error(X, xy[:, :2])
    e2 = error(Y, xy[:, 2:])
    keep = (
        front
        & (e1 <= cfg["reprojection_px"] * scale)
        & (e2 <= cfg["reprojection_px"] * scale)
    )
    center2 = -R.T @ t
    angular = angles(X, X - center2)
    m = dict(
        triangulated=len(X),
        finite=int(finite.sum()),
        positive=int(front.sum()),
        rejected_nonfinite=int((~finite).sum()),
        rejected_cheirality=int((finite & ~front).sum()),
        rejected_reprojection=int((front & ~keep).sum()),
        retained=int(keep.sum()),
        retention_ratio=keep.mean() if len(X) else np.nan,
        parallax_median_deg=safe_stat(np.median, angular[keep]),
        parallax_p10_deg=safe_stat(lambda x: np.percentile(x, 10), angular[keep]),
    )
    for k, e in [
        ("view1", e1[keep]),
        ("view2", e2[keep]),
        ("combined", np.r_[e1[keep], e2[keep]]),
    ]:
        v = safe_stat(lambda z: np.sqrt(np.mean(z * z)), e)
        m[f"reprojection_{k}_px"] = v
        m[f"reprojection_{k}_full_px"] = v / scale
    return keep, m, np.column_stack([e1, e2, angular, finite, front, keep])
