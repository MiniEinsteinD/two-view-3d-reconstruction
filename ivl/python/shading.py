"""Orthographic rendering of the full reference mesh for static comparison panels."""

import numpy as np
import open3d as o3d

from .common import unit


def reference_render(s, size=480):
    forward = unit(np.array([-0.63, 0.71, -0.48]))
    right = unit(np.cross(forward, [0, 0, 1]))
    down = np.cross(forward, right)
    axes = np.stack([right, down])
    extent = s.diag * 1.06
    yy, xx = np.mgrid[:size, :size]
    uv = (np.column_stack([xx.ravel(), yy.ravel()]) + 0.5 - size / 2) * extent / size
    origin = s.center - forward * s.diag * 2 + uv @ axes
    rays = np.column_stack([origin, np.broadcast_to(forward, origin.shape)]).astype(
        np.float32
    )
    hit = s.scene.cast_rays(o3d.core.Tensor(rays), nthreads=s.threads)
    ok = np.isfinite(hit["t_hit"].numpy())
    norm = hit["primitive_normals"].numpy()[ok]
    light = unit(-forward - 0.6 * right - 0.8 * down)
    level = np.clip(0.62 + 0.33 * np.abs(norm @ light), 0, 1)
    rgb = np.full((len(uv), 3), 250, np.uint8)
    rgb[ok] = (level[:, None] * np.array([194, 205, 211])).astype("uint8")
    return rgb.reshape(size, size, 3), axes, extent


def projected(X, s, axes, extent, size):
    return (X - s.center) @ axes.T * size / extent + size / 2 - 0.5
