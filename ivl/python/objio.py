"""Load reference OBJ geometry using vertex positions and face indices.

Texture and material references are excluded because the evaluation
depends only on the reference surface geometry.
"""

from array import array

import mapbox_earcut
import numpy as np


def load_obj(path):
    verts = array("f")
    tris = array("I")
    polygons = []
    with path.open("rb") as file:
        for line in file:
            if line.startswith(b"v "):
                verts.extend(map(float, line.split()[1:4]))
            elif line.startswith(b"f "):
                ids = [
                    int(t.split(b"/", 1)[0]) for t in line.split(b"#", 1)[0].split()[1:]
                ]
                ids = [i - 1 if i > 0 else len(verts) // 3 + i for i in ids]
                if len(ids) == 3:
                    tris.extend(ids)
                elif len(ids) == 4:
                    # Deterministic OBJ quad tessellation along the 0--2 diagonal.
                    tris.extend((ids[0], ids[1], ids[2], ids[0], ids[2], ids[3]))
                elif len(ids) > 4:
                    polygons.append(ids)
                else:
                    raise ValueError(f"Invalid face in {path}")
    v = np.frombuffer(verts, dtype=np.float32).reshape(-1, 3)
    for ids in polygons:
        poly = v[ids].astype(float)
        _, _, axes = np.linalg.svd(poly - poly.mean(0), full_matrices=False)
        xy = np.ascontiguousarray((poly - poly.mean(0)) @ axes[:2].T)
        indices = mapbox_earcut.triangulate_float64(xy, np.array([len(ids)], np.uint32))
        if len(indices) == 0 and np.ptp(xy, axis=0).prod() > 1e-12:
            raise ValueError(f"Invalid polygon in {path}")
        tris.extend(ids[i] for i in indices)
    f = np.frombuffer(tris, dtype=np.uint32).reshape(-1, 3)
    if not len(f) or f.max() >= len(v) or not np.isfinite(v).all():
        raise ValueError(f"Invalid OBJ geometry {path}")
    return v, f
