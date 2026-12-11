"""DTU reference comparison. Reference poses and points are used for scoring."""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


class Reference:
    def __init__(self,cfg,scan):
        stem = Path(cfg["data_root"])/"Points"/"stl"/f"stl{scan:03d}_total"
        if stem.with_suffix(".xyzbin").exists():
            xyz = np.fromfile(stem.with_suffix(".xyzbin"),dtype="<f8").reshape(-1,3)
        elif stem.with_suffix(".ply").exists():
            from plyfile import PlyData
            vertex = PlyData.read(str(stem.with_suffix(".ply")))["vertex"]
            xyz = np.column_stack([vertex[k] for k in ("x","y","z")]).astype(float)
        else:
            raise FileNotFoundError(stem.with_suffix(".ply"))
        self.xyz = xyz[np.isfinite(xyz).all(axis=1)]
        if not len(self.xyz):
            raise ValueError(f"Empty reference: {stem}")
        self.tree = cKDTree(self.xyz)
        self.masks = {}
        self.left = None

    def project(self,P,shape,need_cells):
        h,w = shape
        ncol = (w+3)//4
        zmin = np.full(((h+3)//4)*ncol,np.inf)
        bins = np.full(len(self.xyz),-1,np.int32)
        depth = np.empty(len(self.xyz))
        cells = np.full(len(self.xyz),-1,np.int32) if need_cells else None
        scale = np.sign(np.linalg.det(P[:,:3]))/np.linalg.norm(P[2,:3])
        for i in range(0,len(self.xyz),250000):
            sl = slice(i,i+250000)
            p = self.xyz[sl] @ P[:,:3].T + P[:,3]
            with np.errstate(divide="ignore",invalid="ignore"):
                uv = p[:,:2]/p[:,2,None]
            z = p[:,2]*scale
            depth[sl] = z
            keep = (z>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
            x,y = uv[keep].astype(int).T
            bucket = (y//4)*ncol+x//4
            bins[sl][keep] = bucket
            np.minimum.at(zmin,bucket,z[keep])
            if need_cells:
                cells[sl][keep] = (y//64)*((w+63)//64)+x//64
        visible = (bins>=0)&(depth<=zmin[bins]+5)
        return np.packbits(visible),cells

    def shared_cells(self,a,b,cameras,shape):
        if self.left is None or self.left[0]!=a:
            self.masks[a],cells = self.project(cameras[a][0],shape,True)
            self.left = (a,cells)
        if b not in self.masks:
            self.masks[b],_ = self.project(cameras[b][0],shape,False)
        common = np.unpackbits(self.masks[a]&self.masks[b],count=len(self.xyz)).astype(bool)
        return np.unique(self.left[1][common])


def score_reference(ref,cells,pts,xy,shape,camera,baseline,tolerance):
    _,_,r,c = camera
    world = (baseline*pts)@r + c
    h,w = shape
    keep = (xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
    x,y = xy[keep].astype(int).T
    occupied = np.unique((y//64)*((w+63)//64)+x//64)
    covered = len(np.intersect1d(occupied,cells))
    dist = ref.tree.query(world)[0] if len(world) else np.array([])
    # Match the pilot's nearest-rank P90.
    p90 = np.sort(dist)[int(np.ceil(.9*len(dist)))-1] if len(dist) else np.nan
    metrics = dict(shared_cells=len(cells),covered_cells=covered,
                   coverage_pct=100*covered/len(cells) if len(cells) else np.nan,
                   distance_median=np.median(dist) if len(dist) else np.nan,distance_p90=p90,
                   outlier_pct=100*np.mean(dist>tolerance) if len(dist) else np.nan)
    return metrics,world,dist
