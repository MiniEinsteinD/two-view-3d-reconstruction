"""Feature extraction, descriptor matching, and learned ORB match filtering."""
from functools import lru_cache
from time import perf_counter

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@lru_cache(maxsize=160)
def describe(path, method, sigma):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    if sigma:
        image = cv2.GaussianBlur(image, (0,0), sigmaX=float(sigma))
    start = perf_counter()
    detector = cv2.SIFT_create(nfeatures=2000) if method == "SIFT" else cv2.ORB_create(nfeatures=2000)
    kp, desc = detector.detectAndCompute(image, None)
    return kp, desc, image.shape, perf_counter()-start


def candidates(left, right, method, sigma):
    k1,d1,shape,t1 = describe(left, method, 0)
    k2,d2,shape2,t2 = describe(right, method, sigma)
    if shape != shape2:
        raise ValueError("Different image sizes within a scan")
    start = perf_counter()
    rows = []
    if d1 is not None and d2 is not None and len(d2) >= 2:
        norm = cv2.NORM_L2 if method == "SIFT" else cv2.NORM_HAMMING
        for first,second in cv2.BFMatcher(norm).knnMatch(d1,d2,k=2):
            if second.distance == 0:
                continue
            a,b = k1[first.queryIdx], k2[first.trainIdx]
            delta = abs(a.angle-b.angle)
            rows.append((*a.pt,*b.pt,first.distance,first.distance/second.distance,
                         abs(np.log(b.size/a.size)), min(delta,360-delta)/180))
    return np.asarray(rows,dtype=float).reshape(-1,8), t1+t2+perf_counter()-start, shape, len(k1),len(k2)


def select(rows, model=None):
    if model is None:
        good = rows[rows[:,5] < 0.8]
        order = np.argsort(good[:,4],kind="stable")
    else:
        pool = rows[rows[:,5] < 0.95]
        scores = model.predict_proba(pool[:,4:])[:,1] if len(pool) else np.empty(0)
        good = pool[scores >= 0.5]
        order = np.argsort(-scores[scores >= 0.5], kind="stable")
    used1, used2, keep = set(), set(), []
    for i in order:
        a, b = tuple(good[i,:2]), tuple(good[i,2:4])
        if a not in used1 and b not in used2:
            used1.add(a)
            used2.add(b)
            keep.append(i)
    return good[keep,:4], len(good)


def fundamental(p1,p2):
    center = np.r_[-np.linalg.solve(p1[:,:3],p1[:,3]),1]
    x,y,z = p2 @ center
    f = np.array([[0,-z,y],[z,0,-x],[-y,x,0]]) @ p2 @ np.linalg.pinv(p1)
    return f / np.linalg.norm(f)


def residual(f,xy):
    a = np.column_stack((xy[:,:2], np.ones(len(xy))))
    b = np.column_stack((xy[:,2:4], np.ones(len(xy))))
    l2,l1 = a@f.T, b@f
    return abs((b*l2).sum(axis=1))/np.sqrt(np.maximum(1e-30,(l1[:,:2]**2+l2[:,:2]**2).sum(axis=1)))


def train_folds(scenes, cameras, training_pairs, cfg, targets):
    # Training labels describe agreement with the other scene's calibrated geometry.
    # No scan coordinates, pose, reference cloud or pair ID are input features.
    examples, fold_info = {}, []
    for scan,views in scenes.items():
        if not (set(targets)-{scan}):
            continue
        rng = np.random.default_rng(cfg["seed"]+scan)
        blocks = []
        for group in ("short","medium","long"):
            options = [r for r in training_pairs[scan] if r["separation"]==group]
            for i in rng.choice(len(options), size=min(2,len(options)), replace=False):
                row = options[i]
                a,b = row["view1"],row["view2"]
                f = fundamental(cameras[a][0],cameras[b][0])
                for sigma in cfg["blur_sigmas_px"]:
                    pool = candidates(views[a],views[b],"ORB",sigma)[0]
                    pool = pool[pool[:,5] < 0.95]
                    if len(pool):
                        blocks.append(np.column_stack((pool[:,4:],residual(f,pool)<=1.5)))
        if blocks:
            examples[scan] = np.vstack(blocks)
    models = {}
    for scan in targets:
        train = sorted(set(examples)-{scan})
        data = np.vstack([examples[s] for s in train]) if train else np.empty((0,5))
        model = None
        if len(np.unique(data[:,-1])) == 2:
            model = make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",max_iter=500))
            model.fit(data[:,:4],data[:,4])
        models[scan] = model
        fold_info.append(dict(test_scan=scan,training_scans=train,training_candidates=len(data),
                              positive_labels=int(sum(data[:,-1])),available=model is not None))
    return models,fold_info
