"""Run from PowerShell: python run.py pilot | batch | all-pairs."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np
from scipy.io import loadmat,savemat
from python.dataset import cameras_and_scenes,scene_pairs
from python.features import candidates,select,train_folds,fundamental,residual
from python.evaluation import Reference,score_reference
from python.report import METHODS,write_rows,examples,summarize,paired_comparisons

ROOT=Path(__file__).resolve().parent


def jobname(row,sigma,method):
    return f"scan{row['scan']:03d}_{row['view1']:03d}_{row['view2']:03d}_blur{sigma}_{method}"


def atomic_mat(path,data):
    tmp=path.with_suffix(".tmp")
    savemat(str(tmp),data,appendmat=False)
    tmp.replace(path)


def prepare(rows,scenes,cameras,models,cfg,work):
    jobs=[]
    for row in rows:
        scan,a,b=row["scan"],row["view1"],row["view2"]
        views=scenes[scan]
        for sigma in cfg["blur_sigmas_px"]:
            for family in ("SIFT","ORB"):
                methods=("SIFT",) if family=="SIFT" else ("ORB","ORB_ML")
                cached=None
                for method in methods:
                    id_=jobname(row,sigma,method)
                    jobs.append(id_)
                    path=work/"matches"/(id_+".mat")
                    if path.exists():
                        continue
                    if cached is None:
                        cached=candidates(views[a],views[b],family,sigma)
                    pool,feature_time,shape,k1,k2=cached
                    start=perf_counter()
                    unavailable=method=="ORB_ML" and models[scan] is None
                    if unavailable:
                        xy=np.empty((0,4))
                        accepted=0
                    else:
                        xy,accepted=select(pool,models[scan] if method=="ORB_ML" else None)
                    elapsed=perf_counter()-start+feature_time
                    atomic_mat(path,dict(xy=xy,K1=cameras[a][1],K2=cameras[b][1],shape=shape,
                                         feature_s=elapsed,keypoints1=k1,keypoints2=k2,
                                         accepted=accepted,ml_unavailable=int(unavailable)))
    (work/"jobs.txt").write_text("\n".join(jobs)+"\n",encoding="ascii")
    print(f"Prepared {len(jobs)} geometry jobs.",flush=True)


def run_matlab(cfg,work):
    exe=cfg["matlab_executable"]
    resolved=shutil.which(exe)
    if not resolved and os.name=="nt" and exe=="matlab":
        paths=sorted((Path(os.getenv("ProgramFiles","C:/Program Files"))/"MATLAB").glob("R*/bin/matlab.exe"))
        resolved=str(paths[-1]) if paths else None
    if not resolved:
        raise SystemExit("Set matlab_executable in config.json to the full path of matlab.exe and rerun.")
    quote=lambda p: str(p).replace("'","''")
    expression=f"addpath('{quote(ROOT/'matlab')}'); run_geometry('{quote(work)}')"
    subprocess.run([resolved,"-batch",expression],check=True)


def metric_rows(rows,scenes,cameras,cfg,work,out,mode):
    records=[]
    scalar=lambda data,key: float(data[key].item())
    seen_examples=set()
    for scan in sorted(set(r["scan"] for r in rows)):
        ref=Reference(cfg,scan)
        for row in (r for r in rows if r["scan"]==scan):
            a,b=row["view1"],row["view2"]
            cells=None
            for sigma in cfg["blur_sigmas_px"]:
                clouds=[]
                for method in METHODS:
                    id_=jobname(row,sigma,method)
                    inp=loadmat(work/"matches"/(id_+".mat"))
                    g=loadmat(work/"geometry"/(id_+".mat"))
                    xy=inp["xy"]
                    shape=tuple(inp["shape"].ravel().astype(int))
                    if cells is None:
                        cells=ref.shared_cells(a,b,cameras,shape)
                    valid=g["valid"].ravel().astype(bool)
                    inliers=g["inliers"].ravel().astype(bool)
                    pts=g["points3D"].reshape(-1,3)
                    score,world,dist=score_reference(ref,cells,pts,xy[valid,:2],shape,cameras[a],
                                                     row["baseline"],cfg["outlier_distance_scan_units"])
                    status=str(g["status"].ravel()[0]).strip()
                    if scalar(inp,"ml_unavailable"):
                        status="ml_unavailable"
                    is_ref=residual(fundamental(cameras[a][0],cameras[b][0]),xy)<=1.5
                    angle_err=direction_err=np.nan
                    if np.isfinite(g["R"]).all():
                        Rtrue=cameras[b][2]@cameras[a][2].T
                        ttrue=cameras[b][2]@(cameras[a][3]-cameras[b][3])
                        angle_err=np.degrees(np.arccos(np.clip((np.trace(g["R"]@Rtrue.T)-1)/2,-1,1)))
                        direction_err=np.degrees(np.arccos(np.clip(g["t"].ravel()@ttrue/np.linalg.norm(ttrue),-1,1)))
                    ft=scalar(inp,"feature_s")
                    gt=scalar(g,"geometry_s")
                    records.append(dict(**row,sigma=sigma,method=method,status=status,
                        keypoints1=int(scalar(inp,"keypoints1")),keypoints2=int(scalar(inp,"keypoints2")),
                        accepted=int(scalar(inp,"accepted")),unique_matches=len(xy),inliers=int(sum(inliers)),
                        inlier_pct=100*np.mean(inliers) if len(xy) else np.nan,
                        reference_agreement=int(sum(is_ref)),inliers_also_reference=int(sum(inliers&is_ref)),
                        median_sampson_px=scalar(g,"median_sampson"),positive=int(scalar(g,"positive")),
                        valid=len(pts),rmse_px=scalar(g,"rmse"),rotation_error_deg=angle_err,
                        translation_direction_error_deg=direction_err,**score,feature_s=ft,geometry_s=gt,total_s=ft+gt))
                    clouds.append((method,xy,world,dist,inliers,valid))
                    label=(scan,row["separation"],sigma)
                    if label not in seen_examples or (a,b)==(1,2):
                        (out/"examples").mkdir(exist_ok=True)
                        atomic_mat(out/"examples"/(id_+".mat"),dict(
                            world_xyz=world,points_camera1_unit_baseline=pts,pixels_view1=xy[valid,:2],
                            distance_to_reference=dist,F=g["F"],R=g["R"],t=g["t"]))
                label=(scan,row["separation"],sigma)
                if label not in seen_examples or (a,b)==(1,2):
                    seen_examples.add(label)
                    paths=scenes[scan]
                    examples(out,jobname(row,sigma,"").rstrip("_"),paths[a],paths[b],clouds,sigma,cells)
        print(f"Evaluated scan{scan}.",flush=True)
    return records


def run(mode):
    cfg=json.loads((ROOT/"config.json").read_text())
    cv2.setNumThreads(1)
    if not cfg["blur_sigmas_px"] or any(s<0 for s in cfg["blur_sigmas_px"]) or len(set(cfg["blur_sigmas_px"]))!=len(cfg["blur_sigmas_px"]):
        raise ValueError("Choose distinct nonnegative blur levels.")
    scenes,cameras=cameras_and_scenes(cfg)
    all_pairs={s:scene_pairs(s,v,cameras,cfg,"all-pairs") for s,v in scenes.items()}
    rows=[r for s,v in scenes.items() for r in scene_pairs(s,v,cameras,cfg,mode)]
    if not rows:
        raise SystemExit("Pilot requires scan1 and views 001 and 002. Use batch for other DTU scenes.")
    # A changed dataset, code or parameter set gets a separate work directory.
    h=hashlib.sha256()
    for p in [ROOT/"config.json",ROOT/"run.py",*sorted((ROOT/"python").glob("*.py")),*sorted((ROOT/"matlab").glob("*.m"))]:
        h.update(p.read_bytes())
    for s,views in scenes.items():
        for p in views.values():
            st=p.stat()
            h.update(str((s,p.name,st.st_size,st.st_mtime_ns)).encode())
    for cam in cameras.values():
        h.update(cam[0].tobytes())
    packages={k:version(k) for k in ("numpy","scipy","scikit-learn","matplotlib")}
    packages["opencv"]=cv2.__version__
    h.update(str(packages).encode())
    work=ROOT/"work"/f"{mode}_{h.hexdigest()[:12]}"
    out=work/"report"
    for folder in (work/"matches",work/"geometry",out):
        folder.mkdir(parents=True,exist_ok=True)
    targets=sorted(set(r["scan"] for r in rows))
    print(f"{mode}: {len(rows)} scene-pairs, {len(rows)*len(cfg['blur_sigmas_px'])*len(METHODS)} attempts. Cache: {work}",flush=True)
    folds=work/"folds.json"
    if not folds.exists() or not (work/"jobs.txt").exists():
        models,info=train_folds(scenes,cameras,all_pairs,cfg,targets)
        prepare(rows,scenes,cameras,models,cfg,work)
        folds.write_text(json.dumps(info,indent=2))
    run_matlab(cfg,work)
    records=metric_rows(rows,scenes,cameras,cfg,work,out,mode)
    write_rows(out/"per_run.csv",records)
    write_rows(out/"pairs.csv",rows)
    summarize(records,out)
    paired_comparisons(records,out)
    pilot=[r for r in records if (r["scan"],r["view1"],r["view2"],r["sigma"])==(1,1,2,0)]
    write_rows(out/"pilot_check.csv",pilot)
    for r in pilot:
        if r["method"] in ("SIFT","ORB"):
            print(f"Pilot {r['method']}: {r['unique_matches']} unique, {r['inliers']} inliers, {r['valid']} retained, {r['rmse_px']:.3f} px")
    if pilot:
        manual = {"SIFT":(474,444,444,.816,119,320,10.25),"ORB":(484,458,296,1.357,40,320,6.09)}
        checks=[]
        for r in pilot:
            if r["method"] in manual:
                for name,expected in zip(("unique_matches","inliers","valid","rmse_px","covered_cells","shared_cells","distance_median"),manual[r["method"]]):
                    checks.append(dict(method=r["method"],metric=name,manual_pilot=expected,
                                       batch_value=r[name],difference=r[name]-expected))
        write_rows(out/"pilot_vs_manual.csv",checks)
    (out/"protocol.json").write_text(json.dumps(dict(config=cfg,mode=mode,scenes={s:sorted(v) for s,v in scenes.items()},
                                    sha=h.hexdigest(),python=sys.version,platform=platform.platform(),packages=packages,
                                    learning_folds=json.loads(folds.read_text())),indent=2))
    shutil.copy2(ROOT/"README.md",out/"methods.md")
    destination=ROOT/"results"/f"{mode}_results.zip"
    destination.parent.mkdir(exist_ok=True)
    temp=destination.with_suffix(".tmp")
    with ZipFile(temp,"w",ZIP_DEFLATED) as z:
        for path in sorted(out.rglob("*")):
            if path.is_file():
                z.write(path,path.relative_to(out))
    temp.replace(destination)
    print(f"Results saved to: {destination}", flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["pilot","batch","all-pairs"])
    run(parser.parse_args().mode)
