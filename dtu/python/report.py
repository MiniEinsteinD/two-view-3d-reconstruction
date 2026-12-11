"""Write portable result tables and headless figures."""
import csv
from collections import defaultdict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = ("SIFT","ORB","ORB_ML")


def write_rows(path,rows):
    if not rows:
        return
    with open(path,"w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows,out):
    groups = defaultdict(list)
    for row in rows:
        groups[row["scan"],row["separation"],row["sigma"],row["method"]].append(row)
    summary = []
    for (scan,group,sigma,method),part in groups.items():
        ok = [r for r in part if r["status"]=="ok"]
        available = [r for r in part if r["status"]!="ml_unavailable"]
        record = dict(scan=scan,separation=group,sigma=sigma,method=method,attempts=len(available),unavailable=len(part)-len(available),
                      successes=len(ok),success_pct=100*len(ok)/len(available) if available else np.nan)
        for key in ("valid","coverage_pct","distance_median","rmse_px","total_s","outlier_pct"):
            base = available if key in ("valid","coverage_pct","total_s") else ok
            vals = [r[key] for r in base if np.isfinite(r[key])]
            record[key+"_median"] = np.median(vals) if vals else np.nan
        summary.append(record)
    write_rows(out/"summary.csv",summary)
    fig,axes = plt.subplots(1,3,figsize=(11,4))
    for ax,(key,title) in zip(axes,[("valid","Retained 3D points"),("coverage_pct","Shared grid coverage (%)"),
                                    ("total_s","Algorithm time (s)")]):
        for method in METHODS:
            sigmas = sorted(set(r["sigma"] for r in rows))
            medians = []
            for sigma in sigmas:
                vals = [r[key] for r in rows if r["sigma"]==sigma and r["method"]==method
                        and r["status"]!="ml_unavailable" and np.isfinite(r[key])]
                medians.append(np.median(vals) if vals else np.nan)
            ax.plot(sigmas,medians,"o-",label=method)
        ax.set(title=title,xlabel="View 2 Gaussian blur σ (px)",xticks=sigmas)
        ax.grid(alpha=.2)
    axes[-1].legend(fontsize=8)
    fig.suptitle("Median across evaluated scene–pairs")
    fig.tight_layout()
    fig.savefig(out/"batch_comparison.png",dpi=170)
    plt.close(fig)


def examples(out,stem,left,right,clouds,sigma,cells):
    folder = out/"examples"
    folder.mkdir(exist_ok=True)
    img = cv2.cvtColor(cv2.imread(str(left)),cv2.COLOR_BGR2RGB)
    right_img = cv2.cvtColor(cv2.imread(str(right)),cv2.COLOR_BGR2RGB)
    if sigma:
        right_img = cv2.GaussianBlur(right_img,(0,0),float(sigma))
    fig,axes = plt.subplots(2,len(clouds),figsize=(4*len(clouds),6),squeeze=False)
    all_world = []
    for j,(method,xy,world,err,inliers,valid) in enumerate(clouds):
        a = axes[0,j]
        a.imshow(img)
        # Shade cells with reference support in both photos and no retained match.
        ncol = (img.shape[1]+63)//64
        locations = np.floor(xy[valid,:2]/64).astype(int)
        occupied = locations[:,1]*ncol+locations[:,0]
        gaps = np.setdiff1d(cells,occupied)
        tile = np.zeros(((img.shape[0]+63)//64,ncol,4))
        tile[gaps//ncol,gaps%ncol] = [0.85,0.16,0.08,0.24]
        a.imshow(tile.repeat(64,axis=0).repeat(64,axis=1)[:img.shape[0],:img.shape[1]])
        a.scatter(xy[valid,0],xy[valid,1],s=3,color="cyan")
        a.set_title(f"{method} · {sum(valid)} retained")
        a.axis("off")
        b = axes[1,j]
        b.imshow(np.concatenate([img,right_img],axis=1))
        ids = np.flatnonzero(inliers)
        for i in ids[np.linspace(0,len(ids)-1,min(30,len(ids)),dtype=int)]:
            x,y,u,v = xy[i]
            b.plot([x,u+img.shape[1]],[y,v],linewidth=.45,color="lime")
        b.axis("off")
        if len(world):
            all_world.append(world)
    fig.suptitle(stem+" | unsampled reference cells (red), retained points (cyan), inlier matches")
    fig.tight_layout()
    fig.savefig(folder/(stem+"_matches.png"),dpi=140)
    plt.close(fig)
    if all_world:
        bounds=np.vstack(all_world)
        mid=(bounds.min(axis=0)+bounds.max(axis=0))/2
        radius=max(np.ptp(bounds,axis=0).max()/2,1e-6)
        fig=plt.figure(figsize=(4*len(clouds),4))
        for j,(method,_,world,*_) in enumerate(clouds):
            ax=fig.add_subplot(1,len(clouds),j+1,projection="3d")
            if len(world):
                ax.scatter(*world.T,s=3)
            ax.set(xlim=mid[0]+np.array([-radius,radius]),ylim=mid[1]+np.array([-radius,radius]),
                   zlim=mid[2]+np.array([-radius,radius]),xlabel="X",ylabel="Y",zlabel="Z",title=method)
            ax.set_box_aspect((1,1,1))
        fig.tight_layout()
        fig.savefig(folder/(stem+"_clouds.png"),dpi=140)
        plt.close(fig)


def paired_comparisons(rows,out):
    pairs=defaultdict(dict)
    for row in rows:
        pairs[row["scan"],row["view1"],row["view2"],row["sigma"]][row["method"]]=row
    differences=[]
    for (scan,a,b,sigma),runs in pairs.items():
        for first,second in (("SIFT","ORB"),("ORB_ML","ORB")):
            lhs,rhs=runs[first],runs[second]
            comparable=lhs["status"]=="ok" and rhs["status"]=="ok"
            d=dict(scan=scan,view1=a,view2=b,sigma=sigma,separation=lhs["separation"],
                   comparison=first+" minus "+second,status_first=lhs["status"],status_second=rhs["status"])
            for name in ("valid","coverage_pct","distance_median","outlier_pct","rmse_px","total_s"):
                available="ml_unavailable" not in (lhs["status"],rhs["status"])
                usable=available and (comparable or name in ("valid","coverage_pct","total_s"))
                d[name+"_difference"]=lhs[name]-rhs[name] if usable else np.nan
            differences.append(d)
    write_rows(out/"paired_differences.csv",differences)
