"""Static, fixed-frame figures. All selections and subsampling are deterministic."""

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import cKDTree

from .common import load_npz, slug
from .design import variants
from .features import read_variant
from .surface import image_read

PALETTE = {
    "SIFT": "#9a3450",
    "ORB": "#14756f",
    "ORB+ML": "#784dae",
    "ORB_095": "#ac761e",
}


def setup():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.labelcolor": "#151515",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
        }
    )


def save(fig, path, cfg, vector=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=cfg["plot_dpi"], bbox_inches="tight", pad_inches=0.12)
    if vector:
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def rgb(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def picture(ax, im, title):
    ax.imshow(rgb(im))
    ax.set_title(title)
    ax.axis("off")


def mesh_panel(ax, s):
    rng = np.random.default_rng(91)
    # Surface samples provide a spatially continuous reference for multi-million-face OBJs.
    q = s.samples[:: max(1, len(s.samples) // 4600)]
    ax.scatter(*q.T, s=0.35, c="#91a4b1", alpha=0.16, depthshade=False, rasterized=True)
    idx = rng.choice(len(s.f), min(6500, len(s.f)), replace=False)
    layer = Poly3DCollection(
        s.v[s.f[idx]],
        facecolors="#8a9cab",
        edgecolors="none",
        alpha=0.10,
        rasterized=True,
    )
    ax.add_collection3d(layer)
    half = max(np.ptp(s.v, axis=0)) * 0.55
    for setlim, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), s.center):
        setlim(c - half, c + half)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(22, -62)
    ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
    ax.tick_params(labelsize=7, pad=0)


def sampled(x, n, seed=42):
    rng = np.random.default_rng(seed)
    return x[rng.choice(len(x), min(n, len(x)), replace=False)] if len(x) else x


def match_panel(ax, im1, im2, rows, title, color):
    picture(ax, np.concatenate([im1, im2], axis=1), title)
    xy = sampled(rows, 23)
    if len(xy):
        a = xy[:, :2]
        b = xy[:, 2:4] + [im1.shape[1], 0]
        ax.add_collection(
            LineCollection(np.stack((a, b), axis=1), colors=color, linewidths=0.7)
        )
        ax.scatter(*a.T, c=color, s=4)
        ax.scatter(*b.T, c=color, s=4)


def line_segment(line, w, h):
    a, b, c = line
    pts = []
    for x in (0, w - 1):
        if abs(b) > 1e-15:
            y = -(a * x + c) / b
            if 0 <= y < h:
                pts.append((x, y))
    for y in (0, h - 1):
        if abs(a) > 1e-15:
            x = -(b * y + c) / a
            if 0 <= x < w:
                pts.append((x, y))
    return np.array(pts[:2])


def dataset_figures(out, scenes, manifest, cfg):
    setup()
    names = list(scenes)
    fig, axs = plt.subplots(
        1, len(names), figsize=(3.4 * len(names), 2.6), squeeze=False
    )
    for ax, name in zip(axs.flat, names):
        v = scenes[name]["fs"].views
        picture(ax, image_read(v[min(v)].path), name)
    save(fig, out / "dataset_overview/objects.png", cfg)
    for name in cfg["representatives"]:
        if name not in scenes:
            continue
        rows = manifest[manifest.object == name]
        base = scenes[name]["fs"].views
        if rows.empty:
            continue
        fig, axs = plt.subplots(1, 3, figsize=(12, 3), squeeze=False)
        for ax, (g, group) in zip(axs.flat, rows.groupby("group", sort=False)):
            row = group.iloc[0]
            picture(
                ax,
                image_read(base[int(row.view2)].path),
                f"{g.capitalize()} · view {row.view2}",
            )
        save(fig, out / "dataset_overview" / (slug(name) + "_viewpoints.png"), cfg)
        fig, axs = plt.subplots(2, 3, figsize=(12, 5.6))
        for ax, (c, source, scale, sigma, masked) in zip(
            axs.flat, [v for v in variants(cfg) if v[0] != "unmasked"]
        ):
            group = (
                rows[rows[source + "_availability"] == "available"]
                if source + "_availability" in rows
                else rows.iloc[:0]
            )
            if group.empty:
                ax.axis("off")
                ax.set_title(c + " unavailable")
                continue
            r = group.iloc[0]
            v2 = scenes[name][source].views[int(r.view2)]
            if "mb" in source:
                chosen = next(
                    (
                        scenes[name][source].views[int(r.view2)]
                        for r in group.itertuples()
                        if scenes[name][source].views[int(r.view2)].mb
                    ),
                    None,
                )
                if chosen:
                    v2 = chosen
            picture(
                ax,
                read_variant(v2.path, scale, sigma),
                f"{c} · view {v2.id}" + (" · MB on" if v2.mb else ""),
            )
        save(fig, out / "dataset_overview" / (slug(name) + "_conditions.png"), cfg)


def cameras(out, name, s, sc, manifest, cfg):
    base = sc["fs"].views
    rows = manifest[manifest.object == name]
    fig = plt.figure(figsize=(7, 5.5))
    ax = fig.add_subplot(projection="3d")
    allC = np.stack([v.C for v in base.values()])
    ax.scatter(*allC.T, s=7, c="#8e999f", label="Camera centres")
    ax.scatter(
        *s.samples[:: max(1, len(s.samples) // 3000)].T, s=0.5, c="#768b94", alpha=0.32
    )
    for g, color in zip(
        ("small", "moderate", "large"), ("#17867b", "#b68316", "#934162")
    ):
        for n, r in enumerate(rows[rows.group == g].itertuples()):
            a, b = base[int(r.view1)], base[int(r.view2)]
            ax.plot(*np.stack([a.C, b.C]).T, c=color, lw=2, label=g if n == 0 else None)
    ax.set_box_aspect(np.maximum(np.ptp(np.vstack([allC, s.samples]), axis=0), 0.001))
    ax.set(
        xlabel="X (m)",
        ylabel="Y (m)",
        zlabel="Z (m)",
        title=name + " · selected camera pairs",
    )
    ax.legend(fontsize=8)
    save(fig, out / "dataset_overview" / (slug(name) + "_cameras.png"), cfg)


def examples(out, name, s, sc, df, cfg):
    # Primary clean pairs determined before results; additional empirical examples labelled separately.
    clean = df[(df.condition == "clean") & (df.object == name)]
    selected = []
    if name in cfg["representatives"]:
        for g in cfg["angle_bins"]:
            rr = clean[(clean.group == g) & (clean["rank"] == 1)]
            if len(rr):
                selected.append(("predetermined_" + g, rr.iloc[0]["case"]))
        metric = "coverage_0.01"
        usable = clean.groupby("case")[metric].mean().dropna()
        if len(usable):
            selected.extend(
                [
                    ("highest_mean_coverage", usable.idxmax()),
                    ("lowest_mean_coverage", usable.idxmin()),
                ]
            )
    from .shading import projected, reference_render

    background, axes_uv, extent = reference_render(s)
    fig, ax = plt.subplots(figsize=(5, 4.4), layout="constrained")
    ax.imshow(background)
    ax.set_title(name + " · reference OBJ")
    ax.axis("off")
    save(fig, out / "dataset_overview" / (slug(name) + "_reference.png"), cfg)
    indices = []
    for typ, cid in selected:
        group = clean[clean["case"] == cid]
        if not len(group):
            continue
        prefix = slug(name) + "_" + typ
        rows = [
            r
            for r in group.to_dict("records")
            if (out / "geometry" / (r["job"] + ".npz")).exists()
        ]
        if not rows:
            continue
        r = rows[0]
        a, b = [sc["fs"].views[int(r[k])] for k in ("view1", "view2")]
        im1, im2 = image_read(a.path), image_read(b.path)
        folder = out / "cache/cases" / cid
        ref = load_npz(folder / "reference.npz")
        key = typ.startswith("predetermined")
        fig = plt.figure(figsize=(12, 8.6), layout="constrained")
        axes = fig.subplots(
            2, len(rows), subplot_kw={"projection": "3d"}, squeeze=False
        )
        norm = Normalize(0, 2)
        artist = None
        for j, r in enumerate(rows):
            g = load_npz(out / "geometry" / (r["job"] + ".npz"))
            method = r["method"]
            for k, tag in enumerate(("est", "exact")):
                ax = axes[k, j]
                mesh_panel(ax, s)
                ax.set_xlabel("")
                ax.set_ylabel("")
                ax.set_zlabel("")
                X = g[tag + "_world"][g[tag + "_valid"]]
                artist = ax.scatter(
                    *X.T,
                    c=g[tag + "_distance"] * 100 / s.diag,
                    s=7,
                    cmap="magma",
                    norm=norm,
                    depthshade=False,
                )
                ax.set_title(
                    method
                    + " · "
                    + ("estimated" if k == 0 else "exact")
                    + f" · {len(X)} pts"
                )
            if not key:
                continue
            fdir = out / "feature_matching"
            raw = load_npz(folder / (("SIFT" if method == "SIFT" else "ORB") + ".npz"))
            sel = load_npz(folder / (slug(method) + "_select.npz"))
            xy = g["xy"]
            ii = g["inliers"]
            fig2, ax = plt.subplots(3, 2, figsize=(12, 8.5), layout="constrained")
            for h, (img, kp) in enumerate([(im1, raw["kp1"]), (im2, raw["kp2"])]):
                picture(ax[0, h], img, "View " + str(h + 1) + " · keypoints")
                pts = sampled(kp, 140)
                ax[0, h].scatter(
                    *pts[:, :2].T,
                    facecolors="none",
                    edgecolors="#f6d974",
                    s=16,
                    lw=0.65,
                )
            color = PALETTE[method]
            match_panel(
                ax[1, 0],
                im1,
                im2,
                raw["rows"][sel["pool"]],
                "Ratio-gated candidates",
                color,
            )
            match_panel(ax[1, 1], im1, im2, xy, "Accepted unique matches", color)
            match_panel(ax[2, 0], im1, im2, xy[ii], "RANSAC inliers", color)
            match_panel(ax[2, 1], im1, im2, xy[~ii], "RANSAC rejections", "#cb693f")
            save(fig2, fdir / (prefix + "_" + slug(method) + ".png"), cfg)
            if g["inliers"].any():
                xy0 = xy[ii][0]
                fig2, ax = plt.subplots(1, 3, figsize=(13, 3.1), layout="constrained")
                picture(ax[0], im1, "Selected point, view 1")
                ax[0].scatter(*xy0[:2], s=52, facecolor="none", edgecolor="yellow")
                picture(ax[1], im2, "Predicted lines, view 2")
                for F, title, col in [
                    (g["F"], "Estimated", "#ffbc4a"),
                    (g["Fref"], "Reference", "#36efd9"),
                ]:
                    seg = line_segment(
                        F @ np.r_[xy0[:2], 1], im2.shape[1], im2.shape[0]
                    )
                    if len(seg) == 2:
                        ax[1].plot(*seg.T, color=col, lw=1.25, label=title)
                ax[1].scatter(*xy0[2:4], s=30, facecolor="none", edgecolor="white")
                ax[1].legend(fontsize=7)
                for data, title, col in [
                    (g["est_sampson"], "Estimated", color),
                    (g["ref_sampson"], "Reference", "#444b52"),
                ]:
                    d = np.sort(data[np.isfinite(data)])
                    ax[2].step(
                        d,
                        np.arange(1, len(d) + 1) / max(1, len(d)),
                        label=title,
                        color=col,
                    )
                ax[2].set(
                    xlabel="Square-root Sampson residual (px)",
                    ylabel="Cumulative fraction",
                    title="Consensus residuals",
                )
                ax[2].legend()
                save(
                    fig2,
                    out
                    / "reference_overlays"
                    / (prefix + "_" + slug(method) + "_epipolar.png"),
                    cfg,
                )
        fig.supxlabel(
            "World coordinates in metres · same view and limits in every panel",
            fontsize=10,
        )
        if artist is not None:
            fig.colorbar(
                artist,
                ax=axes.ravel().tolist(),
                shrink=0.65,
                label="Point-to-surface distance (% of diagonal)",
                extend="max",
            )
        path = out / "figures" / (prefix + "_clouds.png")
        save(fig, path, cfg)
        indices.append(
            dict(object=name, case=cid, selection=typ, path=str(path.relative_to(out)))
        )
        if not key:
            continue
        fig, axs = plt.subplots(
            2,
            len(rows),
            figsize=(3.4 * len(rows), 6),
            squeeze=False,
            layout="constrained",
        )
        for col, r in enumerate(rows):
            geo = load_npz(out / "geometry" / (r["job"] + ".npz"))
            for jj, tag in enumerate(("est", "exact")):
                ax = axs[jj, col]
                ax.imshow(background, alpha=0.62)
                valid = geo[tag + "_valid"]
                world = geo[tag + "_world"][valid]
                uv = projected(world, s, axes_uv, extent, len(background))
                if len(world):
                    observed = geo["xy"][geo["inliers"]][valid, :2].round().astype(int)
                    color = (
                        im1[
                            np.clip(observed[:, 1], 0, im1.shape[0] - 1),
                            np.clip(observed[:, 0], 0, im1.shape[1] - 1),
                            ::-1,
                        ]
                        / 255
                    )
                    ax.scatter(
                        *uv.T,
                        c=color,
                        s=9,
                        edgecolors=PALETTE[r["method"]],
                        linewidths=0.35,
                    )
                ax.set(
                    xlim=(0, len(background)),
                    ylim=(len(background), 0),
                    title=r["method"]
                    + " · "
                    + ("estimated" if tag == "est" else "exact"),
                )
                ax.axis("off")
        save(fig, out / "figures" / (prefix + "_rgb_surface.png"), cfg)
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
        picture(axs[0], im1, f"View {a.id}")
        picture(axs[1], im2, f"View {b.id}")
        save(fig, out / "feature_matching" / (prefix + "_original.png"), cfg)
        mask = image_read(out / rows[0]["mask1"], cv2.IMREAD_GRAYSCALE)
        maskpanel = im1.copy()
        maskpanel[mask == 0] //= 4
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
        picture(axs[0], im1, "Full image")
        picture(axs[1], maskpanel, "Object region retained")
        save(fig, out / "reference_overlays" / (prefix + "_background.png"), cfg)
        shared = s.samples[ref["shared"]]
        fig = plt.figure(figsize=(12, 3.8), layout="constrained")
        for j, r in enumerate(rows):
            ax = fig.add_subplot(1, len(rows), j + 1, projection="3d")
            mesh_panel(ax, s)
            g = load_npz(out / "geometry" / (r["job"] + ".npz"))
            X = g["est_world"][g["est_valid"]]
            pts = shared[:: max(1, len(shared) // 2400)]
            near = (
                cKDTree(X).query(pts)[0] <= s.diag * 0.01
                if len(X) and len(pts)
                else np.zeros(len(pts), bool)
            )
            ax.scatter(*pts[~near].T, c="#bfc6ca", s=1, alpha=0.45)
            ax.scatter(*pts[near].T, c=PALETTE[r["method"]], s=5)
            ax.set_title(r["method"] + " · within 1%")
        save(fig, out / "coverage" / (prefix + "_shared_surface.png"), cfg)
        fig = plt.figure(figsize=(7, 5))
        ax = fig.add_subplot(projection="3d")
        ax.scatter(*s.samples[:: max(1, len(s.samples) // 2500)].T, s=0.5, c="#b8c2c7")
        ax.scatter(*np.stack([a.C, b.C]).T, c="#242830", s=24)
        point = shared[len(shared) // 2] if len(shared) else s.center
        for v in (a, b):
            ax.plot(*np.stack([v.C, point]).T, color="#137f79")
            ax.text(*v.C, " " + str(v.id))
        ax.plot(*np.stack([a.C, b.C]).T, c="#9a3450")
        ax.set(
            xlabel="X (m)",
            ylabel="Y (m)",
            zlabel="Z (m)",
            title="Reference rays to a jointly visible surface point",
        )
        ax.set_box_aspect(
            np.maximum(np.ptp(np.vstack([a.C, b.C, s.samples]), axis=0), 0.001)
        )
        save(fig, out / "pose_diagnostics" / (prefix + "_triangulation.png"), cfg)
    return indices
