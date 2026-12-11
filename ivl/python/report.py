"""Paired descriptive analysis of the measured run table."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import slug
from .plots import PALETTE, save, setup
from .prepare import METHODS, table

METRICS = {
    "retained": "Retained points",
    "coverage_0.01": "Shared surface within 1% (%)",
    "shared_grid_pct": "Shared image grid sampled (%)",
    "surface_median_pct_diagonal": "Median 3-D distance (% diagonal)",
    "surface_p90_pct_diagonal": "P90 3-D distance (% diagonal)",
    "surface_p95_pct_diagonal": "P95 3-D distance (% diagonal)",
    "rotation_error_deg": "Rotation error (deg)",
    "translation_direction_error_deg": "Translation direction error (deg)",
    "reprojection_combined_full_px": "Reprojection RMSE (full-res px)",
    "core_s": "Core reconstruction time (s)",
}
ALL_ATTEMPT = {"retained", "core_s"}


def summarize(df, keys):
    result = []
    for ids, g in df.groupby(keys, sort=False, dropna=False):
        ids = ids if isinstance(ids, tuple) else (ids,)
        rec = dict(zip(keys, ids))
        rec.update(
            attempts=len(g),
            successful=int(g.success.sum()),
            success_pct=100 * g.success.sum() / len(g),
            quality_eligible=int((g.success & g.evaluation_status.eq("ok")).sum()),
        )
        for col in METRICS:
            a = g if col in ALL_ATTEMPT else g[g.success & g.evaluation_status.eq("ok")]
            v = a[col].dropna()
            rec[col + "_n"] = len(v)
            rec.update(
                {
                    col + "_" + lab: v.quantile(q)
                    for lab, q in [("median", 0.5), ("q1", 0.25), ("q3", 0.75)]
                }
            )
        result.append(rec)
    return result


def pair_tables(allruns, out):
    result = []
    units = []
    condition = []
    for (proto, cond), g in allruns.groupby(["protocol", "condition"]):
        for first, second in [
            ("ORB+ML", "ORB"),
            ("ORB+ML", "ORB_095"),
            ("ORB_095", "ORB"),
            ("SIFT", "ORB"),
            ("ORB+ML", "SIFT"),
        ]:
            a = g[g.method == first].set_index(["object", "pair"])
            b = g[g.method == second].set_index(["object", "pair"])
            same = a.index.intersection(b.index)
            a = a.loc[same]
            b = b.loc[same]
            mask = (
                a.success
                & b.success
                & a.evaluation_status.eq("ok")
                & b.evaluation_status.eq("ok")
            )
            for metric in ["success", *METRICS]:
                ok = a[metric].notna() & b[metric].notna()
                if metric not in ("success", "core_s"):
                    ok &= mask
                diff = a.loc[ok, metric].astype(float) - b.loc[ok, metric].astype(float)
                inc = int((diff > 0).sum())
                dec = int((diff < 0).sum())
                better_high = metric in (
                    "success",
                    "retained",
                    "coverage_0.01",
                    "shared_grid_pct",
                )
                result.append(
                    dict(
                        protocol=proto,
                        condition=cond,
                        first=first,
                        second=second,
                        metric=metric,
                        matched_cases=len(same),
                        common_success=int(mask.sum()),
                        defined_pairs=len(diff),
                        median_difference=diff.median(),
                        q1=diff.quantile(0.25),
                        q3=diff.quantile(0.75),
                        improved=inc if better_high else dec,
                        worsened=dec if better_high else inc,
                        tied=int((diff == 0).sum()),
                    )
                )
                units.extend(
                    dict(
                        protocol=proto,
                        condition=cond,
                        object=k[0],
                        pair=k[1],
                        first=first,
                        second=second,
                        metric=metric,
                        delta_first_minus_second=v,
                    )
                    for k, v in diff.items()
                )
    for method, g in allruns.groupby("method"):
        clean = g[g.condition == "clean"].set_index(["object", "pair"])
        for c, v in g[g.condition != "clean"].groupby("condition"):
            v = v.set_index(["object", "pair"])
            idx = v.index.intersection(clean.index)
            a = v.loc[idx]
            b = clean.loc[idx]
            for metric in ("success", *METRICS):
                ok = a[metric].notna() & b[metric].notna()
                if metric not in ("success", "core_s"):
                    ok &= (
                        a.success
                        & b.success
                        & a.evaluation_status.eq("ok")
                        & b.evaluation_status.eq("ok")
                    )
                d = a.loc[ok, metric].astype(float) - b.loc[ok, metric].astype(float)
                condition.append(
                    dict(
                        method=method,
                        condition=c,
                        baseline="clean",
                        metric=metric,
                        paired_cases=len(idx),
                        defined_pairs=len(d),
                        median_delta=d.median(),
                        mean_delta=d.mean(),
                        q1=d.quantile(0.25),
                        q3=d.quantile(0.75),
                        increased=int((d > 0).sum()),
                        decreased=int((d < 0).sum()),
                    )
                )
    table(out / "tables/paired_summary.csv", result)
    table(out / "tables/paired_differences.csv", units)
    table(out / "tables/condition_vs_clean.csv", condition)
    return pd.DataFrame(result)


def grouped_chart(data, category, value, title, path, cfg, percent=False):
    fig, ax = plt.subplots(
        figsize=(max(6.2, 0.95 * data[category].nunique() + 2), 3.8),
        layout="constrained",
    )
    cats = list(data[category].drop_duplicates())
    methods = [m for m in METHODS if m in set(data.method)]
    width = 0.78 / max(1, len(methods))
    x = np.arange(len(cats))
    for i, m in enumerate(methods):
        g = data[data.method.eq(m)].set_index(category).reindex(cats)
        ax.bar(
            x + (i - (len(methods) - 1) / 2) * width,
            g[value],
            width=0.95 * width,
            color=PALETTE[m],
            label=m,
        )
    ax.set_xticks(x, cats, rotation=20 if len(cats) > 4 else 0, ha="center")
    ax.set_ylabel(title)
    ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    ax.grid(axis="y", alpha=0.14)
    if percent:
        ax.set_ylim(0, 105)
    save(fig, path, cfg, True)


def produce(out, allrows, diagnostics, indices, cfg):
    setup()
    df = pd.DataFrame(allrows)
    if df.empty:
        raise ValueError(
            "No attempted reconstructions. Inspect pair_selection/shortfalls.csv and condition_manifest.csv."
        )
    for k in METRICS:
        if k not in df:
            df[k] = np.nan
    df["success"] = df.success.fillna(False).astype(bool)
    main = df[df.role == "main"].copy()
    ab = df[df.role == "ablation"]
    t = out / "tables"
    table(t / "per_run.csv", main.to_dict("records"))
    table(t / "ml_ablation.csv", ab.to_dict("records"))
    table(t / "pose_diagnostic.csv", diagnostics)
    diag = pd.DataFrame(diagnostics)
    tables = {}
    for label, keys in [
        ("method", ["protocol", "method"]),
        ("object", ["protocol", "object", "method"]),
        ("condition", ["protocol", "condition", "method"]),
        ("viewpoint", ["protocol", "condition", "group", "method"]),
    ]:
        s = summarize(main, keys)
        table(t / f"per_{label}_summary.csv", s)
        tables[label] = pd.DataFrame(s)
    table(
        t / "object_condition_viewpoint.csv",
        summarize(main, ["protocol", "object", "condition", "group", "method"]),
    )
    failures = (
        df.groupby(
            ["role", "protocol", "condition", "method", "status", "evaluation_status"]
        )
        .size()
        .rename("count")
        .reset_index()
    )
    table(t / "failure_summary.csv", failures.to_dict("records"))
    stages = [
        "extract_s",
        "match_s",
        "inference_s",
        "selection_s",
        "ransac_s",
        "pose_s",
        "tri_s",
        "validation_s",
        "core_s",
        "evaluation_s",
        "exact_s",
    ]
    for k in stages:
        if k not in df:
            df[k] = np.nan
    table(
        out / "runtime/per_stage.csv",
        df[["job", "role", "protocol", "method", *stages]].to_dict("records"),
    )
    pairs = pair_tables(df, out)
    primary = main[main.protocol == "object_focused"]
    summary = tables["method"]
    summary = summary[summary.protocol == "object_focused"].copy()
    summary["category"] = "Object-focused"
    grouped_chart(
        summary,
        "category",
        "success_pct",
        "Successful reconstructions (%)",
        out / "figures/success_by_method.png",
        cfg,
        True,
    )
    for lab, col in [
        ("object", "object"),
        ("condition", "condition"),
        ("viewpoint", "group"),
    ]:
        s = tables[lab]
        s = s[s.protocol == "object_focused"]
        if lab == "viewpoint":
            s = s[s.condition == "clean"]
        grouped_chart(
            s,
            col,
            "success_pct",
            (
                "Clean images · success by viewpoint (%)"
                if lab == "viewpoint"
                else f"Success by {lab} (%)"
            ),
            out / "figures" / f"success_by_{lab}.png",
            cfg,
            True,
        )
    for k, title in METRICS.items():
        s = tables["condition"]
        s = s[s.protocol == "object_focused"]
        grouped_chart(
            s,
            "condition",
            k + "_median",
            title,
            out / "figures" / (slug(k) + ".png"),
            cfg,
        )
    sensitivity = []
    for m, g in primary[primary.success & primary.evaluation_status.eq("ok")].groupby(
        "method"
    ):
        for frac in cfg["coverage_fraction"]:
            col = f"coverage_{frac:g}"
            if col in g:
                sensitivity.append(
                    dict(
                        method=m,
                        tolerance=f"{100 * frac:g}%",
                        coverage=g[col].median(),
                        runs=g[col].notna().sum(),
                    )
                )
    table(
        t / "coverage_sensitivity.csv",
        sensitivity,
        ["method", "tolerance", "coverage", "runs"],
    )
    if sensitivity:
        grouped_chart(
            pd.DataFrame(sensitivity),
            "tolerance",
            "coverage",
            "Visible surface covered (%)",
            out / "coverage/tolerance_sensitivity.png",
            cfg,
        )
    comp = pd.DataFrame(summarize(df[df.protocol == "object_focused"], ["method"]))
    comp = comp[comp.method.str.startswith("ORB")].copy()
    comp["category"] = "Paired design"
    grouped_chart(
        comp,
        "category",
        "success_pct",
        "ORB acceptance rules · success (%)",
        out / "figures/orb_ablation.png",
        cfg,
        True,
    )
    comp = main[main.condition.isin(["clean", "unmasked"])]
    if len(comp):
        grouped_chart(
            pd.DataFrame(summarize(comp, ["condition", "method"])),
            "condition",
            "coverage_0.01_median",
            "Clean images · shared surface coverage (%)",
            out / "figures/mask_control.png",
            cfg,
        )
    ff = (
        primary[primary.status != "ok"]
        .groupby(["status", "method"])
        .size()
        .rename("count")
        .reset_index()
    )
    if ff.empty:
        ff = pd.DataFrame(
            [
                dict(status="No failures", method=m, count=0)
                for m in primary.method.unique()
            ]
        )
    grouped_chart(
        ff,
        "status",
        "count",
        "Observed failure counts",
        out / "figures/failure_stages.png",
        cfg,
    )
    eligible = primary[primary.success & primary.evaluation_status.eq("ok")]
    relationships = []
    comparisons = [
        ("rotation_error_deg", "surface_median_pct_diagonal"),
        ("translation_direction_error_deg", "surface_median_pct_diagonal"),
        ("ransac_inliers", "coverage_0.01"),
        ("reprojection_combined_full_px", "surface_median_pct_diagonal"),
        ("parallax_median_deg", "surface_median_pct_diagonal"),
        ("match_cells1", "coverage_0.01"),
        ("unique", "surface_median_pct_diagonal"),
        ("overlap_smaller_pct", "inlier_reference_precision"),
    ]
    labels = {
        **METRICS,
        "ransac_inliers": "RANSAC inliers",
        "parallax_median_deg": "Median point parallax (deg)",
        "match_cells1": "Occupied correspondence cells",
        "unique": "Unique correspondences",
        "overlap_smaller_pct": "Shared fraction of smaller visible set (%)",
        "inlier_reference_precision": "Reference-consistent inlier fraction",
    }
    for x, y in comparisons:
        fig, ax = plt.subplots(figsize=(6.3, 4.1), layout="constrained")
        for m, g in eligible.groupby("method"):
            if x not in g or y not in g:
                continue
            h = g[[x, y]].dropna()
            rho = (
                h[x].corr(h[y], method="spearman") if min(h.nunique()) >= 2 else np.nan
            )
            relationships.append(dict(method=m, x=x, y=y, n=len(h), spearman=rho))
            ax.scatter(h[x], h[y], s=15, alpha=0.46, color=PALETTE[m], label=m)
        ax.set(xlabel=labels[x], ylabel=labels[y])
        ax.set_title("Successful object-focused runs")
        if ax.has_data():
            ax.legend(frameon=False, fontsize=8)
        else:
            ax.text(
                0.5,
                0.5,
                "No eligible observations",
                ha="center",
                transform=ax.transAxes,
            )
        save(fig, out / "figures" / (slug(x) + "_vs_" + slug(y) + ".png"), cfg, True)
    table(t / "relationships.csv", relationships, ["method", "x", "y", "n", "spearman"])
    d = (
        diag[(diag.role == "main") & (diag.protocol == "object_focused")]
        if not diag.empty and "common_retained" in diag
        else pd.DataFrame()
    )
    d = d[d.common_retained > 0] if len(d) else d
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for m, g in d.groupby("method") if len(d) else []:
        ax.scatter(
            g.est_common_median_m,
            g.exact_common_median_m,
            label=m,
            color=PALETTE[m],
            s=13,
            alpha=0.55,
        )
    if len(d):
        lim = np.nanmax(d[["est_common_median_m", "exact_common_median_m"]].values)
        ax.plot([0, lim], [0, lim], "--", c="#6e777c", lw=1)
        ax.legend()
    ax.set(
        xlabel="Estimated pose · median surface distance (m)",
        ylabel="Exact pose · median surface distance (m)",
        title="Identical retained correspondences",
    )
    save(fig, out / "pose_diagnostics/common_points.png", cfg, True)
    table(t / "examples.csv", indices, ["object", "case", "selection", "path"])

    def fmt(x):
        return f"{x:.3g}" if pd.notna(x) else "undefined"

    lines = [
        "# IVL two-view experiment",
        "",
        f"The run evaluated {main.object.nunique()} objects and {main[['object', 'pair']].drop_duplicates().shape[0]} distinct object–pairs. The three main methods produced {len(primary)} object-focused attempts and {len(main) - len(primary)} unmasked controls. The wider-ratio ORB control contributed {len(ab)} further attempts. Each job used exactly two images.",
        "",
        "## Matching, pose and coverage",
        "",
        "The comparison asks how correspondence selection changes sparse reconstruction reliability, pose accuracy, visible surface coverage and cost. Pair selection used camera separation, shared visibility and parallax before matching. Geometry-only masks supply privileged object-region information. Baseline length and the first-camera world pose are used for evaluation.",
        "",
        "| Method | Successful / attempted | Median retained, all attempts | Median shared coverage, successful | Median 3-D error, % diagonal | Quality runs |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| {r.method} | {r.successful}/{r.attempts} ({r.success_pct:.1f}%) | {fmt(r.retained_median)} | {fmt(r['coverage_0.01_median'])}% | {fmt(r.surface_median_pct_diagonal_median)} | {r['coverage_0.01_n']} |"
        )
    lines += ["", "## Paired controls", ""]
    for other in ("ORB", "ORB_095"):
        z = pairs[
            (pairs["first"] == "ORB+ML")
            & (pairs.second == other)
            & (pairs.metric == "coverage_0.01")
            & (pairs.protocol == "object_focused")
        ]
        lines.append(
            f"Against {other}, ORB+ML increased shared-surface coverage on {z.improved.sum()} common-success cases, decreased it on {z.worsened.sum()}, and tied on {z.tied.sum()}."
        )
    if len(d):
        lines.append(
            f"Exact reference pose reduced the common-point median surface distance in {(d.common_delta_exact_minus_est_m < 0).sum()}/{len(d)} main object-focused runs with a common retained point. Median paired change was {fmt(d.common_delta_exact_minus_est_m.median())} m."
        )
    else:
        lines.append("No common retained points were available for a pose comparison.")
    lines += ["", "## Acquisition conditions", ""]
    for _, r in tables["condition"].iterrows():
        lines.append(
            f"- {r['condition']}, {r.method}: {r.successful}/{r.attempts} successes; median full-resolution-equivalent reprojection RMSE {fmt(r.reprojection_combined_full_px_median)} px."
        )
    lines += ["", "## Errors and interpretation", ""]
    observed = primary[~primary.success].status.value_counts()
    lines += [f"- {key}: {value} attempts." for key, value in observed.items()] or [
        "Every attempted main object-focused job reached the operational point-count threshold."
    ]
    if len(observed):
        top = observed.index[0]
        if "reprojection" in top:
            lines.append(
                "The most frequent failure occurred at reprojection filtering. Compare identical-inlier exact-pose diagnostics before changing the tolerance."
            )
        elif "matches" in top or "features" in top:
            lines.append(
                "The most frequent failure preceded pose recovery. Inspect spatial match distributions and the wider-ratio control before changing geometric thresholds."
            )
        else:
            lines.append(
                "Inspect the dominant failure stage alongside shared visibility and parallax before attributing failures to the matcher."
            )
    for rec in relationships:
        if rec["x"] in ("ransac_inliers", "rotation_error_deg") and np.isfinite(
            rec["spearman"]
        ):
            lines.append(
                f"- {rec['method']}: {rec['x']} vs {rec['y']}, descriptive Spearman correlation {rec['spearman']:.2f} over {rec['n']} successful attempts."
            )
    lines += [
        "",
        "Shared images and repeated conditions induce dependence. Each object is one scene. These descriptive relationships cannot establish causation. Moving illumination changes shadows and appearance. Reference epipolar labels and nearest-surface distances can accept physically incorrect matches. Coverage is area-sampled and conditional on mutual visibility. A like-for-like DTU numerical comparison requires harmonizing the reference surfaces and coverage denominators.",
        "",
        "## Figures",
        "",
    ]
    lines += [
        "- dataset_overview/objects.png",
        "- figures/success_by_condition.png",
        "- figures/orb_ablation.png",
        "- pose_diagnostics/common_points.png",
    ] + ["- " + e["selection"] + " · " + e["path"] for e in indices]
    baseline = pd.read_csv(
        Path(__file__).resolve().parents[1] / "reference/dtu_observed_summary.csv"
    )
    cross = []
    for _, r in baseline.iterrows():
        g = primary[(primary.condition == r.condition) & (primary.method == r.method)]
        good = g[g.success & g.evaluation_status.eq("ok")]
        vals = good.reindex(columns=["ransac_inliers", "shared_grid_pct"]).dropna()
        cross.append(
            {
                **r.to_dict(),
                "ivl_attempts": len(g),
                "ivl_successes": int(g.success.sum()),
                "ivl_success_pct": 100 * g.success.mean(),
                "ivl_successful_inliers_vs_grid_spearman": vals.iloc[:, 0].corr(
                    vals.iloc[:, 1], method="spearman"
                )
                if len(vals) > 1 and min(vals.nunique()) >= 2
                else None,
                "ivl_correlation_n": len(vals),
            }
        )
    table(t / "dtu_ivl_descriptive.csv", cross)
    lines += ["", "## Comparison with the archived DTU run", ""]
    for m in primary.method.unique():
        c = next(
            (r for r in cross if r["condition"] == "clean" and r["method"] == m), None
        )
        b = next(
            (r for r in cross if r["condition"] == "gaussian" and r["method"] == m),
            None,
        )
        if c and b and c["ivl_attempts"] and b["ivl_attempts"]:
            lines.append(
                f"- {m}: Gaussian minus clean success rate was {b['ivl_success_pct'] - c['ivl_success_pct']:+.1f} percentage points in IVL and {b['success_pct'] - c['success_pct']:+.1f} in DTU. Designs differ in object masking, view selection and reference geometry."
            )
    lines += [
        "",
        "## Sources",
        "",
        "Marelli, Bianco & Ciocca, Data in Brief, doi:10.1016/j.dib.2019.105041. Dataset doi:10.17632/fnxy8z8894.1. Bianco, Ciocca & Marelli, Journal of Imaging, doi:10.3390/jimaging4080098. Marelli et al., ICCE-Berlin, doi:10.1109/ICCE-Berlin.2018.8576196. See README.md and PROVENANCE.md for algorithms, assumptions and implementation assistance.",
    ]
    (out / "report/presentation_results.md").write_text(
        "\n".join(lines) + "\n", encoding="utf8"
    )
