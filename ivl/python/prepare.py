"""Construct jobs and matched training folds independently of downstream outcomes."""

import logging
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.io import savemat

from .common import (
    atomic,
    grid_ids,
    intrinsic,
    load_npz,
    reference,
    sampson,
    save_npz,
    slug,
    stable_seed,
    write_json,
)
from .design import pair_state, select_pairs, sun_delta, variants
from .features import describe, fold_model, match, select
from .surface import load_reference, object_mask, visibility

METHODS = ("SIFT", "ORB", "ORB+ML", "ORB_095")


def case_id(name, pair, cond):
    return f"{slug(name)}__{pair}__{slug(cond)}"


def table(path, records, columns=None):
    df = pd.DataFrame(records)
    if df.empty and columns:
        df = pd.DataFrame(columns=columns)
    atomic(path, lambda p: df.to_csv(p, index=False))


def mask_folder(out, name, cond, view, base):
    use_clean = (
        view.mask is None
        and np.array_equal(view.R, base.R)
        and np.array_equal(view.C, base.C)
        and base.mask is None
    )
    return (
        out
        / "calibration_validation"
        / slug(name)
        / "masks"
        / ("fs" if use_clean else cond)
    )


def prepare_features(out, scenes, meshes, cfg):
    manifest = []
    shortfalls = []
    cases = []
    train_blocks = {}
    training = []
    for name, sc in scenes.items():
        logging.info("Validating reference and selecting pairs: %s", name)
        cache = out / "cache" / slug(name)
        s = load_reference(meshes[name], name, sc["fs"], cfg, out)
        pairs, short = select_pairs(name, sc, s, cfg, cache / "visibility_fs")
        shortfalls.extend(short)
        manifest.extend(pairs)
        rng = np.random.default_rng(stable_seed(cfg["seed"], name, "train"))
        chosen = set()
        for group in cfg["angle_bins"]:
            options = sorted(r["pair"] for r in pairs if r["group"] == group)
            chosen.update(
                rng.choice(
                    options,
                    min(cfg["training_pairs_per_bin"], len(options)),
                    replace=False,
                ).tolist()
            )
        blocks = []
        for pair in pairs:
            i, j = pair["view1"], pair["view2"]
            for condition, source, scale, sigma, masked in variants(cfg):
                state = pair_state(sc, source, i, j, s, cfg)
                cid = case_id(name, pair["pair"], condition)
                label = "unmasked_control" if not masked else "object_focused"
                meta = {
                    **pair,
                    "case": cid,
                    "condition": condition,
                    "source": source,
                    "scale": scale,
                    "sigma2_px": sigma,
                    "protocol": label,
                    "availability": state,
                    "mesh_diagonal_m": s.diag,
                }
                if source in sc and i in sc[source].views and j in sc[source].views:
                    a, b = [sc[source].views[k] for k in (i, j)]
                    da, di = sun_delta(a, b)
                    meta.update(
                        motion1=a.mb,
                        motion2=b.mb,
                        dof1=a.dof,
                        dof2=b.dof,
                        sun_az1_rad=a.az,
                        sun_az2_rad=b.az,
                        sun_inc1_rad=a.inc,
                        sun_inc2_rad=b.inc,
                        sun_delta_az_deg=da,
                        sun_delta_inc_deg=di,
                        illumination_az_change_from_fs1_deg=sun_delta(
                            sc["fs"].views[i], a
                        )[0],
                        illumination_az_change_from_fs2_deg=sun_delta(
                            sc["fs"].views[j], b
                        )[0],
                        illumination_inc_change_from_fs1_deg=sun_delta(
                            sc["fs"].views[i], a
                        )[1],
                        illumination_inc_change_from_fs2_deg=sun_delta(
                            sc["fs"].views[j], b
                        )[1],
                    )
                cases.append(meta)
                if state != "available":
                    continue
                k = intrinsic(cfg, scale)
                R, t, E, F = reference(a, b, k)
                for v in (a, b):
                    if masked:
                        base = sc["fs"].views[v.id]
                        mp = object_mask(
                            s, v, cfg, mask_folder(out, name, source, v, base)
                        )
                        meta["mask" + ("1" if v.id == i else "2")] = str(
                            mp.relative_to(out)
                        )
                vis_folder = cache / (
                    "visibility_fs"
                    if all(
                        np.array_equal(v.R, sc["fs"].views[v.id].R)
                        and np.array_equal(v.C, sc["fs"].views[v.id].C)
                        for v in (a, b)
                    )
                    else "visibility_" + source
                )
                share = visibility(s, a, cfg, vis_folder) & visibility(
                    s, b, cfg, vis_folder
                )
                refpath = out / "cache" / "cases" / cid / "reference.npz"
                save_npz(
                    refpath,
                    K=k,
                    Rref=R,
                    tref=t,
                    Eref=E,
                    Fref=F,
                    shared=share,
                    C1=a.C,
                    C2=b.C,
                    R1=a.R,
                    R2=b.R,
                    P1=k @ np.column_stack([a.R, -a.R @ a.C]),
                    P2=k @ np.column_stack([b.R, -b.R @ b.C]),
                )
                for method in ("ORB", "SIFT"):
                    fp = refpath.with_name(method + ".npz")
                    if fp.exists():
                        data = load_npz(fp)
                    else:
                        A = describe(
                            a,
                            method,
                            scale,
                            0,
                            out / meta["mask1"] if masked else None,
                            cfg,
                            cache / "features" / source,
                        )
                        B = describe(
                            b,
                            method,
                            scale,
                            sigma,
                            out / meta["mask2"] if masked else None,
                            cfg,
                            cache / "features" / source,
                        )
                        rows, mt = match(A, B, method)
                        data = dict(
                            rows=rows,
                            kp1=A["kp"],
                            kp2=B["kp"],
                            extract_s=float(A["seconds"] + B["seconds"]),
                            match_s=mt,
                        )
                        save_npz(fp, **data)
                    if (
                        method == "ORB"
                        and pair["pair"] in chosen
                        and condition in ("clean", "gaussian")
                    ):
                        pool = data["rows"]
                        pool = pool[pool[:, 5] < 0.95]
                        y = sampson(F, pool) <= cfg["sampson_px"]
                        blocks.append(np.column_stack([pool[:, 4:8], y]))
                        training.append(
                            dict(
                                object=name,
                                pair=pair["pair"],
                                condition=condition,
                                group=pair["group"],
                                samples=len(y),
                                positives=int(y.sum()),
                            )
                        )
        train_blocks[name] = np.vstack(blocks) if blocks else np.empty((0, 5))
        del s
    table(out / "pair_selection/pair_manifest.csv", manifest)
    table(out / "pair_selection/condition_manifest.csv", cases)
    table(
        out / "pair_selection/shortfalls.csv",
        shortfalls,
        ["object", "group", "requested", "selected", "reason"],
    )
    table(
        out / "models/training_pairs.csv",
        training,
        ["object", "pair", "condition", "group", "samples", "positives"],
    )
    models = {}
    stats = []
    for name in scenes:
        model, info = fold_model(name, train_blocks, cfg)
        models[name] = model
        stats.append(info)
        write_json(
            out / "models" / (slug(name) + ".json"),
            dict(
                fold=info,
                features=[
                    "best_distance",
                    "ratio",
                    "absolute_log_scale",
                    "wrapped_orientation_over_180",
                ],
                parameters=model,
            ),
        )
    table(out / "tables/training_summary.csv", stats)
    return cases, models


def build_jobs(out, cases, models, cfg):
    jobs = []
    for row in cases:
        if row["availability"] != "available":
            continue
        folder = out / "cache/cases" / row["case"]
        ref = load_npz(folder / "reference.npz")
        size = np.array(cfg["image_size"]) * row["scale"]
        for method in METHODS:
            jid = row["case"] + "__" + slug(method)
            data = load_npz(folder / (("SIFT" if method == "SIFT" else "ORB") + ".npz"))
            rows = data["rows"]
            model = models[row["object"]]
            unavailable = method == "ORB+ML" and model is None
            start = perf_counter()
            if unavailable:
                pool = np.flatnonzero(rows[:, 5] < 0.95)
                accepted = keep = np.empty(0, int)
                inference = 0.0
            else:
                pool, accepted, keep, inference = select(rows, method, model)
            duration = perf_counter() - start
            xy = rows[keep, :4]
            th = cfg["sampson_px"] * row["scale"]
            labels = sampson(ref["Fref"], xy) <= th
            cell = cfg["grid_px"] * row["scale"]
            metrics = dict(
                job=jid,
                method=method,
                role="ablation" if method == "ORB_095" else "main",
                features_budget=cfg["features"],
                trials=cfg["trials"],
                sampson_threshold_px=th,
                reprojection_threshold_px=cfg["reprojection_px"] * row["scale"],
                ratio_gate=0.95 if method in ("ORB+ML", "ORB_095") else 0.8,
                ml_score_gate=0.5 if method == "ORB+ML" else None,
                kp1=len(data["kp1"]),
                kp2=len(data["kp2"]),
                knn_candidates=len(rows),
                ratio_candidates=len(pool),
                accepted=len(accepted),
                unique=len(xy),
                extract_s=float(data["extract_s"]),
                match_s=float(data["match_s"]),
                selection_s=duration,
                inference_s=inference,
                match_cells1=len(grid_ids(xy[:, :2], size, cell)),
                match_cells2=len(grid_ids(xy[:, 2:], size, cell)),
                grid_cells_total=int(np.ceil(size / cell).prod()),
                unique_reference_agreement=int(labels.sum()),
                unique_reference_precision=float(labels.mean())
                if len(labels)
                else None,
                training_unavailable=unavailable,
            )
            inp = dict(
                xy=xy,
                K1=ref["K"],
                K2=ref["K"],
                Rref=ref["Rref"],
                tref=ref["tref"].reshape(3, 1),
                seed=cfg["seed"],
                trials=cfg["trials"],
                threshold=th,
            )
            dst = out / "work" / "matches" / (jid + ".mat")
            if not dst.exists():
                atomic(dst, lambda p: savemat(str(p), inp, appendmat=False))
            save_npz(
                folder / (slug(method) + "_select.npz"),
                pool=pool,
                accepted=accepted,
                keep=keep,
            )
            jobs.append({**row, **metrics})
    (out / "work/geometry").mkdir(parents=True, exist_ok=True)
    (out / "work/jobs.txt").write_text(
        "\n".join(r["job"] for r in jobs), encoding="utf8"
    )
    write_json(out / "work/job_metadata.json", jobs)
    return jobs
