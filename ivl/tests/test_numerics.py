"""Numerical and I/O regressions independent of the published dataset."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from python.common import (
    angles,
    intrinsic,
    project,
    read_json,
    reference,
    rotation_angle,
    sampson,
    unit,
)
from python.dataset import condition_name, index, same_pose
from python.evaluation import geometric_status, to_world
from python.features import fold_model, select
from python.geometry import eight_point, estimate, triangulate, validate
from python.objio import load_obj
from python.surface import Surface, evaluate_cloud
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read_json(ROOT / "config/default.json")
        self.K = intrinsic(self.cfg)
        self.a = SimpleNamespace(
            C=np.array([1.0, 2.0, -1.0]),
            R=Rotation.from_rotvec([0.12, -0.07, 0.2]).as_matrix(),
        )
        self.b = SimpleNamespace(
            C=np.array([1.72, 2.05, -0.99]),
            R=Rotation.from_rotvec([0.1, -0.12, 0.16]).as_matrix(),
        )
        r = np.random.default_rng(7)
        self.Q = r.uniform([-1, -1, 4], [1, 1, 8], (60, 3))
        self.world = self.Q @ self.a.R + self.a.C
        self.xy = np.column_stack(
            [project(self.world, v.R, v.C, self.K)[0] for v in [self.a, self.b]]
        )
        self.R, self.t, self.E, self.F = reference(self.a, self.b, self.K)

    def test_projection_scale_and_axes(self):
        Rb = Rotation.from_quat([0.507658, 0.218024, 0.328920, 0.765872]).as_matrix()
        np.testing.assert_allclose(
            (np.diag([1, -1, -1]) @ Rb.T)[2],
            [-0.667915, 0.634178, -0.389497],
            atol=2e-6,
        )
        np.testing.assert_allclose(self.K, [[2100, 0, 960], [0, 2100, 540], [0, 0, 1]])
        h = intrinsic(self.cfg, 0.5)
        pc = project(self.world, self.a.R, self.a.C, h)[0]
        np.testing.assert_allclose(pc, (self.xy[:, :2] + 0.5) * 0.5 - 0.5)
        self.assertTrue(same_pose(self.a, self.a, 1, self.cfg))
        self.assertFalse(same_pose(self.a, self.b, 1, self.cfg))

    def test_eightpoint_and_scaled_cloud(self):
        F, valid, _ = eight_point(self.xy[:8, :2], self.xy[:8, 2:])
        self.assertTrue(valid)
        self.assertLess(sampson(F, self.xy).max(), 1e-7)
        self.assertLess(sampson(self.F, self.xy).max(), 1e-8)
        np.testing.assert_allclose(
            self.K.T @ self.F @ self.K / np.linalg.norm(self.K.T @ self.F @ self.K),
            self.E / np.linalg.norm(self.E),
            atol=1e-9,
        )
        X = triangulate(self.xy[:, :2], self.xy[:, 2:], self.K, self.R, unit(self.t))
        np.testing.assert_allclose(
            to_world(X, np.linalg.norm(self.t), self.a), self.world, atol=1e-10
        )

    def test_ransac_pose_outliers_and_exact_branch(self):
        xy = self.xy.copy()
        xy[-6:, 2:] += 200
        o = estimate(
            dict(
                xy=xy,
                K1=self.K,
                K2=self.K,
                Rref=self.R,
                tref=self.t,
                seed=42,
                trials=200,
                threshold=0.1,
            )
        )
        self.assertEqual(o["status"], "ok")
        self.assertGreaterEqual(o["inliers"].sum(), 54)
        self.assertLess(rotation_angle(o["R"] @ self.R.T), 1e-4)
        self.assertLess(angles(o["t"], self.t), 1e-4)
        keep, q, _ = validate(
            o["X_est"], xy[o["inliers"]], self.K, o["R"], o["t"], 1, self.cfg
        )
        self.assertGreaterEqual(q["retained"], 54)
        self.assertLess(q["reprojection_combined_px"], 1e-5)
        np.testing.assert_allclose(o["X_exact"], o["X_est"], atol=1e-7)

    def test_low_counts_and_degeneracy(self):
        for n, status in [(0, "few_matches"), (12, "fundamental_failure")]:
            o = estimate(
                dict(
                    xy=np.zeros((n, 4)),
                    K1=self.K,
                    K2=self.K,
                    seed=42,
                    trials=10,
                    threshold=1.5,
                )
            )
            self.assertEqual(o["status"], status)
        m = dict(training_unavailable=False, kp1=10, kp2=1, knn_candidates=0, unique=0)
        self.assertEqual(
            geometric_status(m, {"status": "few_matches"}, 0, {}, self.cfg),
            "insufficient_detected_features",
        )

    def test_triangle_surface_and_occlusion(self):
        # Two parallel triangles, with the first hiding the second.
        v = np.array(
            [[-1, -1, 3], [1, -1, 3], [0, 1, 3], [-1, -1, 5], [1, -1, 5], [0, 1, 5]],
            float,
        )
        s = Surface(
            v,
            np.array([[0, 1, 2], [3, 4, 5]]),
            {**self.cfg, "surface_samples": 2000},
            "test",
        )
        np.testing.assert_allclose(
            s.distances(np.array([[0, 0, 3.25]])), [0.25], atol=1e-6
        )
        view = SimpleNamespace(C=np.zeros(3), R=np.eye(3))
        K = np.array([[50.0, 0, 30], [0, 50, 30], [0, 0, 1.0]])
        vis = s.visible(view, K, (60, 60), 1e-5)
        self.assertTrue(vis[s.samples[:, 2] < 4].all())
        self.assertFalse(vis[s.samples[:, 2] > 4].any())
        m, _, _ = evaluate_cloud(
            s,
            vis,
            s.samples[vis],
            project(s.samples[vis], view.R, view.C, K)[0],
            view,
            K,
            (60, 60),
            8,
            [0.01],
        )
        self.assertEqual(m["coverage_0.01"], 100)
        self.assertEqual(m["shared_grid_pct"], 100)

    def test_parsing_dedup_and_fold(self):
        self.assertEqual(index(Path("Image_0007.JPG")), 7)
        self.assertEqual(condition_name(Path("jeep/FS DOF MB"), {}), "fs-dof-mb")
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "test.obj"
            p.write_text(
                "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4/90 -3/91 -2/92 -1/93\n"
            )
            v, f = load_obj(p)
            self.assertEqual(len(f), 2)
            self.assertEqual(len(v), 4)
        rows = np.array(
            [
                [2, 0, 5, 3, 15, 0.7, 0, 0.1],
                [2, 0, 4, 3, 7, 0.7, 0, 0.1],
                [3, 2, 4, 3, 16, 0.7, 0, 0.1],
                [0, 1, 0, 0, 10, 0.9, 0, 0],
            ]
        )
        _, _, idx, _ = select(rows, "ORB", None)
        np.testing.assert_array_equal(idx, [1])
        _, _, idx, _ = select(rows, "ORB_095", None)
        np.testing.assert_array_equal(idx, [1, 3])
        data = np.array([[2, 0, 0, 0, 0], [3, 1, 2, 3, 1], [2, 3, 5, 6, 0]])
        blocks = {o: data.copy() for o in self.cfg["objects"]}
        m1, _ = fold_model("Jeep", blocks, self.cfg)
        blocks["Jeep"][:] = 9
        m2, info = fold_model("Jeep", blocks, self.cfg)
        np.testing.assert_allclose(m1["coef"], m2["coef"])
        self.assertNotIn("Jeep", info["training_objects"])


if __name__ == "__main__":
    unittest.main()
