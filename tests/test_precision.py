"""Image-space, fit, safeguard and desktop regression tests for precision stacks."""

from contextlib import closing
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "siliconre"))
from PySide6.QtWidgets import QApplication
import analysis_jobs as jobs
import precision_jobs as ps
import precision_geometry as geo
from precision_fit import fit
from precision_match import spots
from precision_ui import PrecisionDialog
from project_schema import ensure_project_schema
from layer_alignment import save_alignment
from app import MainWindow
from analysis_job_ui import AnalysisJobsDialog
import stack_model as stack
from family_scan import source_point
from image_regions import render_region


def texture(shape=(320, 384)):
    data = np.random.default_rng(42).normal(32000, 6000, shape).astype(np.float32)
    return cv2.GaussianBlur(data, (0, 0), 1.6)


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        self.p = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("analysis_jobs.launch"))
        with closing(sqlite3.connect(self.p / "project.sqlite3")) as db, db:
            ensure_project_schema(db)

    def images(self, **images):
        with jobs.connection(self.p, True) as db:
            for name, image in images.items():
                filename = name + ".tif"
                tifffile.imwrite(self.p / filename, image.astype(np.uint16), bigtiff=True)
                db.execute("INSERT INTO layers VALUES (?,?)", (name, filename))

    def pair(self):
        image = texture()
        self.images(Poly=image, M1=np.roll(image, 5, axis=1))

    def calculate(self, layers=None, **kw):
        key = jobs.submit(self.p, "precision", reference="Poly", layers=layers or ["M1"], **kw)[
            "job_id"
        ]
        jobs.run_worker(self.p)
        job = jobs.get(self.p, key)
        self.assertEqual(job["status"], "completed", job)
        with jobs.connection(self.p) as db:
            return key, ps.load(db, key)[0]

    def test_four_layers_joint_fit_local_improvement_and_reverse_render(self):
        raw = texture((640, 768))
        yy, xx = np.indices(raw.shape, dtype=np.float32)
        images = {"Poly": raw}
        for i in range(1, 4):
            x = xx - 6.42 * i + 1.6 * np.sin(yy / 140) * np.sin(xx / 190)
            y = yy + 4.18 * i + 1.6 * np.cos(xx / 135)
            images[f"M{i}"] = cv2.remap(raw, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        self.images(**images)
        key, r = self.calculate(list(images))
        s = r["summary"]
        self.assertTrue(s["ready"], s)
        self.assertEqual(len(s["supported_pairs"]), 6)
        self.assertEqual(s["mode"], "local")
        self.assertLess(s["quality"]["after"]["rms"], s["quality"]["global"]["rms"] * 0.8)
        self.assertLess(s["quality"]["after"]["rms"], 0.65)
        with jobs.connection(self.p) as db, self.assertRaisesRegex(ValueError, "No fitted path"):
            stack.resolve(db, self.p, "Poly", ["M1"])
        ps.select(self.p, key, 0)
        with jobs.connection(self.p) as db:
            paths, f, _, _ = stack.resolve(db, self.p, "Poly", list(images))
            # Compare projected centres to the generative warp on an independent grid.
            px, py = xx[96:-96:21, 96:-96:19] + 0.5, yy[96:-96:21, 96:-96:19] + 0.5
            u, v = geo.sample(f["M3"], px, py, reverse=True)
            truth_x = x[96:-96:21, 96:-96:19] + 0.5
            truth_y = y[96:-96:21, 96:-96:19] + 0.5
            self.assertLess(np.mean(np.hypot(u - truth_x, v - truth_y)), 0.65)
            frame = stack.resolve(db, self.p, "M3", ["M2"])[1]["M2"]
            for pt in ([215.9, 431.8], [5.0, 20.0], [685.0, 531.0]):
                np.testing.assert_allclose(
                    geo.point(frame, geo.point(frame, pt), True), pt, atol=0.0001
                )
            roi = [129, 118, 180, 158]
            a, _, _ = render_region(paths["M3"], roi, 200, native=True)
            b, valid, meta = render_region(paths["M2"], roi, 200, frame, native=True)
            self.assertTrue(valid.all())
            self.assertEqual(meta["precision"]["job_id"], key)
            self.assertGreater(np.corrcoef(a.ravel(), b.ravel())[0, 1], 0.94)
            plan = dict(precision=frame["precision"], source_to_reference=frame["matrix"])
            member = dict(roi=roi, orientation="R0")
            xy = source_point(plan, member, 7, 9)
            np.testing.assert_allclose(
                np.array(xy) + 0.5, geo.point(frame, [136.5, 127.5]), atol=1.0e-6
            )

    def test_indirect_chain_and_cycle_constraint(self):
        names = ["Poly", "M1", "M2", "M3"]
        opts = dict(
            layers=names,
            size=[400, 400],
            initial={n: np.eye(3).tolist() for n in names},
            tolerance=2.5,
            limit=0,
            nodes=5,
        )
        points = []
        for i, j in [(0, 1), (1, 2), (2, 3), (1, 3)]:
            for y in range(50, 400, 70):
                for x in range(50, 400, 70):
                    a = [x + i * 4.0, y - i * 3.0]
                    b = [x + j * 4.0, y - j * 3.0]
                    points.append(
                        dict(
                            a=a,
                            b=b,
                            at=[x, y],
                            pair=[names[i], names[j]],
                            method="spot",
                            score=0.94,
                            id=str(len(points)),
                        )
                    )
        result = fit(opts, opts["initial"], points)
        self.assertTrue(result["summary"]["ready"])
        np.testing.assert_allclose(
            np.array(result["models"]["M3"]["matrix"])[:2, 2], [-12.0, 9.0], atol=0.001
        )

    def test_redundant_inconsistent_pair_cannot_override_the_chain(self):
        names = ["Poly", "M1", "M2", "M3"]
        opts = dict(
            layers=names,
            size=[400, 400],
            initial={n: np.eye(3).tolist() for n in names},
            tolerance=2.5,
            limit=5,
            nodes=5,
        )
        points = []
        for i, j in [(0, 1), (1, 2), (2, 3), (0, 3)]:
            weak = (i, j) == (0, 3)
            for y in range(50, 400, 100 if weak else 40):
                for x in range(50, 400, 100 if weak else 40):
                    a = [x + i * 4.0, y - i * 3.0]
                    b = [x + j * 4.0 + (12 if weak else 0), y - j * 3.0]
                    points.append(
                        dict(
                            a=a,
                            b=b,
                            at=[x, y],
                            pair=[names[i], names[j]],
                            method="spot",
                            score=0.94,
                            id=str(len(points)),
                        )
                    )
        result = fit(opts, opts["initial"], points)
        s = result["summary"]
        self.assertTrue(s["ready"], s)
        self.assertEqual(s["discarded_pairs"], [["Poly", "M3"]])
        self.assertEqual(len(s["pair_checks"]), 3)
        self.assertTrue(
            all(p["role"] == "unsupported" for p in points if p["pair"] == ["Poly", "M3"])
        )
        np.testing.assert_allclose(
            np.array(result["models"]["M3"]["matrix"])[:2, 2], [-12.0, 9.0], atol=0.001
        )

    def test_pair_checks_cannot_be_diluted_by_neighbours(self):
        from precision_fit import edge_quality

        pairs = [["Poly", "M1"], ["M1", "M2"], ["Poly", "M2"]]
        summary = dict(ready=True, issues=[], tolerance=2.5, supported_pairs=pairs)
        points = []
        for i, pair in enumerate(pairs):
            count = 4 if i == 2 else 120
            points.extend(
                [dict(pair=pair, role="check", before=5.0, after=4.0 if i == 2 else 0.2)] * count
            )
        self.assertLess(np.percentile([p["after"] for p in points], 95), 0.3)
        edge_quality(summary, points)
        self.assertFalse(summary["ready"])
        self.assertIn("Poly / M2", summary["issues"][0])
        self.assertEqual(summary["pair_checks"][-1]["after"]["p95"], 4.0)

    def test_refit_keeps_checks_state_and_originals(self):
        self.pair()
        originals = {p: p.read_bytes() for p in self.p.glob("*.tif")}
        with jobs.connection(self.p, True) as db:
            save_alignment(db, "Poly", "M1", -2, 0)
            rev = stack.resolve(db, self.p, "Poly", ["M1"])[2]
        key, r = self.calculate(density=6)
        self.assertTrue(r["summary"]["ready"])
        check = {p["id"] for p in r["points"] if p["role"] == "check"}
        drop = next(p["id"] for p in r["points"] if p["role"] == "fit")
        with self.assertRaisesRegex(ValueError, "protected"):
            ps.refit(self.p, key, [next(iter(check))])
        child = ps.refit(self.p, key, [drop])["job_id"]
        jobs.run_worker(self.p)
        with jobs.connection(self.p) as db:
            changed = ps.load(db, child)[0]
            self.assertEqual(check, {p["id"] for p in changed["points"] if p["role"] == "check"})
            self.assertEqual(
                [p["id"] for p in changed["points"] if p["role"] == "excluded"], [drop]
            )
            self.assertEqual(ps.load(db, key)[0], r)
        ps.select(self.p, child, 0)
        with self.assertRaisesRegex(ValueError, "changed"):
            ps.select(self.p, "", 0)
        with jobs.connection(self.p) as db:
            self.assertNotEqual(rev, stack.resolve(db, self.p, "Poly", ["M1"])[2])
        ps.select(self.p, "", 1)
        with jobs.connection(self.p) as db:
            self.assertEqual(rev, stack.resolve(db, self.p, "Poly", ["M1"])[2])
        for path, blob in originals.items():
            self.assertEqual(path.read_bytes(), blob)

    def test_manual_check_and_changed_file_block_activation(self):
        self.pair()
        with jobs.connection(self.p, True) as db:
            stack.save_anchor(db, self.p, "Poly", [40, 50], "M1", [140, 50], role="check")
        key, r = self.calculate(density=6)
        self.assertFalse(r["summary"]["ready"])
        self.assertTrue(any("Manual" in x for x in r["summary"]["issues"]))
        with self.assertRaisesRegex(ValueError, "Quality"):
            ps.select(self.p, key, 0)
        path = self.p / "M1.tif"
        t = path.stat().st_mtime
        os.utime(path, (t + 5, t + 5))
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            ps.select(self.p, key, 0)

    def test_no_geometry_from_flat_or_repeating_fields(self):
        base = np.zeros((288, 320), np.uint16)
        tile = np.zeros((32, 32), np.uint16)
        tile[9:22, 9:22] = 60000
        pattern = np.tile(tile, (9, 10))
        self.images(Poly=pattern, Flat=base, Repeated=np.roll(pattern, 4, axis=1))
        for layer in ("Flat", "Repeated"):
            key, r = self.calculate([layer], density=6)
            self.assertFalse(r["summary"]["ready"])
            with self.assertRaises(ValueError):
                ps.select(self.p, key, 0)

    def test_automatic_bright_and_dark_spots_ignore_line(self):
        a = np.full((160, 180), 0.5, np.float32)
        cv2.circle(a, (30, 60), 8, 1.0, -1)
        cv2.circle(a, (105, 78), 7, 0.0, -1)
        a[25:130, 136:152] = 1.0
        found = spots(a, np.ones_like(a, dtype=bool))
        self.assertEqual(len(found), 2)
        np.testing.assert_allclose(
            found[np.argsort(found[:, 0]), :2], [[30.5, 60.5], [105.5, 78.5]], atol=0.25
        )

    def test_checkpoint_resume_and_stale_active(self):
        self.pair()
        key = jobs.submit(self.p, "precision", reference="Poly", layers=["M1"], density=6)["job_id"]
        real = ps.step

        def stop(project, row, opts):
            real(project, row, opts)
            jobs.control(project, key, "pause")

        with patch("precision_jobs.step", side_effect=stop):
            jobs.run_worker(self.p)
        self.assertEqual(jobs.get(self.p, key)["done"], 1)
        jobs.control(self.p, key, "resume")
        jobs.run_worker(self.p)
        ps.select(self.p, key, 0)
        with jobs.connection(self.p, True) as db:
            save_alignment(db, "Poly", "M1", -3, 0)
            self.assertTrue(ps.status(db, self.p)["stale"])
            with self.assertRaisesRegex(ValueError, "stale"):
                stack.resolve(db, self.p, "Poly", ["M1"])
        ps.select(self.p, "", 1)

    def test_desktop_view_maps_and_activation(self):
        app = QApplication.instance() or QApplication([])
        self.pair()
        key, r = self.calculate(density=6)
        win = MainWindow()
        win.project = self.p
        win.current_layer = "Poly"
        ui = PrecisionDialog(win, key)
        ui.show()
        app.processEvents()
        ui.mode.setCurrentIndex(1)
        self.assertTrue(ui.activate.isEnabled())
        self.assertEqual(len(ui.frames), 4)
        self.assertTrue(ui.views[0].roi)
        ui.table.selectRow(0)
        ui.zoom()
        self.assertEqual(ui.views[0].roi[2:], [192, 192])
        ui.select(key)
        self.assertTrue(ui.reset.isEnabled())
        panel = AnalysisJobsDialog(win)
        panel.refresh(key)
        self.assertTrue(panel.open_button.isEnabled())
        self.assertIn("checks", panel.description.toPlainText())
        panel.close()
        ui.select("")
        ui.close()
        win.close()
