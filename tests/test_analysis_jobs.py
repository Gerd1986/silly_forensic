"""Reproducible, synthetic project tests. No external microscopy files."""

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "siliconre"))
from PySide6.QtWidgets import QApplication
import analysis_jobs as jobs
from analysis_job_ui import AnalysisJobsDialog
from app import MainWindow
import cell_library as cells
import family_scan as family
from project_schema import ensure_project_schema


class AnalysisJobTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.p = p = Path(folder.name)
        self.cell = np.random.default_rng(42).integers(50, 85, (72, 52), dtype=np.uint8)
        self.cell[2:10, 2:10] = 255
        data = np.hstack([self.cell, self.cell[:, ::-1], self.cell])
        self.img = p / "sample.tif"
        tifffile.imwrite(self.img, data, bigtiff=True)
        with closing(sqlite3.connect(p / "project.sqlite3")) as db, db:
            ensure_project_schema(db)
            db.execute("INSERT INTO layers VALUES('a',?)", (str(self.img),))
        self.launch = self.enterContext(patch("analysis_jobs.launch"))

    def test_checkpoint_stop_and_recovery(self):
        p = self.p
        hist = jobs.submit(p, "histogram", layer="a", rois=[[0, 0, 10, 10], [28, 4, 8, 7]])[
            "job_id"
        ]
        cancelled = jobs.submit(p, "histogram", layer="a", rois=[[0, 0, 10, 10]])["job_id"]
        jobs.control(p, cancelled, "cancel")
        real = jobs.measure_step

        def step(project, r, opts):
            real(project, r, opts)
            jobs.control(project, r["job_id"], "pause")

        with patch("analysis_jobs.measure_step", side_effect=step):
            jobs.run_worker(p)
        self.assertEqual(jobs.get(p, hist)["done"], 1)
        self.assertEqual(jobs.get(p, hist)["status"], "paused")
        self.assertEqual(jobs.get(p, cancelled)["status"], "cancelled")
        self.assertFalse(jobs.pending(p))
        jobs.control(p, hist, "resume")
        # Simulate the last committed status of a worker killed mid-run.
        with jobs.connection(p, True) as db:
            db.execute("UPDATE analysis_jobs SET status='running' WHERE job_id=?", (hist,))
        self.assertTrue(jobs.recover(p))
        jobs.run_worker(p)
        self.assertEqual(jobs.get(p, hist)["status"], "completed")
        self.assertEqual(jobs.histogram_page(p, hist, 1)["statistics"]["count"], 56)
        self.assertEqual(sum(jobs.histogram_page(p, hist, 0)["counts"]), 100)
        with self.assertRaises(ValueError):
            jobs.control(p, cancelled, "resume")

    def test_reject_stale_input_and_invalid_batch(self):
        p = self.p
        with self.assertRaises(ValueError):
            jobs.submit_many(
                p,
                [
                    ("histogram", dict(layer="a", rois=[[0, 0, 4, 4]])),
                    ("histogram", dict(layer="a", rois=[[0, 0, 40, 400]])),
                ],
            )
        self.assertEqual(jobs.recent(p), [])
        key = jobs.submit(p, "histogram", layer="a", rois=[[0, 0, 8, 8]])["job_id"]
        tifffile.imwrite(self.img, self.cell)
        jobs.run_worker(p)
        self.assertEqual(jobs.get(p, key)["status"], "failed")
        self.assertIn("changed", jobs.get(p, key)["error"])
        with self.assertRaises(ValueError):
            jobs.histogram_page(p, key)

    def test_eight_orientations_and_source_coordinates(self):
        plan = dict(source_to_reference=np.eye(3).tolist())
        for name in family.ORIENTATIONS:
            src = self.cell
            target = family.orient(src, name)
            member = dict(roi=[0, 0, 52, 72], orientation=name)
            for x, y in [(0, 0), (7, 18), (target.shape[1] - 1, target.shape[0] - 1)]:
                u, v = family.source_point(plan, member, x, y)
                self.assertEqual(src[int(v), int(u)], target[y, x])
            anchor = dict(raw=target.astype(np.float32), cover=np.ones_like(target, bool))
            found = family.registration(src, np.ones_like(src, bool), anchor, "auto", 3)
            self.assertEqual(found[:3], (name, 0, 0))

    def test_integer_shift_and_no_wrap(self):
        shifted = family.translated(self.cell, -2, 1)
        anchor = dict(raw=self.cell, cover=np.ones_like(self.cell, bool))
        result = family.registration(shifted, anchor["cover"], anchor, "R0", 4)
        self.assertEqual(result[:3], ("R0", 2, -1))
        self.assertFalse(shifted[:, :2].any())
        self.assertFalse(shifted[-1, :].any())
        self.assertEqual(
            family.source_point(
                dict(source_to_reference=np.eye(3)),
                dict(roi=[100, 10, 52, 72], orientation="R0", offset=[2, -1]),
                4,
                4,
            ),
            [106.0, 13.0],
        )

    def test_masks_maps_auto_fit_and_ids(self):
        p = self.p
        key = jobs.submit(
            p,
            "consensus",
            layer="a",
            rois=[[x, 0, 52, 72] for x in (0, 52, 104)],
            orientations=["R0", "auto", "auto"],
            contact_level=150,
            margin=2,
            pitch=8,
            refine_px=3,
        )["job_id"]
        jobs.run_worker(p)
        self.assertEqual(jobs.get(p, key)["status"], "completed", jobs.get(p, key))
        plan, report, arrays, sample, _ = jobs.family_data(p, key, 1)
        self.assertEqual(plan["members"][1]["orientation"], "MX")
        self.assertEqual(arrays["count"][4, 4], 0)
        self.assertEqual(arrays["count"][10, 10], 0)
        valid = arrays["valid"]
        np.testing.assert_array_equal(arrays["median"][valid], self.cell[valid])
        np.testing.assert_array_equal(arrays["mean"][valid], self.cell[valid])
        self.assertFalse(arrays["mad"].any())
        self.assertEqual(len(report["cells"]), 3)
        for mode in family.MODES:
            _, frames = jobs.preview(p, key, 1, mode, "mean")
            self.assertEqual(len(frames), 6)
            self.assertTrue(all(frame.dtype == np.uint8 for _, frame, _ in frames))
        with self.assertRaises(ValueError):
            jobs.submit(p, "consensus", layer="a", rois=[[0, 0, 10, 10]] * 2)
        with self.assertRaises(ValueError):
            jobs.submit(
                p, "consensus", layer="a", rois=[[0, 0, 10, 10], [10, 0, 10, 10]], contact_level=500
            )

    def test_large_template_halo_and_native_window(self):
        data = np.random.default_rng(10).integers(32000, 32030, (28, 2200), dtype=np.uint16)
        data[:, 1150:2072] = data[:, 0:922]
        tifffile.imwrite(self.img, data, bigtiff=True)
        raw, valid = cells.search_window(self.img, [0, 0, 2000, 28], np.eye(3))
        np.testing.assert_array_equal(raw, data[:, :2000])
        self.assertTrue(valid.all())
        with jobs.connection(self.p, True) as db:
            t = cells.save_template(db, self.p, "wide", "a", ["a"], [0, 0, 922, 28], {})
        scan = jobs.submit(self.p, "scan", template_id=t["id"], threshold=0.99)
        jobs.run_worker(self.p)
        self.assertEqual(jobs.get(self.p, scan["job_id"])["result"]["hits"], 1)

    def test_desktop_open_linked_views_and_export(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow()
        window.project = self.p
        self.launch.side_effect = jobs.run_worker
        with window.db() as db:
            cells.save_template(db, self.p, "family", "a", ["a"], [0, 0, 52, 72], {})
        dialog = AnalysisJobsDialog(window)
        try:
            dialog.show()
            app.processEvents()
            dialog.score.setValue(0.98)
            dialog.start_search()
            dialog.refresh()
            dialog.start_family()
            dialog.refresh()
            self.assertTrue(dialog.open_button.isEnabled())
            dialog.open_family()
            view = dialog.family
            view.mode.setCurrentText("local_3")
            view.pick(20, 25)
            self.assertIn("n = 3", view.values.text())
            self.assertEqual(len(view.views), 6)
            output = self.p / "family.npz"
            with patch(
                "analysis_job_ui.QFileDialog.getSaveFileName", return_value=(str(output), "")
            ):
                view.export()
            with np.load(output, allow_pickle=False) as report:
                self.assertEqual(len(json.loads(str(report["report"]))["cells"]), 3)
                np.testing.assert_array_equal(report["median"], self.cell)
        finally:
            dialog.close()
            window.close()
