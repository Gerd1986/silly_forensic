"""Fresh projects, independent QC, restart boundaries and review-only output."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "siliconre"))
from PySide6.QtWidgets import QApplication
import analysis_jobs as jobs
import assistant_plan
from assistant_ui import AssistantDialog
from app import MainWindow
import precision_jobs
import project_assistant as assistant
from project_session import ProjectSession


class AssistantTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.source = self.base / "images"
        self.projects = self.base / "projects"
        self.enterContext(
            patch.dict(
                os.environ,
                dict(
                    SILICONRE_PROJECT_ROOTS=str(self.projects),
                    SILICONRE_SOURCE_ROOTS=str(self.source),
                    SILICONRE_PROJECT="",
                ),
            )
        )
        self.launch = self.enterContext(patch("analysis_jobs.launch"))
        self.session = ProjectSession()
        self.image = cv2.GaussianBlur(
            np.random.default_rng(42).integers(10000, 54000, (320, 384), dtype=np.uint16),
            (0, 0),
            1.5,
        )
        for i, name in enumerate(("Poly", "m1")):
            d = self.source / name
            d.mkdir(parents=True)
            tifffile.imwrite(d / "raw.tif", np.roll(self.image, 4 * i, axis=1))

    def start(self, **kwargs):
        self.job = assistant.start(self.session, "Sample", **kwargs)
        self.key = self.job["job_id"]
        self.p = self.session.current()

    def grids(self):
        for i, name in enumerate(("Poly", "m1")):
            d = self.source / name
            (d / "raw.tif").unlink()
            for col in range(2):
                x = 152 * col
                tifffile.imwrite(
                    d / f"Tile_0-{col}.tif", np.roll(self.image, 4 * i, axis=1)[:, x : x + 232]
                )

    def test_preflight_validates_before_create(self):
        for opts in (
            dict(folder=str(self.base)),
            dict(folders=["m1", "Poly"]),
            dict(folders=["Poly", "../m1"]),
            dict(pitch=1),
            dict(rois=[[380, 220, 15, 20]]),
            dict(rois=[]),
            dict(overlap_percent=[40, 100]),
            dict(rois=[[0, 0, 10, 10], [5, 5, 20, 20]]),
            dict(max_regions=17),
        ):
            with self.subTest(**opts), self.assertRaises(ValueError):
                self.start(**opts)
        self.assertFalse(self.projects.exists())
        (self.source / "Metal_1").mkdir()
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            self.start()
        p = assistant_plan.plan(self.session, folders=["Poly", "m1"])
        self.assertEqual(p["ignored_folders"], ["Metal_1"])
        (self.source / "Metal_1").rename(self.source / "M3")
        with self.assertRaisesRegex(ValueError, "consecutive"):
            self.start()
        self.assertFalse(self.projects.exists())
        self.launch.assert_not_called()

    def test_grid_defects_are_not_guessed(self):
        self.grids()
        d = self.source / "Poly"
        (d / "Tile_0-1.tif").rename(d / "Tile_0-3.tif")
        with self.assertRaisesRegex(ValueError, "missing grid"):
            self.start()
        (d / "Tile_0-3.tif").rename(d / "Tile_0-0-b.tif")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.start()
        (d / "Tile_0-0-b.tif").rename(d / "raw.tif")
        with self.assertRaisesRegex(ValueError, "mixes"):
            self.start()
        self.assertFalse(self.projects.exists())

    def test_automatic_sampling_disjoint_and_bounded(self):
        path = self.source / "Poly" / "raw.tif"
        tifffile.imwrite(path, np.tile(self.image, (6, 10)))
        q, scan = assistant_plan.inspect(path, dict(rois=None, max_regions=3))
        self.assertEqual(q["samples"], 16)
        self.assertEqual(len(scan["rois"]), 3)
        self.assertLess(scan["coverage_pct"], 20)
        self.assertEqual(scan["pixels"], sum(w * h for x, y, w, h in scan["rois"]))
        assistant_plan.plan(self.session, rois=scan["rois"])

    def test_pause_resume_from_child_and_restart_at_mosaic_checkpoint(self):
        self.grids()
        self.start()
        actual = jobs.stitch_step

        def stop_after_first(p, key, opts):
            actual(p, key, opts)
            raise SystemExit("lost worker")

        with patch("analysis_jobs.stitch_step", stop_after_first), self.assertRaises(SystemExit):
            jobs.run_worker(self.p)
        self.assertTrue(jobs.pending(self.p))
        self.assertEqual(assistant.read(self.p)["current_job"]["status"], "completed")

        def pause_from_child(p, key, opts):
            jobs.control(p, key, "pause")

        with patch("analysis_jobs.stitch_step", pause_from_child):
            jobs.run_worker(self.p)
        job = assistant.read(self.p)
        self.assertEqual(job["status"], "paused")
        self.assertEqual(job["current_job"]["status"], "paused")
        self.assertFalse(jobs.pending(self.p))
        jobs.control(self.p, self.key, "resume")
        jobs.run_worker(self.p)
        self.assertEqual(assistant.read(self.p)["status"], "completed")
        self.assertEqual(len(jobs.recent(self.p, kind="stitch")), 2)
        self.assertEqual(len(list((self.p / "stitched_layers").glob("*/mosaic.tif"))), 2)

    def test_cancel_during_stitch_blocks_publication(self):
        self.grids()
        self.start()
        original = jobs.runs.import_folder

        def intercept(*args, **kwargs):
            jobs.control(self.p, self.key, "cancel")
            return original(*args, **kwargs)

        with patch("analysis_jobs.runs.import_folder", intercept):
            jobs.run_worker(self.p)
        self.assertEqual([x["status"] for x in jobs.recent(self.p)], ["cancelled", "cancelled"])
        with jobs.connection(self.p) as db:
            self.assertFalse(db.execute("SELECT * FROM layers").fetchall())
        with self.assertRaises(ValueError):
            jobs.control(self.p, self.key, "resume")
        self.assertFalse(jobs.pending(self.p))

    def test_bad_alignment_still_scans_poly_and_waits_for_review(self):
        tifffile.imwrite(self.source / "m1" / "raw.tif", np.zeros_like(self.image))
        self.start()
        jobs.run_worker(self.p)
        status = assistant.read(self.p)
        self.assertEqual(status["status"], "paused")
        self.assertFalse(status["report"]["stack"]["ready"])
        self.assertEqual(status["report"]["active"]["regions"], 1)
        self.assertTrue(status["report"]["layers"]["M1"]["quality"]["warnings"])
        self.assertEqual(jobs.recent(self.p, kind="multilayer"), [])
        self.assertIn("Review needed", Path(status["files"]["html"]).read_text(encoding="utf-8"))
        self.assertFalse(jobs.pending(self.p))
        with jobs.connection(self.p) as db:
            self.assertEqual(precision_jobs.status(db, self.p)["revision"], 0)
        jobs.control(self.p, self.key, "resume")
        jobs.run_worker(self.p)
        self.assertEqual(assistant.read(self.p)["status"], "paused")
        self.assertEqual(len(jobs.recent(self.p, kind="active")), 1)

    def test_manual_accept_then_resume_keeps_existing_choice(self):
        rois = [[25, 25, 100, 100], [180, 80, 120, 120]]
        self.start(auto_activate=False, rois=rois)
        jobs.run_worker(self.p)
        r = assistant.read(self.p)
        self.assertEqual(r["status"], "paused")
        proposed = r["report"]["stack"]
        self.assertTrue(proposed["ready"])
        self.assertFalse(proposed["activated_automatically"])
        selected = precision_jobs.select(self.p, proposed["job_id"], 0)
        jobs.control(self.p, self.key, "resume")
        jobs.run_worker(self.p)
        result = assistant.read(self.p)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["report"]["scan"]["pixels"], 24400)
        self.assertEqual([n["roi"] for n in result["report"]["nets"]], rois)
        self.assertEqual(selected["revision"], result["report"]["selected_stack"]["revision"])
        self.assertEqual(len(jobs.recent(self.p, kind="precision")), 1)

    def test_reject_changed_input_and_resume_after_restore(self):
        self.start()
        raw = self.source / "m1" / "raw.tif"
        raw.rename(raw.with_suffix(".bak"))
        jobs.run_worker(self.p)
        failed = assistant.read(self.p)
        self.assertEqual(failed["status"], "failed")
        self.assertIn("inputs changed", failed["error"])
        self.assertEqual(
            json.loads(Path(failed["files"]["json"]).read_text(encoding="utf-8"))["status"],
            "failed",
        )
        raw.with_suffix(".bak").rename(raw)
        jobs.control(self.p, self.key, "resume")
        jobs.run_worker(self.p)
        self.assertEqual(assistant.read(self.p)["status"], "completed")
        self.assertEqual(len(self.session.describe()["layers"]), 2)

    def test_unordered_stitch_is_readable_without_extra_codecs(self):
        for d in self.source.iterdir():
            (d / "raw.tif").unlink()
            for i in (0, 1):
                Image.fromarray((self.image[:, 80 * i : 80 * i + 304] >> 8).astype(np.uint8)).save(
                    d / f"area{i}.png"
                )
        self.start()
        self.assertEqual(self.job["plan"]["layers"][0]["method"], "matching")

        class MockStitcher:
            def component(inner):
                return [0, 1]

            def stitch(inner, frames):
                return cv2.Stitcher_OK, cv2.cvtColor(
                    (self.image >> 8).astype(np.uint8), cv2.COLOR_GRAY2BGR
                )

        with patch("stitching.cv2.Stitcher_create", return_value=MockStitcher()):
            jobs.run_worker(self.p)
        result = assistant.read(self.p)
        self.assertEqual(result["status"], "completed", result["error"])
        self.assertEqual(result["report"]["active"]["bits"], 8)
        self.assertIn("unordered", result["report"]["warnings"][0])

    def test_gui_report_escaped_and_open_after_restart(self):
        app = QApplication.instance() or QApplication([])
        (self.source / "Review & notes").mkdir()
        self.start()
        jobs.run_worker(self.p)
        window = MainWindow()
        window.project = self.p
        dialog = AssistantDialog(window)
        try:
            dialog.show()
            app.processEvents()
            self.assertEqual(dialog.tabs.currentIndex(), 1)
            self.assertEqual(dialog.progress.value(), 1000)
            self.assertTrue(dialog.html.isEnabled() and dialog.stack.isEnabled())
            self.assertTrue(dialog.nets.isEnabled() and dialog.active.isEnabled())
            self.assertEqual(dialog.regions.count(), 1)
            self.assertIn(
                "Review &amp; notes", Path(dialog.data["files"]["html"]).read_text(encoding="utf-8")
            )
        finally:
            dialog.close()
            window.close()
            app.processEvents()
