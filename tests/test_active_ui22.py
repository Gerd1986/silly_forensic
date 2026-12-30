"""Optical diagnostics, read-only review and local model controls."""
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "siliconre"))

import numpy as np
from PySide6.QtWidgets import QApplication, QGraphicsPathItem, QWidget

import active_detection
import active_models
from active_review_ui import TrainingDialog
from active_ui import ActiveDialog
from project_schema import ensure_project_schema


class ScannerUi22(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.project = Path(temp.name)
        db = sqlite3.connect(self.project / "project.sqlite3")
        with db:
            ensure_project_schema(db)
        db.close()
        self.window = QWidget()
        self.window.project = self.project
        self.window.current_layer = ""
        self.addCleanup(self.window.close)

    def scanner(self):
        dialog = ActiveDialog(self.window)
        self.addCleanup(dialog.close)
        image = np.full((120, 170), 20, dtype=np.uint8)
        image[40:80, 18:146] = 55
        image[18:103, 53:59] = image[18:103, 102:108] = 155
        report, maps = active_detection.analyze(image, [17, 26, 170, 120], pitch=10)
        report.update(
            stale=False, layer="Poly", bits=8, parameters={"pitch": 10},
            rejections=[
                dict(id="R1", kind="transistor", box=[18, 30, 7, 8], axis="horizontal",
                     reason="short_line", metrics={"rows": 2}, ml_score=0.25),
                dict(id="R2", kind="active", box=[26, 42, 5, 5], axis="",
                     reason="small_area", metrics={"area": 25}),
            ],
            rejection_counts={"short_line": 1, "small_area": 1},
            finger_groups=[dict(id="G1", members=["T1", "T2"], axis="vertical", box=[70, 66, 55, 40])],
            merged_regions=[dict(id="A1", box=[35, 66, 128, 40], reason="narrow_bridge",
                                 parts=2, erosion_px=3)],
        )
        self.assertEqual(report["counts"]["transistors"], 2)
        report["candidates"][0].update(
            confidence=0.87, finger_group="G1", ml_score=0.64,
            similarity={"id": "T2", "score": 0.912, "orientation": "mirror"},
        )
        dialog.report, dialog.maps = report, maps
        dialog.about()
        dialog.draw()
        dialog.populate()
        dialog.show()
        self.app.processEvents()
        return dialog

    def test_submit_opt_in_and_review_overlays(self):
        dialog = self.scanner()
        self.assertTrue(dialog.adaptive.isChecked())
        self.assertFalse(dialog.use_model.isChecked())
        dialog.use_model.setChecked(True)
        with patch("active_ui.jobs.submit", return_value={"job_id": "j"}) as submit, patch.object(
            dialog, "reload"
        ):
            dialog.start()
            self.assertTrue(submit.call_args.kwargs["adaptive"])
            self.assertTrue(submit.call_args.kwargs["use_model"])
        details = dialog.details.toPlainText()
        for value in ("87%", "64%", "G1", "mirror", "0.912"):
            self.assertIn(value, details)
            self.assertIn(value, dialog.items.item(0).toolTip())
        dialog.filter.setCurrentText("Finger groups")
        self.assertIn("T1, T2", dialog.details.toPlainText())
        def paths():
            return [x for x in dialog.view.scene().items() if isinstance(x, QGraphicsPathItem)]
        self.assertTrue(paths())
        dialog.centerline.setChecked(False)
        self.assertFalse(paths())
        dialog.filter.setCurrentText("Merged regions")
        dialog.toggles["merged"].setChecked(True)
        self.assertIn("2 cores", dialog.details.toPlainText())
        with patch("active_ui.scan.review") as save:
            dialog.save()
            dialog.filter.setCurrentText("Rejected")
            dialog.toggles["rejected"].setChecked(True)
            self.assertEqual(dialog.items.count(), 2)
            self.assertIn("25%", dialog.details.toPlainText())
            self.assertIn("25%", dialog.items.item(0).toolTip())
            dialog.pick(28, 43)
            self.assertEqual(dialog.current()["id"], "R2")
            dialog.zoom()
            self.assertIn("area  25", dialog.details.toPlainText())
            dialog.reason.setCurrentIndex(dialog.reason.findData("short_line"))
            self.assertEqual(dialog.items.count(), 1)
            self.assertFalse(dialog.save_button.isEnabled())
            dialog.save()
            save.assert_not_called()
        dialog.filter.setCurrentText("Transistor")
        self.assertTrue(dialog.save_button.isEnabled())
        dialog.report["stale"] = True
        dialog.select()
        self.assertFalse(dialog.save_button.isEnabled())

    def test_previous_scan_without_optical_details(self):
        dialog = self.scanner()
        for name in ("rejection_counts", "well_method", "finger_groups", "merged_regions", "rejections"):
            dialog.report.pop(name, None)
        for key in ("merged", "rejected"):
            dialog.maps.pop(key, None)
        for c in dialog.report["candidates"]:
            for key in ("centerline", "confidence", "similarity", "ml_score", "finger_group"):
                c.pop(key, None)
        dialog.about()
        dialog.filter.setCurrentText("Rejected")
        self.assertEqual(dialog.items.count(), 0)
        dialog.draw()
        dialog.filter.setCurrentText("Transistor")
        self.assertEqual(dialog.items.count(), 2)
        self.assertFalse(dialog.toggles["merged"].isEnabled())

    def test_background_trainer_and_failure(self):
        dialog = TrainingDialog(self.window, self.project)
        self.addCleanup(dialog.close)
        dialog.show()
        self.assertIn("No trained model", dialog.summary.toPlainText())
        self.assertFalse(active_models.status(self.project)["available"])

        def wait_finished():
            deadline = time.monotonic() + 5
            while dialog.worker is not None and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.005)
            self.assertIsNone(dialog.worker)

        dialog.source.setCurrentIndex(1)
        dialog.start_training()
        self.assertIsNone(dialog.worker)
        dialog.path.setText(str(self.project / "missing.csv"))
        dialog.start_training()
        wait_finished()
        self.assertIn("failed", dialog.message.text())
        self.assertTrue(dialog.train.isEnabled())

        threads = []
        def training(project, path):
            threads.append(threading.get_ident())
            return dict(
                source="Provisional", available=True,
                validation=dict(balanced_accuracy=0.75, tested=4, folds=2),
            )

        dialog.source.setCurrentIndex(2)
        dialog.path.setText("Katalog.json")
        with patch("active_models.train_catalog", side_effect=training) as train:
            dialog.start_training()
            dialog.reject()
            self.assertTrue(dialog.isVisible())
            wait_finished()
            train.assert_called_once_with(self.project, "Katalog.json")
        self.assertNotEqual(threads[0], threading.get_ident())
        self.assertIn("75.0%", dialog.summary.toPlainText())
        self.assertIn("saved", dialog.message.text())

