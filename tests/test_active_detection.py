"""Known synthetic geometries, project persistence and desktop review."""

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
import active_detection as detector
import active_scan as scan
from active_ui import ActiveDialog
from analysis_job_ui import AnalysisJobsDialog
import analysis_jobs as jobs
import analysis_store as store
from app import MainWindow
from project_schema import ensure_project_schema
import stack_model as stack


def masks():
    od = np.zeros((120, 170), np.uint8)
    od[40:80, 18:146] = 255
    line = np.zeros_like(od)
    line[18:103, 53:59] = 255
    line[18:103, 102:108] = 255
    holes = np.zeros_like(od)
    holes[57:63, 33:39] = 255
    holes[57:63, 74:80] = 255
    well = np.zeros_like(od)
    well[20:100, :88] = 255
    return line, od, holes, well


def cell():
    line, od, _, _ = masks()
    raw = np.where(od, 55, 20).astype(np.uint8)
    raw[line > 0] = 155
    return raw


def run_image(raw, **kwargs):
    return detector.analyze(raw, [13, 17, raw.shape[1], raw.shape[0]], pitch=10, **kwargs)


def source(a):
    return a.astype(np.float32), np.ones(a.shape, bool)


class ActiveGeometryTests(unittest.TestCase):
    def test_inferred_both_axes_and_polarities(self):
        for raw in (cell(), 255 - cell()):
            for axis in (0, 1):
                with self.subTest(axis=axis, background=raw[0, 0]):
                    r, m = run_image(raw.T if axis else raw)
                    self.assertEqual(r["counts"], dict(active=1, transistors=2, wells=0))
                    devices = r["candidates"][:2]
                    self.assertEqual([d["active_id"] for d in devices], ["A1", "A1"])
                    self.assertEqual(devices[0]["axis"], "horizontal" if axis else "vertical")
                    self.assertEqual(
                        devices[0]["box"], [53, 70, 40, 6] if axis else [66, 57, 6, 40]
                    )
                    self.assertTrue(all(c["status"] == "candidate" for c in r["candidates"]))
                    self.assertEqual(m["transistors"].sum(), 480)
                    self.assertEqual(detector.overlay(m).shape, (*m["gray"].shape, 3))
                    self.assertTrue(np.all(detector.overlay(m, [])[:, :, 0] == m["gray"]))
                    json.dumps(r, allow_nan=False)

    def test_native_weak_step_and_noisy_image(self):
        line, od, _, _ = masks()
        raw = np.full(line.shape, 32000, np.uint16)
        raw[od > 0] += 4
        raw[line > 0] += 12
        r, m = run_image(raw)
        self.assertEqual(r["counts"]["transistors"], 2)
        self.assertGreater(r["active_threshold"]["level"], 32000)
        self.assertLess(r["active_threshold"]["level"], 32004)
        self.assertGreater(float(m["field_native"].max()), 32003)
        noisy = np.clip(cell() + np.random.default_rng(42).normal(0, 6, raw.shape), 0, 255)
        self.assertEqual(run_image(noisy)[0]["counts"]["transistors"], 2)
        self.assertEqual(run_image(raw, min_delta=30)[0]["counts"]["transistors"], 0)

    def test_registered_masks_keep_well_and_contact_evidence_separate(self):
        line, od, holes, well = masks()
        r, m = run_image(
            line, aux=dict(active=source(od), contacts=source(holes), wells=source(well))
        )
        self.assertEqual(r["counts"], dict(active=1, transistors=2, wells=1))
        a, b = r["candidates"][:2]
        self.assertEqual([a["contact_sides"], b["contact_sides"]], [2, 1])
        self.assertEqual(a["well_ids"], ["W1"])
        self.assertEqual(b["well_ids"], [])
        self.assertEqual(a["device_type"], "unknown")
        self.assertTrue(np.array_equal(m["active"], od > 0))
        self.assertTrue(np.array_equal(m["wells"], well > 0))
        self.assertFalse(run_image(line, aux=dict(wells=source(well)))[0]["counts"]["transistors"])

    def test_contacts_do_not_turn_into_gates(self):
        raw = cell()
        raw[masks()[2] > 0] = 255
        r, m = run_image(raw)
        self.assertEqual(r["counts"]["transistors"], 2)
        self.assertEqual(r["candidates"][0]["contact_sides"], 2)
        self.assertFalse(np.any(m["contacts"] & m["transistors"]))

    def test_stubs_one_sided_overlap_and_unobserved_ends(self):
        line, od, _, _ = masks()
        line[68:] = 0
        self.assertEqual(
            run_image(line, aux=dict(active=source(od)))[0]["counts"]["transistors"], 0
        )
        line[:] = 0
        line[10:105, 14:21] = 255
        self.assertEqual(
            run_image(line, aux=dict(active=source(od)))[0]["counts"]["transistors"], 0
        )
        line = masks()[0]
        cover = np.ones_like(line, bool)
        cover[:49] = False
        r, _ = run_image(line, aux=dict(active=(od, cover)))
        self.assertEqual(r["counts"]["transistors"], 0)
        self.assertIn("Partial active", r["warnings"][0])

    def test_flat_noise_and_isolated_masks(self):
        for raw in (
            np.zeros((96, 96), np.uint16),
            np.full((90, 135), 65000, np.uint16),
            np.random.default_rng(0).normal(180, 5, (170, 140)),
            (masks()[1] > 0).astype(np.uint16) * 40 + 32000,
            masks()[0],
            masks()[2],
        ):
            r, _ = run_image(raw)
            self.assertEqual(r["counts"]["transistors"], 0)
            self.assertEqual(r["counts"]["active"], 0)

    def test_explicit_native_cutoffs(self):
        raw = cell().astype(np.uint16) + 49000
        r, _ = run_image(raw, poly_level=49100, active_level=49038, active_polarity="bright")
        self.assertEqual(r["counts"]["transistors"], 2)
        self.assertEqual(r["active_threshold"]["level"], 49038)
        self.assertEqual(r["poly_detection"]["level"], 49100)


class ActiveProjectTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.p = p = Path(temp.name)
        self.launch = self.enterContext(patch("analysis_jobs.launch"))
        with closing(sqlite3.connect(p / "project.sqlite3")) as db, db:
            ensure_project_schema(db)
            images = dict(zip(("Lines", "OD", "Contacts", "Well"), masks()))
            images.update(
                Poly=np.hstack([cell(), cell(), cell()]), Shifted=np.roll(images["OD"], 9, axis=1)
            )
            for name, a in images.items():
                filename = name + ".tif"
                tifffile.imwrite(p / filename, a, bigtiff=True)
                db.execute("INSERT INTO layers VALUES(?,?)", (name, filename))
        self.rois = [[i * 170, 0, 170, 120] for i in range(3)]

    def submit(self, **kwargs):
        data = dict(layer="Poly", rois=self.rois, pitch=10)
        data.update(kwargs)
        return jobs.submit(self.p, "active", **data)["job_id"]

    def test_worker_checkpoints_and_live_partial_pages(self):
        key = self.submit()
        real = scan.step

        def step(p, r, opts):
            real(p, r, opts)
            jobs.control(p, key, "pause")

        with patch("active_scan.step", side_effect=step):
            jobs.run_worker(self.p)
        self.assertEqual(jobs.get(self.p, key)["done"], 1)
        self.assertEqual(scan.read(self.p, key)[0]["counts"]["transistors"], 2)
        with self.assertRaises(ValueError):
            scan.read(self.p, key, 1)
        jobs.control(self.p, key, "resume")
        jobs.run_worker(self.p)
        result = jobs.get(self.p, key)["result"]
        self.assertEqual(result, dict(active=3, transistors=6, wells=0, regions=3, bits=8))
        r, _ = scan.read(self.p, key, 2)
        self.assertEqual(r["candidates"][0]["box"], [393, 40, 6, 40])
        self.assertEqual(jobs.recent(self.p, kind="active")[0]["job_id"], key)

    def test_explicit_alignment_and_grid_guard(self):
        with self.assertRaisesRegex(ValueError, "No fitted path"):
            self.submit(layer="Lines", active_layer="OD", rois=self.rois[:1])
        with self.assertRaisesRegex(ValueError, "same dimensions"):
            self.submit(active_layer="OD", same_grid=True)
        key = self.submit(
            layer="Lines",
            active_layer="OD",
            contact_layer="Contacts",
            well_layer="Well",
            same_grid=True,
            rois=self.rois[:1],
        )
        with jobs.connection(self.p, True) as db:
            for x in (10, 110):
                stack.save_anchor(db, self.p, "Shifted", [x + 9, 10], "Lines", [x, 10])
        moved = self.submit(layer="Lines", active_layer="Shifted", rois=self.rois[:1])
        jobs.run_worker(self.p)
        r, m = scan.read(self.p, key)
        self.assertEqual(r["counts"]["wells"], 1)
        self.assertEqual(r["candidates"][0]["contact_sides"], 2)
        aligned, mm = scan.read(self.p, moved)
        self.assertTrue(np.array_equal(m["active"], mm["active"]))
        self.assertAlmostEqual(aligned["source_to_poly"]["Shifted"][0][2], -9)
        self.assertLess(aligned["coverage"]["active"], 1)

    def test_family_with_identity_anchor(self):
        key = jobs.submit(self.p, "consensus", layer="Poly", rois=self.rois, pitch=10)["job_id"]
        jobs.run_worker(self.p)
        self.assertEqual(jobs.get(self.p, key)["status"], "completed")
        median = self.submit(rois=None, family_job_id=key)
        jobs.run_worker(self.p)
        r, m = scan.read(self.p, median)
        self.assertEqual(r["family_job_id"], key)
        self.assertEqual(r["roi"], self.rois[0])
        self.assertEqual(r["counts"]["transistors"], 2)
        self.assertTrue(m["median_valid"].all())
        with self.assertRaises(ValueError):
            self.submit(family_job_id=key)
        with self.assertRaises(ValueError):
            self.submit(rois=None, family_job_id=key, layer="Lines")

    def test_input_validation(self):
        for opts in (
            dict(pitch=0),
            dict(pitch=501),
            dict(min_delta=float("nan")),
            dict(min_area=-3),
            dict(active_layer="Poly"),
            dict(rois=[[0, 0, 20, 7]]),
            dict(rois=[[0, 0, 1000, 90]]),
            dict(poly_level=256),
            dict(active_level=-1),
            dict(active_polarity="neon"),
            dict(rois=self.rois * 86),
        ):
            with self.subTest(opts=str(opts)[:50]), self.assertRaises(ValueError):
                self.submit(**opts)
        self.assertEqual(jobs.recent(self.p), [])

    def test_review_uses_same_resolved_project_path_as_worker(self):
        # The GUI can hold a different spelling of the same Windows directory.
        # Relative layer paths must produce the same source stamps in both processes.
        key = self.submit()
        jobs.run_worker(self.p)
        alias = self.p / ".." / self.p.name
        self.assertFalse(scan.read(alias, key)[0]["stale"])
        record = scan.review(alias, key, 0, "T1")
        self.assertEqual(record["status"], "candidate")

    def test_changed_source_blocks_results_and_review(self):
        key = self.submit(rois=self.rois[:1])
        jobs.run_worker(self.p)
        pending = self.submit()
        with (self.p / "Poly.tif").open("ab") as f:
            f.write(b"changed")
        jobs.run_worker(self.p)
        self.assertEqual(jobs.get(self.p, pending)["status"], "failed")
        self.assertTrue(scan.read(self.p, key)[0]["stale"])
        with self.assertRaisesRegex(ValueError, "changed"):
            scan.review(self.p, key, 0, "T1")

    def test_review_is_explicit_versioned_evidence(self):
        key = self.submit()
        jobs.run_worker(self.p)
        with jobs.connection(self.p) as db:
            self.assertEqual(store.list_records(db), [])
        with self.assertRaises(ValueError):
            scan.review(self.p, key, 0, "T1", "confirmed")
        a = scan.review(self.p, key, 0, "T1")
        self.assertEqual(a["geometry"][0]["layer"], "Poly")
        with self.assertRaisesRegex(ValueError, "Stale"):
            scan.review(self.p, key, 0, "T1")
        b = scan.review(self.p, key, 0, "T1", "rejected", "Not supported by OD", a["revision"])
        self.assertEqual(b["id"], a["id"])
        self.assertEqual(
            scan.read(self.p, key, 0)[0]["candidates"][0]["review"]["status"], "rejected"
        )
        self.assertIsNone(scan.read(self.p, key, 1)[0]["candidates"][0]["review"])
        with jobs.connection(self.p, True) as db:
            self.assertEqual(len(store.list_records(db)), 1)
            self.assertFalse(stack.exists(db, "mos_devices"))
            store.undo_redo(db)
        self.assertEqual(
            scan.read(self.p, key)[0]["candidates"][0]["review"]["status"], "candidate"
        )

    def test_desktop_open_filter_zoom_review_export(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow()
        window.project = self.p
        key = self.submit()
        jobs.run_worker(self.p)
        dialog = ActiveDialog(window, key)
        queue = AnalysisJobsDialog(window)
        try:
            dialog.show()
            app.processEvents()
            self.assertEqual(queue.open_button.text(), "Open detection")
            self.assertIn("6 transistor", queue.description.toPlainText())
            dialog.index.setValue(2)
            self.assertEqual(dialog.report["index"], 1)
            dialog.pick(275.0, 62.0)
            self.assertEqual(dialog.current()["id"], "T2")
            dialog.zoom()
            dialog.base.setCurrentIndex(1)
            self.assertFalse(dialog.view.auto_fit)
            dialog.toggles["active"].setChecked(False)
            dialog.status.setCurrentText("confirmed")
            dialog.note.setText("Reviewed two diffusion edges")
            dialog.save()
            self.assertEqual(dialog.current()["review"]["status"], "confirmed")
            dialog.filter.setCurrentText("Active")
            self.assertEqual(dialog.items.count(), 1)
            for ext in ("json", "png", "npz"):
                filename = self.p / ("od." + ext)
                with patch(
                    "active_ui.QFileDialog.getSaveFileName", return_value=(str(filename), "")
                ):
                    dialog.export()
                self.assertGreater(filename.stat().st_size, 100)
            with np.load(self.p / "od.npz", allow_pickle=False) as data:
                self.assertEqual(data["active"].shape, (120, 170))
            self.assertEqual(json.loads((self.p / "od.json").read_text())["index"], 1)
            dialog.filter.setCurrentIndex(0)
            dialog.poly.setCurrentText("Poly")
            for c, v in zip(dialog.coords, self.rois[0]):
                c.setValue(v)
            dialog.pitch.setValue(10)
            dialog.start()
            jobs.run_worker(self.p)
            dialog.poll()
            self.assertEqual(dialog.report["counts"]["transistors"], 2)
        finally:
            dialog.close()
            queue.close()
            window.close()


if __name__ == "__main__":
    unittest.main()
