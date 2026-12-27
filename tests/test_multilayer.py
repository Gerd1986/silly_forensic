"""Known geometry, contact controls, review safety and saved desktop drafts."""

import csv
from contextlib import closing
import json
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
from PySide6.QtWidgets import QApplication, QFileDialog, QDialog
import active_scan
import analysis_jobs as jobs
import analysis_store
from app import MainWindow
from layer_alignment import save_alignment
import multilayer_graph as graph
import multilayer_jobs as ml
from multilayer_ui import MultilayerDialog, ScanSetup
import multilayer_view as view
import net_models
import net_variants
import precision_jobs
import reconstruction
from project_schema import ensure_project_schema

LAYERS = ["Poly", "M1", "M2", "M3"]
ROI = [0, 0, 208, 160]


def images():
    a = np.zeros((160, 208), np.uint16)

    def bar(x, y, w, h, level=36000):
        b = a.copy()
        b[y : y + h, x : x + w] = level
        return b

    def spot(x, y):
        b = a.copy()
        cv2.circle(b, (x, y), 3, 65535, -1)
        return b

    m1 = bar(35, 65, 112, 11)
    m1[90:101, 35:155] = 36000
    m2 = bar(127, 27, 11, 101)
    m3 = bar(20, 36, 164, 11)
    for layer in (m1, m2):
        cv2.circle(layer, (132, 70), 5, 65535, -1)
    for layer in (m2, m3):
        cv2.circle(layer, (132, 41), 5, 65535, -1)
    return dict(
        Poly=bar(75, 35, 7, 93, 65535),
        OD=bar(16, 54, 112, 48, 65535),
        Contact=spot(40, 70),
        M1=m1,
        M2=m2,
        M3=m3,
        V12=spot(132, 70),
        V23=spot(132, 41),
    )


def setup(p, inputs):
    with closing(sqlite3.connect(p / "project.sqlite3")) as db, db:
        ensure_project_schema(db)
        for n, b in inputs.items():
            tifffile.imwrite(p / (n + ".tif"), b)
            db.execute("INSERT INTO layers VALUES (?,?)", (n, n + ".tif"))
            if n != "Poly":
                save_alignment(db, "Poly", n, 0, 0)


class MultilayerTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.p = Path(root.name)
        mock = patch("analysis_jobs.launch")
        mock.start()
        self.addCleanup(mock.stop)

    def complete(self, kind="multilayer", **options):
        key = jobs.submit(self.p, kind, **options)["job_id"]
        jobs.run_worker(self.p)
        job = jobs.get(self.p, key)
        self.assertEqual(job["status"], "completed", job.get("error"))
        return key

    def active(self):
        setup(self.p, images())
        return self.complete(
            "active", layer="Poly", active_layer="OD", contact_layer="Contact", rois=[ROI], pitch=12
        )

    def test_device_to_top_metal_with_masks_and_automatic_peaks(self):
        scan = self.active()
        for via, method in [(["", "V12", "V23"], "via_mask"), (None, "paired_peaks")]:
            with self.subTest(via=via):
                key = self.complete(layers=LAYERS, active_job_id=scan, via_masks=via)
                r = ml.read(self.p, key)
                self.assertFalse(r["stale"])
                self.assertFalse(r["electrically_verified"])
                self.assertEqual(r["summary"]["states"], {"proposed": 3})
                self.assertEqual(r["summary"]["nets"], 4)
                self.assertEqual(r["summary"]["multilayer"], 1)
                self.assertEqual(r["summary"]["unassigned_pins"], 0)
                self.assertEqual(len(set(r["devices"][0]["pins"].values())), 3)
                trace = graph.route(r, "T1.A", "L4.1")
                self.assertEqual(trace["components"], ["D.1", "L2.1", "L3.1", "L4.1"])
                self.assertEqual(
                    [s["method"] for s in trace["steps"]], ["contact_mask", method, method]
                )
                self.assertFalse(graph.route(r, "T1.B", "L4.1")["connected"])
                self.assertFalse(graph.route(r, "T1.G", "T1.A")["connected"])
                self.assertFalse(graph.route(r, "L2.2", "L3.1")["connected"])
                im = view.rasters(self.p, r)
                hit = view.locate(r, im, [132, 70])
                self.assertEqual([h["component"] for h in hit], ["L2.1", "L3.1"])
                self.assertEqual({h["net_id"] for h in hit}, {trace["net_id"]})
                meta, frame = view.draw(r, im, link_id="V2.1", window=64)
                self.assertEqual(frame.shape, (64, 64, 3))
                self.assertEqual(meta["roi"][2:], [64, 64])
                with self.assertRaises(ValueError):
                    view.locate(r, im, [208, 160])

    def test_review_undo_concurrency_and_ab_model_invalidation(self):
        scan = self.active()
        key = self.complete(layers=LAYERS, active_job_id=scan)
        sid = net_variants.create(self.p, "A and B", key)["study_id"]
        base, models, err = net_variants.read(self.p, sid)
        self.assertFalse(err)
        self.assertEqual([v["nets"] for v in net_models.compare(base, models)["variants"]], [4, 7])
        self.assertEqual(
            net_variants.preview(self.p, base, base["questions"][1])[1].shape, (160, 208, 3)
        )
        self.assertEqual(ml.read(self.p, key, True)["summary"]["nets"], 7)
        ml.review(self.p, key, "V2.1", "rejected", 0, "No via")
        self.assertTrue(net_variants.read(self.p, sid)[2])
        self.assertFalse(graph.route(ml.read(self.p, key), "T1.A", "L4.1")["connected"])
        with self.assertRaisesRegex(ValueError, "revision"):
            ml.review(self.p, key, "V2.1", "accepted", 0)
        ml.review(self.p, key, "V2.1", "reset", 1)
        self.assertTrue(graph.route(ml.read(self.p, key), "T1.A", "L4.1")["connected"])
        for i, k in enumerate(("V1.1", "V2.1", "V3.1"), 2):
            ml.review(self.p, key, k, "accepted", i)
        r = ml.read(self.p, key, True)
        self.assertTrue(graph.route(r, "L4.1", "T1.A")["connected"])
        self.assertEqual(r["revision"], 5)
        self.assertEqual(r["history"][0]["note"], "No via")
        with jobs.connection(self.p) as db:
            self.assertFalse(ml.evidence(db, LAYERS)["links"])
            self.assertFalse(ml.evidence(db, LAYERS)["contacts"])

    def test_rejected_device_and_od_invalidate_and_exclude(self):
        scan = self.active()
        key = self.complete(layers=LAYERS, active_job_id=scan)
        dev = ml.read(self.p, key)["devices"][0]
        active_scan.review(self.p, scan, 0, dev["id"], "rejected", "Bad gate")
        self.assertIn("Active reviews", ml.read(self.p, key)["stale"])
        with self.assertRaises(ValueError):
            ml.review(self.p, key, "V2.1", "accepted", 0)
        new = self.complete(layers=LAYERS, active_job_id=scan)
        self.assertEqual(ml.read(self.p, new)["devices"], [])
        active_scan.review(self.p, scan, 0, dev["active_id"], "rejected", "Bad OD")
        new = self.complete(layers=LAYERS, active_job_id=scan)
        r = ml.read(self.p, new)
        self.assertFalse(any(c.startswith("D.") for c in r["components"]))
        self.assertEqual(r["links"][0]["state"], "blocked")

    def test_overlap_corner_and_single_pixel_gap_do_not_join(self):
        m = np.zeros((90, 125), np.uint8)
        m[10:20, 10:21] = 190
        m[20:35, 21:31] = 190  # touches diagonally
        m[36:46, 21:31] = 190  # one row of space
        n = np.zeros_like(m)
        n[:, 12:27] = 170
        setup(self.p, {"Poly": m, "M1": 255 - n})
        key = self.complete(layers=LAYERS[:2], roi=[0, 0, 125, 90], polarities=["bright", "dark"])
        r = ml.read(self.p, key)
        self.assertEqual(r["summary"]["nets"], 4)
        self.assertEqual(r["summary"]["border_nets"], 1)
        self.assertEqual(r["links"], [])
        self.assertTrue(all(info["bits"] == 8 for info in r["layer_info"]))
        self.assertEqual(r["layer_info"][0]["components"], 3)

    def test_dense_vias_are_independent_and_no_landing_is_blocked(self):
        m = np.zeros((80, 80), np.uint8)
        m[10:70, 20:60] = 255
        mask = np.zeros_like(m)
        mask[30, 30] = mask[30, 33] = mask[75, 75] = 255
        setup(self.p, {"Poly": m, "M1": m, "Via": mask})
        key = self.complete(layers=LAYERS[:2], roi=[0, 0, 80, 80], via_masks=["Via"], tolerance=5)
        r = ml.read(self.p, key)
        self.assertEqual(r["summary"]["states"], {"proposed": 2, "blocked": 1})
        with self.assertRaisesRegex(ValueError, "Blocked"):
            ml.review(self.p, key, "V1.3", "accepted", 0)
        ml.review(self.p, key, "V1.1", "rejected", 0)
        self.assertEqual(ml.read(self.p, key)["summary"]["nets"], 1)
        ml.review(self.p, key, "V1.2", "rejected", 1)
        self.assertEqual(ml.read(self.p, key)["summary"]["nets"], 2)

    def test_ambiguous_nearby_track_and_rejection_veto(self):
        m = np.zeros((80, 80), np.uint8)
        m[10:70, 20:31] = 255
        m[10:70, 32:41] = 255
        other = np.zeros_like(m)
        other[20:60, 10:60] = 255
        mask = np.zeros_like(m)
        cv2.circle(mask, (30, 30), 3, 255, -1)
        setup(self.p, {"Poly": m, "M1": other, "Via": mask})
        opts = dict(layers=LAYERS[:2], roi=[0, 0, 80, 80], via_masks=["Via"])
        key = self.complete(**opts)
        r = ml.read(self.p, key)
        self.assertEqual(r["summary"]["states"], {"open": 1})
        self.assertIn("multiple conductors", r["links"][0]["issues"])
        self.assertEqual(r["summary"]["nets"], 3)
        with jobs.connection(self.p, True) as db:
            analysis_store.save_evidence(
                db,
                "contact",
                [dict(layer=n, points=[[30, 30]]) for n in LAYERS[:2]],
                status="rejected",
                note="False site",
            )
        self.assertTrue(ml.read(self.p, key)["stale"])
        key = self.complete(**opts)
        r = ml.read(self.p, key)
        self.assertEqual(r["summary"]["states"], {"blocked": 1})
        self.assertIn("rejected in project", r["links"][0]["issues"])

    def test_project_via_pair_and_single_candidate_never_edit_project(self):
        setup(self.p, images())
        with jobs.connection(self.p, True) as db:
            reconstruction.ensure_schema(db)
            db.executemany(
                "INSERT INTO via_candidates VALUES (?,?,?,?,?,?)",
                [
                    (1, "M2", 132, 70, 2, "accepted"),
                    (2, "M1", 132, 70, 2, "accepted"),
                    (3, "M2", 132, 95, 2, "candidate"),
                ],
            )
            reconstruction.connect_vias(db, 1, 2)
            original = ml.evidence(db, ["M1", "M2"])
        key = self.complete(layers=["M1", "M2"], roi=ROI, auto_spots=False)
        r = ml.read(self.p, key)
        pair, single = r["links"]
        self.assertEqual(pair["evidence"]["kind"], "accepted_pair")
        self.assertEqual(pair["evidence"]["via_ids"], [2, 1])
        self.assertEqual(single["state"], "open")
        self.assertEqual(r["summary"]["enabled"], 1)
        ml.review(self.p, key, pair["id"], "rejected", 0)
        self.assertEqual(ml.read(self.p, key)["summary"]["enabled"], 0)
        with jobs.connection(self.p) as db:
            self.assertEqual(ml.evidence(db, ["M1", "M2"]), original)

    def test_confirmed_contact_still_requires_registration_within_tolerance(self):
        setup(self.p, images())
        with jobs.connection(self.p, True) as db:
            analysis_store.save_evidence(
                db,
                "contact",
                [
                    dict(layer="M1", points=[[125, 70]]),
                    dict(layer="M2", points=[[132, 70]]),
                ],
                status="confirmed",
                note="source marks",
            )
        key = self.complete(layers=["M1", "M2"], roi=ROI, auto_spots=False)
        r = ml.read(self.p, key)
        self.assertEqual(r["summary"]["states"], {"blocked": 1})
        self.assertIn("outside tolerance", r["links"][0]["issues"])
        self.assertEqual(r["summary"]["nets"], 3)

    def test_partial_coverage_and_changed_transforms_keep_snapshot(self):
        data = images()
        setup(
            self.p, {"Poly": data["M1"], "M1": np.roll(data["M2"], 7, axis=1), "Via": data["V12"]}
        )
        with jobs.connection(self.p, True) as db:
            save_alignment(db, "Poly", "M1", -7.15, 0)
        key = self.complete(layers=LAYERS[:2], roi=ROI, via_masks=["Via"])
        r = ml.read(self.p, key)
        self.assertEqual(r["summary"]["enabled"], 1)
        self.assertLess(r["layer_info"][1]["coverage"], 1)
        self.assertAlmostEqual(r["links"][0]["source_xy"][1][0], 139.65)
        with jobs.connection(self.p, True) as db:
            save_alignment(db, "Poly", "M1", 0, 0)
        old = ml.read(self.p, key)
        self.assertTrue(old["stale"])
        self.assertEqual(view.draw(old, view.rasters(self.p, old))[1].shape, (160, 208, 3))
        with self.assertRaises(ValueError):
            ml.review(self.p, key, "V1.1", "accepted", 0)
        with self.assertRaises(ValueError):
            net_variants.create(self.p, "stale", key)

    def test_precision_stack_selection_and_withdrawal(self):
        rng = np.random.default_rng(42)
        image = cv2.GaussianBlur(
            rng.integers(31000, 33000, (320, 384), dtype=np.uint16), (0, 0), 1.6
        )
        image[100:120, 60:180] = 56000
        setup(self.p, {"Poly": image, "M1": np.roll(image, 5, axis=1)})
        pr = self.complete("precision", reference="Poly", layers=["M1"], density=6)
        precision_jobs.select(self.p, pr, 0)
        key = self.complete(
            layers=LAYERS[:2], roi=[20, 60, 200, 112], levels=[45000, 45000], auto_spots=False
        )
        r = ml.read(self.p, key)
        self.assertTrue(r["settings"]["registration"]["M1"]["precision"])
        self.assertEqual(r["summary"]["components"], 2)
        self.assertEqual(len(view.locate(r, view.rasters(self.p, r), [61, 111])), 2)
        self.assertEqual(r["links"], [])
        precision_jobs.select(self.p, "", 1)
        self.assertTrue(ml.read(self.p, key)["stale"])

    def test_job_checkpoint_and_resume(self):
        setup(self.p, images())
        key = jobs.submit(self.p, ml.KIND, layers=LAYERS, roi=ROI)["job_id"]
        step = ml.step

        def pause(*args):
            step(*args)
            jobs.control(self.p, key, "pause")

        with patch.object(ml, "step", pause):
            jobs.run_worker(self.p)
        self.assertEqual(jobs.get(self.p, key)["done"], 1)
        jobs.control(self.p, key, "resume")
        jobs.run_worker(self.p)
        self.assertEqual(jobs.get(self.p, key)["done"], 8)
        self.assertEqual(ml.read(self.p, key)["summary"]["enabled"], 2)

    def test_invalid_inputs(self):
        setup(self.p, images())
        for arg in (
            {"layers": ["M1", "M3"]},
            {"layers": ["Poly", "M2"]},
            {"layers": ["Poly", "Poly"]},
            {"layers": ["M1"]},
            {"roi": [0, 0, 3, 155]},
            {"levels": [0]},
            {"via_masks": ["M1"]},
            {"via_masks": ["V12", "V12"]},
            {"tolerance": 0},
            {"polarities": ["foo", "bar"]},
        ):
            with self.subTest(arg=arg), self.assertRaises(ValueError):
                jobs.submit(self.p, ml.KIND, **dict(dict(roi=ROI, layers=LAYERS[:2]), **arg))

    def test_desktop_filter_review_inspect_trace_export(self):
        app = QApplication.instance() or QApplication([])
        active = self.active()
        key = self.complete(layers=LAYERS, active_job_id=active)
        w = MainWindow()
        w.project = self.p
        w.current_layer = "Poly"
        dlg = MultilayerDialog(w, key)
        try:
            setup_dlg = ScanSetup(dlg, active)
            self.assertEqual([r[0].currentText() for r in setup_dlg.rows[:4]], LAYERS)
            self.assertFalse(setup_dlg.coords[0].isEnabled())
            setup_dlg.close()
            dlg.show()
            app.processEvents()
            dlg.tabs.setCurrentIndex(1)
            dlg.sites.selectRow(1)
            self.assertEqual(dlg.link_id, "V2.1")
            with patch.object(QDialog, "exec", return_value=0):
                dlg.inspect()
                dlg.study()
            self.assertEqual(net_variants.recent(self.p)[0]["source"], "multilayer")
            dlg.note.setText("confirmed in crop")
            dlg.review("accepted")
            dlg.only.setChecked(True)
            dlg.start_pin.setText("T1.A")
            dlg.end_pin.setText("L4.1")
            dlg.trace()
            self.assertIn("No path", dlg.path.text())
            dlg.only.setChecked(False)
            dlg.trace()
            self.assertIn("V3.1", dlg.path.text())
            for ext in (".json", ".csv"):
                name = self.p / ("export" + ext)
                with patch.object(QFileDialog, "getSaveFileName", return_value=(str(name), "")):
                    dlg.export()
                with name.open(encoding="utf-8-sig", newline="") as stream:
                    if ext == ".json":
                        self.assertEqual(json.load(stream)["history"][0]["actor"], "GUI")
                    else:
                        self.assertEqual(len(list(csv.DictReader(stream))), 4)
        finally:
            dlg.close()
            w.close()
