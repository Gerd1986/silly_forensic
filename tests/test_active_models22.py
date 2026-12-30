"""Project-level checks for local optical models on synthetic images."""

from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "siliconre"))
import active_learning as learning
import active_models as models
import active_scan as scan
import analysis_jobs as jobs
import analysis_store as store
from project_schema import ensure_project_schema


class ActiveModelProjectTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        p = self.project = Path(temp.name)
        self.enterContext(patch("analysis_jobs.launch"))
        raw = np.full((120, 340), 32000, np.uint16)
        od = np.zeros_like(raw, dtype=np.uint8)
        self.rows = []
        for start in (0, 170):
            od[40:80, start+18:start+146] = 255
            for x, w, label in ((53, 6, True), (102, 10, False)):
                raw[18:103, start+x:start+x+w] += 140
                self.rows.append(dict(layer="Poly", x=start+x, y=40, width=w, height=40,
                                      label=label, group=f"image {start}"))
        self.raw = raw
        with closing(sqlite3.connect(p / "project.sqlite3")) as db, db:
            ensure_project_schema(db)
            for name, array in (("Poly", raw), ("OD", od)):
                filename = name + ".tif"
                tifffile.imwrite(p / filename, array, bigtiff=True)
                db.execute("INSERT INTO layers VALUES(?, ?)", (name, filename))
        self.original = (p / "Poly.tif").read_bytes()

    def test_file_import_native_pixels_and_new_revision(self):
        p = self.project
        self.assertEqual(models.status(p), {"available": False})
        path = p / "labelled.json"
        path.write_text(json.dumps(self.rows), encoding="utf-8-sig")
        status = models.train_file(p, path)
        self.assertEqual(models.status(p), status)
        self.assertTrue(status["available"])
        self.assertEqual(status["counts"], dict(total=4, positive=2, negative=2, groups=2))
        self.assertEqual(status["validation"]["tested"], 4)
        self.assertNotIn("weights", status)
        with jobs.connection(p) as db:
            saved = models.latest(db)
            self.assertEqual(saved["revision"], status["revision"])
            self.assertEqual(store.list_records(db), [])
            samples = models._collect(db, p, self.rows)
        for i, row in enumerate(self.rows):
            box = [row[k] for k in ("x", "y", "width", "height")]
            vector = learning.features(self.raw, box, [0, 0, 340, 120], "vertical")
            self.assertEqual(vector, samples[i]["features"])
            self.assertEqual(learning.predict(saved["model"], vector) > 0.5, row["label"])
        for sep in (",", ";"):
            path = p / "labelled.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as out:
                w = csv.DictWriter(out, fieldnames=self.rows[0], delimiter=sep)
                w.writeheader()
                for row in self.rows:
                    w.writerow(dict(row, label="rejected" if row["label"] else "confirmed"))
            newer = models.train_file(p, path)
            self.assertNotEqual(newer["revision"], status["revision"])
            self.assertEqual(newer, models.status(p))
        self.assertEqual((p / "Poly.tif").read_bytes(), self.original)
        with jobs.connection(p) as db:
            fresh = models.latest(db)
        self.assertLess(learning.predict(fresh["model"], samples[0]["features"]), 0.5)
        self.assertGreater(learning.predict(saved["model"], samples[0]["features"]), 0.5)

    def test_invalid_import_preserves_last_good_model(self):
        p = self.project
        prior = models.train_regions(p, self.rows)
        for change in (dict(x=-1), dict(width=0), dict(x=1.5), dict(group=" "),
                       dict(axis="diagonal"), dict(label="unknown"), dict(layer="")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                models.train_regions(p, [dict(self.rows[0], **change), *self.rows[1:]])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            models.train_regions(p, self.rows + [dict(self.rows[1], group="elsewhere")])
        for suffix, value in ((".txt", "foo"), (".json", "{}"), (".csv", "x,y\n5,2\n")):
            path = p / ("invalid" + suffix)
            path.write_text(value, "utf8")
            with self.assertRaises(ValueError):
                models.train_file(p, path)
        self.assertEqual(models.status(p), prior)

    def test_revision_integrity_is_checked_before_use(self):
        p = self.project
        models.train_regions(p, self.rows)
        with jobs.connection(p, True) as db:
            db.execute("UPDATE active_optical_models SET source='unrelated'")
        with self.assertRaisesRegex(ValueError, "checksum"):
            models.status(p)

    def test_worker_pins_model_at_submission_and_never_uses_it_for_selection(self):
        p = self.project
        opts = dict(layer="Poly", active_layer="OD", same_grid=True, pitch=10,
                    rois=[[0, 0, 170, 120], [170, 0, 170, 120]])
        with self.assertRaises(ValueError):
            jobs.submit(p, "active", use_model=True, **opts)
        first = models.train_regions(p, self.rows)
        key1 = jobs.submit(p, "active", use_model=True, **opts)["job_id"]
        second = models.train_regions(p, [dict(t, label=not t["label"]) for t in self.rows])
        key2 = jobs.submit(p, "active", use_model=True, **opts)["job_id"]
        plain = jobs.submit(p, "active", **opts)["job_id"]
        jobs.run_worker(p)
        for key in (key1, key2, plain):
            self.assertEqual(jobs.get(p, key)["status"], "completed")
        for index in range(2):
            baseline, ref = scan.read(p, plain, index)
            self.assertNotIn("model_summary", baseline)
            self.assertFalse(any("ml_score" in c for c in baseline["candidates"]))
            for key, summary, inverted in ((key1, first, False), (key2, second, True)):
                report, data = scan.read(p, key, index)
                self.assertEqual(report["model_summary"], summary)
                self.assertFalse(report["stale"])
                self.assertEqual(baseline["counts"], report["counts"])
                np.testing.assert_array_equal(data["transistors"], ref["transistors"])
                devices = [q for q in report["candidates"] if q["kind"] == "transistor"]
                self.assertEqual(len(devices), 2)
                for d in devices:
                    self.assertEqual(d["status"], "candidate")
                    self.assertEqual(d["ml_score"] > 0.5, (d["box"][2] < 9) != inverted)
                    self.assertNotEqual(d["similarity"]["id"], d["id"])
        self.assertEqual(models.status(p), second)

    def test_training_from_real_review_records_and_changed_sources(self):
        p = self.project
        key = jobs.submit(p, "active", layer="Poly", active_layer="OD", same_grid=True,
                          pitch=10, rois=[[0, 0, 170, 120], [170, 0, 170, 120]])["job_id"]
        jobs.run_worker(p)
        self.assertEqual(jobs.get(p, key)["status"], "completed")
        scan.review(p, key, 0, "A1", "confirmed", "Synthetic area")
        scan.review(p, key, 0, "T1")
        with self.assertRaises(ValueError):
            models.train_reviews(p)
        for region in range(2):
            report, _ = scan.read(p, key, region)
            devices = [q for q in report["candidates"] if q["kind"] == "transistor"]
            self.assertEqual(len(devices), 2)
            for q in devices:
                revision = (q["review"] or {}).get("revision")
                state = "confirmed" if q["box"][2] < 9 else "rejected"
                scan.review(p, key, region, q["id"], state, "Synthetic width class", revision)
        with jobs.connection(p) as db:
            before = store.list_records(db)
        result = models.train_reviews(p)
        self.assertEqual(result["counts"], dict(total=4, groups=2, positive=2, negative=2))
        with jobs.connection(p) as db:
            self.assertEqual(before, store.list_records(db))
        with (p / "Poly.tif").open("ab") as out:
            out.write(b"changed")
        with self.assertRaises(ValueError):
            models.train_reviews(p)
        self.assertEqual(models.status(p), result)

    def test_catalogue_orientation_checksums_and_row_groups(self):
        p = self.project
        # Equivalent patches in opposite row and contact orientations.
        original = np.full((321, 89), 42, dtype=np.uint8)
        for offset in (-67, 93):
            original[160+offset-12:160+offset+12, 45:54] = 74
        records = []
        with zipfile.ZipFile(p / "Referenzen.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for row, name in ((2, "left"), (3, "right")):
                data = (original if row == 2 else original[::-1, ::-1]).tobytes()
                points = [[50, 0], [90, 0]]
                records.append(dict(row=row, f="F1", logic="test", checks=24,
                                    name=name, p=points if row == 2 else points[::-1],
                                    sha=hashlib.sha256(data).hexdigest()))
                z.writestr(name + ".u8", data)
        path = p / "Katalog.json"
        path.write_text(json.dumps(dict(records=records)), "utf8")
        with patch.object(models, "_save", wraps=models._save) as save:
            result = models.train_catalog(p, path)
        self.assertEqual(result["counts"], dict(total=8, positive=4, negative=4, groups=2))
        samples = save.call_args.args[1]
        self.assertEqual([x["features"] for x in samples[:4]], [x["features"] for x in samples[4:]])
        self.assertFalse((p / "left.u8").exists())
        records[0]["sha"] = "0" * 64
        path.write_text(json.dumps(dict(records=records)), "utf8")
        with self.assertRaisesRegex(ValueError, "checksum"):
            models.train_catalog(p, path)
        self.assertEqual(models.status(p), result)


if __name__ == "__main__":
    unittest.main()
