"""Regression cases for sub-byte contrast in uint16 acquisition data."""

from contextlib import closing
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

import cv2
import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "siliconre"))
import cell_library as cells
from mos_detection import detect_mos_candidates
from roi_reader import read_gray_roi
from trace_paths import extract_paths
from traces import detect_traces
from vias import detect_via_candidates


class NativeDetectionTests(unittest.TestCase):
    def test_sub_byte_contrast(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p, q = root / "P.tif", root / "A.tif"
            a = np.full((64, 64), 32000, np.uint16)
            a[27:37, 7:57] = 32040
            tifffile.imwrite(p, a, bigtiff=True)
            tifffile.imwrite(q, a.T.copy())
            roi = [0, 0, 64, 64]
            np.testing.assert_array_equal(read_gray_roi(p, roi), a)
            for threshold in (0, 32020):
                self.assertEqual(detect_traces(p, roi, threshold)[0]["area"], 500)
                paths = extract_paths(p, roi, threshold)
                self.assertEqual((paths["source_bits"], len(paths["paths"])), (16, 1))
                self.assertEqual(
                    detect_mos_candidates(p, q, roi, threshold=threshold)[0]["area"], 100
                )
            np.testing.assert_array_equal(tifffile.imread(p), a)
            a.fill(32000)
            cv2.circle(a, (30, 32), 8, 32040, -1)
            tifffile.imwrite(q, a)
            self.assertTrue(any(abs(x["x"] - 30) < 1 for x in detect_via_candidates(q, roi)))
            tifffile.imwrite(q, np.zeros_like(a, dtype=np.uint8))
            with self.assertRaises(ValueError):
                extract_paths(q, roi, threshold=300)

    def test_search_does_not_quantize_faint_template(self):
        with tempfile.TemporaryDirectory() as d, closing(sqlite3.connect(":memory:")) as db:
            p = Path(d) / "test.tif"
            a = np.random.default_rng(16).integers(32000, 32008, (64, 120), dtype=np.uint16)
            a[30:50, 70:90] = a[4:24, 5:25][:, ::-1]
            tifffile.imwrite(p, a)
            db.execute("CREATE TABLE layers(name TEXT,path TEXT)")
            db.execute("INSERT INTO layers VALUES('p',?)", (str(p),))
            t = cells.save_template(db, Path(d), "faint", "p", ["p"], [5, 4, 20, 20], {})
            self.assertEqual(t["sample_bits"], {"p": 16})
            j = cells.start_search(db, Path(d), t["id"], threshold=0.98)
            cells.advance(db, Path(d), j["id"], j["revision"])
            h = cells.hits(db, j["id"])
            self.assertEqual([(i["roi"], i["orientation"]) for i in h], [([70, 30, 20, 20], "MX")])
            self.assertGreater(np.ptp(cells.compare(db, Path(d), h[0]["id"])[1][1][1]), 200)
