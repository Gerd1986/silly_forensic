"""Optical-only synthetic fixtures for adaptive detection and rejection diagnostics."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "siliconre"))
import active_detection as detector


def src(a):
    return a, np.ones_like(a, bool)


def analyze(img, **kw):
    result, maps = detector.analyze(img, [101, 203, *img.shape[::-1]], pitch=10, **kw)
    json.dumps(result, allow_nan=False)
    return result, maps


def cell():
    raw = np.full((120, 170), 20, np.float32)
    raw[40:80, 18:146] = 55
    raw[18:103, 53:59] = 155
    raw[18:103, 102:108] = 155
    return raw


class Geometry22Tests(unittest.TestCase):
    def test_native_ramp_and_explicit_levels(self):
        image = cell() + np.arange(170)*.66
        for a in [image, image.T, image + 42000]:
            r, _ = analyze(a, adaptive=True)
            self.assertEqual(r["counts"]["transistors"], 2)
            self.assertIn("local_ranges", r["poly_detection"])
            self.assertIn("local_range", r["active_threshold"])
        r, _ = analyze(cell(), adaptive=True, poly_level=110, active_level=44)
        self.assertEqual(r["poly_detection"]["level"], 110)
        self.assertEqual(r["active_threshold"]["level"], 44)
        self.assertNotIn("local_range", r["active_threshold"])
        r, _ = analyze(cell(), adaptive=True, min_delta=500)
        self.assertEqual(r["counts"]["transistors"], 0)

    def test_broad_hints_do_not_override_registered_wells(self):
        poly = cell()
        poly[:,:72] += 25
        od = np.zeros_like(poly)
        od[23:84,14:140] = 255
        r, m = analyze(poly, adaptive=True, aux={"active": src(od)}, active_polarity="bright")
        self.assertIn("unconfirmed", r["well_method"])
        self.assertTrue(any(c.get("inferred") for c in r["candidates"] if c["kind"] == "well"))
        self.assertTrue(m["wells"][60, 5])
        self.assertFalse(m["wells"][60, 159])
        self.assertTrue(np.array_equal(m["active"], od > 0))
        w = np.zeros_like(od)
        w[:,100:] = 255
        r, m = analyze(poly, adaptive=True, aux={"active": src(od), "wells": src(w)})
        self.assertEqual(r["well_method"], "registered mask")
        self.assertTrue(np.array_equal(m["wells"], w > 0))
        self.assertTrue(all(c.get("device_type") == "unknown"
                            for c in r["candidates"] if c["kind"] == "transistor"))

    def test_tilted_centerline_in_both_directions(self):
        od = np.zeros((140,180), np.uint8)
        od[23:108,12:169] = 255
        line = np.zeros_like(od)
        for y in range(10,120):
            x = 23 + y//2
            line[y,x:x+6] = 255
        for a, bank, axis in [(line, od, "vertical"), (line.T, od.T, "horizontal")]:
            r, m = analyze(a, adaptive=True, aux={"active":src(bank)}, active_polarity="bright")
            self.assertEqual(r["counts"]["transistors"], 1)
            t = r["candidates"][0]
            self.assertEqual(t["axis"], axis)
            self.assertEqual(len(t["centerline"]), 64)
            self.assertFalse(m["rejected"].any())
            for x, y in t["centerline"]:
                self.assertTrue(a[int(y)-203, int(x)-101])
            self.assertTrue(np.array_equal(m["transistors"], (a > 0) & (bank > 0)))

    def test_narrow_bridge_is_flagged_and_preserved(self):
        m = np.zeros((140,180), np.uint8)
        m[40:80,10:65] = m[40:80,90:145] = 255
        m[59:61,65:90] = 255
        r, maps = analyze(m*0, adaptive=True, aux={"active":src(m)})
        self.assertEqual(r["merged_regions"][0]["parts"], 2)
        self.assertTrue(r["candidates"][0]["possible_merge"])
        self.assertTrue(np.array_equal(maps["active"], m > 0))
        self.assertTrue(np.array_equal(maps["merged"], m > 0))
        self.assertFalse(np.array_equal(detector.overlay(maps, []),
                                       detector.overlay(maps, ["merged"])))
        self.assertEqual(r["counts"]["active"], 1)

    def test_missing_extension_diagnostic_and_global_box(self):
        m = np.zeros((120,170), np.uint8)
        m[23:84,14:140] = 255
        poly = m*0
        poly[12:65,53:59] = 255
        for a, bank, axis, box in [
            (poly, m, "vertical", [154,226,6,42]),
            (poly.T, m.T, "horizontal", [124,256,42,6]),
        ]:
            r, maps = analyze(a, adaptive=True, aux={"active":src(bank)})
            self.assertEqual(r["rejection_counts"], {"missing_extension":1})
            self.assertEqual(r["rejection_total"], 1)
            item = r["rejections"][0]
            self.assertEqual(item["axis"], axis)
            self.assertEqual(item["box"], box)
            self.assertEqual(item["metrics"]["support"], 0)
            self.assertEqual(maps["rejected"].sum(), 252)
            self.assertFalse(maps["transistors"].any())

    def test_noise_limits_do_not_silently_discard_reasons(self):
        a = np.zeros((150,150), np.uint8)
        a[::3, ::3] = 255
        r, m = analyze(a*0, aux={"active":src(a)})
        self.assertEqual(len(r["rejections"]), detector.LIMIT)
        self.assertTrue(r["rejections_truncated"])
        self.assertEqual(r["rejection_total"], 2500)
        self.assertEqual(r["rejection_counts"]["area_too_small"], 2500)
        self.assertTrue(np.array_equal(m["rejected"], a > 0))

    def test_flat_window_and_pre22_overlay(self):
        for size in (8, 120):
            r, m = analyze(np.full((size,size), 65000, np.uint16), adaptive=True)
            self.assertFalse(r["candidates"])
            m.pop("merged")
            m.pop("rejected")
            self.assertEqual(detector.overlay(m).shape, (size,size,3))


if __name__ == "__main__":
    unittest.main()

