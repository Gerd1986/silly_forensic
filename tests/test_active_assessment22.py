"""Directional visual hypotheses remain separate from electrical groups."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "siliconre"))
import active_assessment
import active_detection


class AssessmentTests(unittest.TestCase):
    def measure(self, axis=False, bridge=False, partition=False):
        od = np.zeros((144, 245), np.uint8)
        od[45:98, 10:231] = 255
        raw = np.zeros_like(od)
        for x in (37, 76, 115, 154, 193):
            raw[20:126, x:x+7] = 255
        if bridge:
            raw[20:27, 38:198] = 255
        if partition:
            od[:,95:100] = 0
        if axis:
            od, raw = od.T, raw.T
        roi = [18, 19, raw.shape[1], raw.shape[0]]
        sources = {"active": (od.astype(np.float32), np.ones_like(od, bool))}
        r, m = active_detection.analyze(raw, roi, aux=sources, pitch=12, adaptive=True)
        before = m["transistors"].copy()
        active_assessment.assess(raw, r, m, 12)
        np.testing.assert_array_equal(before, m["transistors"])
        json.dumps(r, allow_nan=False)
        return r

    def test_multi_finger_geometry_does_not_assert_conduction(self):
        for axis in (True, False):
            for bridge in (True, False):
                r = self.measure(axis, bridge)
                self.assertEqual(len(r["finger_groups"]), 1)
                group = r["finger_groups"][0]
                self.assertEqual(group["members"], ["T1", "T2", "T3", "T4", "T5"])
                self.assertEqual(group["common_poly_in_mask"], bridge)
                self.assertEqual(group["electrical_connection"], "unknown")
                self.assertEqual(group["axis"], "horizontal" if axis else "vertical")
                for c in r["candidates"][:5]:
                    self.assertNotEqual(c["similarity"]["id"], c["id"])
                    self.assertGreater(c["confidence"], 0)
                    self.assertLessEqual(c["confidence"], 1)
                    self.assertNotIn("ml_score", c)
                    self.assertEqual(c["finger_group"], "G1")
                    self.assertEqual(c["status"], "candidate")

    def test_distinct_areas_do_not_group(self):
        r = self.measure(partition=True)
        self.assertEqual([len(g["members"]) for g in r["finger_groups"]], [2,3])
        self.assertEqual(len(set(g["active_id"] for g in r["finger_groups"])), 2)

