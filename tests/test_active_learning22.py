"""Synthetic, fully local checks for optical matching and classification."""

import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "siliconre"))
import active_learning as learn


ROI = [500, 1400, 60, 42]
BOX = [524, 1406, 12, 30]


def image(vertical=True):
    a = np.full((42, 60), 21, np.uint16)
    if vertical:
        a[5:38, 27:32] = 90
        a[10:18, 19:28] = 140
    else:
        a[17:25, 16:43] = 110
        a[3:17, 26:30] = 60
    return a


def examples():
    rows = []
    rng = np.random.default_rng(42)
    for group in range(4):
        for label in (True, False):
            raw = image(label) + rng.integers(0, 5, size=(42, 60))
            vector = learn.features(raw, BOX, ROI, "vertical")
            rows.append(dict(group="wafer" + str(group), label=label, features=vector))
    return rows


class OpticalMatching(unittest.TestCase):
    def test_native_dynamic_range_transposition_and_pixel_edges(self):
        raw = image()
        original = raw.copy()
        vec = learn.features(raw, BOX, ROI, "vertical")
        self.assertEqual(len(vec), learn.FEATURES)
        self.assertTrue(all(-1 <= v <= 1 for v in vec))
        tr = learn.features(raw.T, [506, 1424, 30, 12], [500, 1400, 42, 60], "horizontal")
        np.testing.assert_allclose(vec, tr)
        self.assertEqual(vec, learn.features(raw * 3 + 32000, BOX, ROI))
        np.testing.assert_array_equal(raw, original)
        corner = learn.features(raw, [500, 1400, 1, 1], ROI)
        self.assertEqual(corner[:learn.PIXELS], [0.0] * learn.PIXELS)
        self.assertIsNone(learn.match(corner, [dict(id="x", features=vec)]))
        self.assertIsNone(learn.match(vec, [dict(id="flat", features=corner)]))
        self.assertIsNone(learn.match(vec, []))

    def test_four_orientations_and_self_exclusion(self):
        raw = image()
        values = [learn.features(a, BOX, ROI) for a in
                  (raw, raw[:, ::-1], raw[::-1], raw[::-1, ::-1])]
        templates = [dict(id="self", features=values[0]),
                     dict(id="other", features=learn.features(image(False), BOX, ROI))]
        for q, orientation in zip(values, ("R0", "MX", "MY", "R180")):
            res = learn.match(q, templates)
            self.assertEqual(res, dict(id="self", score=1.0, orientation=orientation))
        queries = values * 17
        group = learn.match_many(queries, templates, ["self"] * len(queries))
        self.assertEqual(group, [learn.match(q, templates[1:]) for q in queries])
        self.assertEqual(learn.match_many(values, templates[:1], ["self"] * 4), [None]*4)
        self.assertEqual(learn.match_many([], templates), [])

    def test_bad_pixels_and_bad_geometry(self):
        raw = image().astype(float)
        for box in ([-1, 1, 2, 2], [500, 1400, 0, 1], [550, 1410, 22, 6], [1, 2, 3]):
            with self.assertRaises(ValueError):
                learn.features(raw, box, ROI)
        with self.assertRaises(ValueError):
            learn.features(raw[:, :-1], BOX, ROI)
        with self.assertRaises(ValueError):
            learn.features(raw, BOX, ROI, "unsafe")
        for value in (float("nan"), -1, 65536):
            raw[20, 32] = value
            with self.assertRaises(ValueError):
                learn.features(raw, BOX, ROI)


class OpticalClassifier(unittest.TestCase):
    def test_grouped_fit_and_json_roundtrip(self):
        samples = examples()
        original = copy.deepcopy(samples)
        with patch.object(learn, "_fit", wraps=learn._fit) as fit:
            model = learn.train(samples)
        self.assertEqual(samples, original)
        self.assertEqual(model, learn.train(samples[::-1]))
        self.assertEqual(model["counts"], dict(total=8, positive=4, negative=4, groups=4))
        self.assertEqual(model["validation"]["tested"], 8)
        self.assertEqual(model["validation"]["balanced_accuracy"], 1.0)
        # A training fold contains either *all* rows of a source or none.
        self.assertEqual(fit.call_count, 5)
        for call in fit.call_args_list[1:]:
            labels, counts = np.unique(call.args[2], return_counts=True)
            self.assertEqual(len(labels), 3)
            self.assertTrue(np.all(counts == 2))
        encoded = json.dumps(model, allow_nan=False)
        self.assertNotIn("wafer", encoded)
        loaded = json.loads(encoded)
        learn.validate(loaded)
        v = [learn.features(a, BOX, ROI) for a in
             (image(), image()[::-1], image()[:, ::-1], image(False))]
        scores = learn.predict_many(loaded, v)
        self.assertEqual(scores[0], scores[1])
        self.assertEqual(scores[0], scores[2])
        self.assertGreater(scores[0], 0.5)
        self.assertLess(scores[-1], 0.5)
        self.assertEqual(scores, [learn.predict(loaded, x) for x in v])
        self.assertEqual(learn.predict_many(loaded, []), [])

    def test_one_source_never_claims_validation(self):
        samples = examples()
        for row in samples:
            row["group"] = "one"
        model = learn.train(samples)
        learn.validate(model)
        self.assertIsNone(model["validation"]["balanced_accuracy"])
        self.assertEqual(model["validation"]["tested"], 0)
        model["validation"]["balanced_accuracy"] = 1.0
        with self.assertRaises(ValueError):
            learn.validate(model)

    def test_disjoint_source_classes(self):
        samples = examples()
        for i, row in enumerate(samples):
            row["group"] = str(i)
        model = learn.train(samples)
        learn.validate(model)
        self.assertEqual(model["validation"]["folds"], 4)
        self.assertEqual(model["validation"]["tested"], len(samples))

    def test_reject_invalid_or_trivial_training(self):
        samples = examples()
        for rows in (samples[:3], samples[::2],
                     [dict(row, group="  ") for row in samples],
                     [dict(row, label=1) for row in samples],
                     [dict(row, features=[0] * learn.FEATURES) for row in samples],
                     [dict(row, features=samples[0]["features"]) for row in samples]):
            with self.assertRaises(ValueError):
                learn.train(rows)

    def test_import_validation(self):
        model = learn.train(examples())
        for field, value in (("bias", float("inf")), ("bias", True),
                             ("bias", 10 ** 400), ("weights", [0.0] * learn.DIM),
                             ("weights", [float("nan")] * learn.DIM), ("weights", "x"),
                             ("counts", {}), ("validation", dict(folds=7)),
                             ("version", "future"), ("unrelated", "unknown")):
            with self.assertRaises(ValueError):
                learn.validate(dict(model, **{field: value}))
        for vector in ([], [1] * (learn.FEATURES+1), [float("nan")] * learn.FEATURES):
            with self.assertRaises(ValueError):
                learn.predict(model, vector)


if __name__ == "__main__":
    unittest.main()
