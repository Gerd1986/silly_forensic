"""Synthetic graph and image studies. No external microscope projects required."""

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
from app import MainWindow
from annotations import clear_annotations
import active_scan
import analysis_jobs as jobs
import net_history
import net_models as logic
from net_ui import VariantDialog
import net_variants as var
from project_schema import ensure_project_schema
from reconstruction import reconstruct, associate_via_trace, connect_vias, ensure_schema
from netgraph import add_link


def traces(db):
    ensure_project_schema(db)
    ensure_schema(db)
    db.executemany(
        "INSERT INTO trace_candidates VALUES(?,?,?,?,?,?,?)",
        [(i, "Poly", x, 40, 8, 22, "accepted") for i, x in [(4, 30), (6, 60), (11, 105)]],
    )


class StableNetTests(unittest.TestCase):
    def setUp(self):
        self.db = db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        traces(db)
        self.initial = reconstruct(db)

    def test_merge_split_preserves_unrelated_nets_and_restores_alias(self):
        db = self.db
        add_link(db, "Poly", 4, 6)
        merged = reconstruct(db)
        self.assertEqual([x["name"] for x in merged], ["net_0001", "net_0003"])
        self.assertEqual(net_history.history(db, "net_0002")[0]["successors"], ["net_0001"])
        self.assertEqual(net_history.history(db, "net_0001")[0]["event"], "merged")
        db.execute("DELETE FROM candidate_links")
        restored = reconstruct(db)
        self.assertEqual([n["name"] for n in restored], [n["name"] for n in self.initial])
        self.assertEqual(net_history.history(db, "net_0001")[0]["event"], "split")
        self.assertEqual(net_history.history(db, "net_0002")[0]["event"], "restored")
        self.assertEqual(restored[2], self.initial[2])
        size = len(net_history.history(db))
        self.assertEqual(restored, reconstruct(db))
        self.assertEqual(size, len(net_history.history(db)))
        self.assertEqual(net_history.history(db, limit=1, offset=1)[0], net_history.history(db)[1])

    def test_insert_before_first_and_reuse_deleted_id(self):
        db = self.db
        db.execute("INSERT INTO trace_candidates VALUES(1,'Poly',1,1,1,1,'accepted')")
        current = reconstruct(db)
        self.assertEqual(current[:3], self.initial)
        db.execute("DELETE FROM trace_candidates WHERE id=11")
        db.execute("INSERT INTO trace_candidates VALUES(11,'Poly',1,1,1,1,'accepted')")
        after = reconstruct(db)
        self.assertEqual(after[-1]["name"], "net_0005")
        self.assertEqual(net_history.history(db, "net_0003")[0]["event"], "retired")

    def test_absorbed_anchor_restored_when_survivor_removed(self):
        db = self.db
        add_link(db, "Poly", 4, 6)
        reconstruct(db)
        db.execute("UPDATE trace_candidates SET status='rejected' WHERE id=4")
        nets = reconstruct(db)
        self.assertEqual([n["name"] for n in nets], ["net_0002", "net_0003"])
        db.execute("UPDATE trace_candidates SET status='accepted' WHERE id=4")
        db.execute("DELETE FROM candidate_links")
        self.assertEqual([n["name"] for n in reconstruct(db)], [n["name"] for n in self.initial])

    def test_cross_layer_via_and_reopen(self):
        db = self.db
        db.executemany(
            "INSERT INTO via_candidates VALUES(?,?,12,20,5,'accepted')", [(1, "Poly"), (2, "M1")]
        )
        reconstruct(db)
        associate_via_trace(db, 1, 4)
        connect_vias(db, 1, 2)
        nets = reconstruct(db)
        self.assertEqual(len(nets[0]["members"]), 3)
        self.assertEqual(nets[0]["revision"], 2)
        self.assertEqual(len(net_history.history(db, "net_0001")[0]["predecessors"]), 3)
        self.assertEqual(nets[2], self.initial[2])

    def test_clear_all_backs_out_of_reused_names(self):
        db = self.db
        clear_annotations(db)
        self.assertEqual(net_history.history(db), [])
        traces(db)
        self.assertEqual(reconstruct(db)[0]["name"], "net_0004")


class VariantTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        p = self.p = Path(temp.name)
        raw = np.full((120, 185), 37, np.uint8)
        raw[40:80, 18:146] = 71
        raw[18:103, 53:59] = 148
        raw[18:103, 102:108] = 148
        raw[55:64, 76:84] = 255
        tifffile.imwrite(p / "poly.tif", raw)
        with closing(sqlite3.connect(p / "project.sqlite3")) as db, db:
            traces(db)
            db.execute("INSERT INTO layers VALUES('Poly','poly.tif')")
        with patch("analysis_jobs.launch", side_effect=jobs.run_worker):
            self.job = jobs.submit(p, "active", layer="Poly", rois=[[5, 0, 170, 120]], pitch=10)[
                "job_id"
            ]
        self.info = var.create(p, "Test", self.job)
        self.sid = self.info["study_id"]
        self.base, self.models, self.stale = var.read(p, self.sid)
        self.a, self.b = self.models
        self.q = {q["kind"]: q for q in self.base["questions"]}

    def test_inferred_diffusion_and_contact_not_electrical_truth(self):
        a, b = [logic.solve(self.base, m["answers"]) for m in self.models]
        self.assertFalse(a["electrically_verified"])
        self.assertEqual(a["pins"]["T1.B"], a["pins"]["T2.A"])
        self.assertNotEqual(b["pins"]["T1.B"], b["pins"]["T2.A"])
        self.assertNotEqual(a["pins"]["T1.A"], a["pins"]["T1.B"])
        self.assertEqual(len(a["devices"]), 2)
        self.assertTrue(all(d["kind"] == "unknown" for d in a["devices"]))
        self.assertIn("contact", self.q)
        self.assertEqual(set(self.q["contact"]["choices"]), {"T1.B", "T2.A", "none"})
        self.assertEqual(var.recent(self.p)[0], self.info)
        with jobs.connection(self.p) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM candidate_links").fetchone()[0], 0)
            self.assertFalse(
                db.execute("SELECT 1 FROM sqlite_master WHERE name='mos_devices'").fetchone()
            )

    def test_delta_and_image_site(self):
        comparison = logic.compare(self.base, self.models)
        self.assertEqual(comparison["next_site"]["kind"], "diffusion")
        self.assertEqual(comparison["next_site"]["score"], 1.0)
        self.assertTrue(comparison["variants"][1]["splits"])
        self.assertTrue(logic.compare(self.base, self.models[::-1])["variants"][1]["merges"])
        meta, im = var.preview(self.p, self.base, comparison["next_site"])
        self.assertEqual(im.shape, (120, 170, 3))
        self.assertEqual(meta["roi"], [5, 0, 170, 120])
        self.assertGreater(meta["site"][0], 59)
        self.assertLess(meta["site"][0], 102)
        json.dumps(comparison, allow_nan=False)

    def test_variant_revision_fork_and_explicit_reopen(self):
        key = self.q["diffusion"]["id"]
        fork = var.edit(self.p, self.sid, self.a["id"], 1, {key: "apart"}, "Isolated banks", "C")
        self.assertEqual(fork["parent"]["id"], self.a["id"])
        self.assertEqual(
            var.export(self.p, self.sid, self.a["id"])["variant"]["answers"][key], "join"
        )
        newest = var.edit(self.p, self.sid, fork["id"], 1, {key: ""}, "No assumption")
        self.assertNotIn(key, newest["answers"])
        self.assertEqual(newest["revision"], 2)
        old = var.export(self.p, self.sid, fork["id"], 1)
        self.assertEqual(old["variant"]["answers"][key], "apart")
        self.assertEqual([m["revision"] for m in var.history(self.p, self.sid, fork["id"])], [2, 1])
        with self.assertRaisesRegex(ValueError, "Variant changed"):
            var.edit(self.p, self.sid, fork["id"], 1, {key: "join"}, "Stale")
        base, models, _ = var.read(self.p, self.sid, [self.b["id"], fork["id"]])
        self.assertEqual([m["id"] for m in models], [self.b["id"], fork["id"]])
        self.assertEqual([m["name"] for m in var.recent(self.p)[0]["variants"]][-1], "C")

    def test_discriminating_evidence_and_withdrawal(self):
        key = self.q["diffusion"]["id"]
        o = var.update(
            self.p,
            self.sid,
            1,
            "observation",
            question_id=key,
            answer="join",
            note="Independent layer",
        )
        self.assertEqual(o["revision"], 2)
        with self.assertRaisesRegex(ValueError, "Study changed"):
            var.update(
                self.p, self.sid, 1, "observation", question_id=key, answer="apart", note="Stale"
            )
        with self.assertRaisesRegex(ValueError, "Study changed"):
            var.edit(
                self.p,
                self.sid,
                self.a["id"],
                1,
                {key: "apart"},
                "stale",
                expected_study_revision=1,
            )
        base, models, _ = var.read(self.p, self.sid)
        result = logic.compare(base, models)
        self.assertEqual(result["eligible"], 1)
        self.assertIsNone(result["next_site"])
        self.assertEqual(result["variants"][0]["matches"], 1)
        self.assertEqual(result["variants"][1]["conflicts"][0]["question"], key)
        self.assertFalse(var.export(self.p, self.sid, self.b["id"], 1)["netlist"]["conflicts"])
        self.assertTrue(var.export(self.p, self.sid, self.b["id"])["netlist"]["conflicts"])
        var.update(
            self.p, self.sid, 2, "observation", question_id=key, answer="", note="Wrong acquisition"
        )
        base, models, _ = var.read(self.p, self.sid)
        self.assertEqual(len(base["observations"]), 2)
        self.assertEqual(logic.compare(base, models)["eligible"], 2)

    def test_polarity_contact_assignment_and_type_forks(self):
        q = var.update(self.p, self.sid, 1, "polarity", ends=["T1.B"], note="Output assumption")[
            "item"
        ]
        c = var.edit(
            self.p,
            self.sid,
            self.a["id"],
            1,
            {q["id"]: "inverted", self.q["type"]["id"]: "pmos"},
            "Inverted output",
            "C",
        )
        d = var.edit(
            self.p,
            self.sid,
            self.a["id"],
            1,
            {q["id"]: "direct", self.q["contact"]["id"]: self.q["contact"]["choices"][1]},
            "Other contact",
            "D",
        )
        group, models, _ = var.read(self.p, self.sid, [c["id"], d["id"]])
        result = logic.compare(group, models)
        self.assertEqual(
            {q["kind"] for q in result["differences"]}, {"contact", "polarity", "type"}
        )
        self.assertTrue(var.export(self.p, self.sid, c["id"])["netlist"]["polarity"])
        self.assertEqual(
            len(var.export(self.p, self.sid, self.a["id"], 1)["study"]["questions"]),
            len(self.base["questions"]),
        )

    def test_validation_cannot_mutate_another_study_or_graph(self):
        for updates in ({"Q999": "apart"}, {self.q["diffusion"]["id"]: "yes"}):
            with self.assertRaises(ValueError):
                var.edit(self.p, self.sid, self.a["id"], 1, updates, "invalid")
        with self.assertRaises(ValueError):
            var.update(self.p, self.sid, 1, "link", ends=["T1.A", "bad"], note="Bad pin")
        with self.assertRaises(ValueError):
            var.update(
                self.p,
                self.sid,
                1,
                "link",
                ends=["T1.A", "T2.B"],
                point=[400, 50],
                note="Bad point",
            )
        with self.assertRaises(ValueError):
            var.update(self.p, self.sid, 1, "link", ends=["T1.A", "T2.B"], note="")
        other = var.create(self.p, "Other", self.job)
        with self.assertRaises(ValueError):
            var.export(self.p, other["study_id"], self.a["id"])
        with self.assertRaises(ValueError):
            var.read(self.p, self.sid, [self.a["id"], self.a["id"]])
        self.assertEqual(len(var.history(self.p, self.sid, self.a["id"])), 1)

    def test_review_and_source_changes_preserve_historical_model(self):
        active_scan.review(self.p, self.job, 0, "T1", "rejected", "Discarded by operator")
        self.assertTrue(var.read(self.p, self.sid)[2])
        with self.assertRaisesRegex(ValueError, "reviews changed"):
            var.edit(self.p, self.sid, self.a["id"], 1, {}, "attempt", "New")
        fresh = var.create(self.p, "Updated", self.job)
        self.assertEqual(len(var.read(self.p, fresh["study_id"])[0]["devices"]), 1)
        with (self.p / "poly.tif").open("ab") as f:
            f.write(b"x")
        self.assertTrue(var.read(self.p, fresh["study_id"])[2])
        self.assertEqual(len(var.export(self.p, self.sid, self.a["id"])["netlist"]["devices"]), 2)

    def test_manual_snapshot_and_transitive_contradiction(self):
        with jobs.connection(self.p, True) as db:
            reconstruct(db)
            add_link(db, "Poly", 4, 6)
            add_link(db, "Poly", 6, 11)
            add_link(db, "Poly", 4, 11)
        info = var.create(self.p, "Manual")
        base, models, stale = var.read(self.p, info["study_id"])
        self.assertFalse(stale)
        self.assertEqual(logic.solve(base, models[0]["answers"])["nets"][0]["id"], "net_0001")
        self.assertEqual(
            {n["id"] for n in logic.solve(base, models[1]["answers"])["nets"]},
            {"net_0001", "net_0002", "net_0003"},
        )
        changed = var.edit(
            self.p, info["study_id"], models[0]["id"], 1, {"Q1": "apart"}, "Check remaining path"
        )
        self.assertEqual(len(changed["conflicts"]), 1)
        meta, img = var.preview(self.p, base, base["questions"][0])
        self.assertEqual(img.shape, (120, 185, 3))
        with jobs.connection(self.p, True) as db:
            db.execute("DELETE FROM candidate_links")
        self.assertTrue(var.read(self.p, info["study_id"])[2])

    def test_desktop_comparison_and_export(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow()
        window.project = self.p
        dialog = VariantDialog(window, self.job)
        try:
            dialog.show()
            app.processEvents()
            self.assertEqual(dialog.selected()["kind"], "diffusion")
            dialog.best()
            self.assertFalse(dialog.view.auto_fit)
            dialog.choice.setCurrentText("apart")
            dialog.note.setText("Inspect only one split")
            dialog.save("C")
            self.assertEqual(dialog.summary.rowCount(), 3)
            dialog.observed.setCurrentIndex(1)
            dialog.evidence.setText("Test observation")
            dialog.observe()
            self.assertEqual(dialog.report["eligible"], 1)
            for func, name in [(dialog.export, "comparison"), (dialog.export_model, "model")]:
                path = self.p / (name + ".json")
                with patch("net_ui.QFileDialog.getSaveFileName", return_value=(str(path), "")):
                    func()
                self.assertIn("study", json.loads(path.read_text(encoding="utf-8")))
            dialog.jobs.setCurrentIndex(dialog.jobs.findData(""))
            dialog.create()
            self.assertEqual(dialog.base["source"], "accepted")
            self.assertFalse(dialog.questions.rowCount())
            self.assertEqual(dialog.log.rowCount(), 3)
        finally:
            dialog.close()
            window.close()


if __name__ == "__main__":
    unittest.main()
