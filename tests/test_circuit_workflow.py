"""Integration with 1.21 inputs, manual MOS devices, persisted revisions and the Qt view."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "siliconre"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QDialog
from test_multilayer import images, setup, ROI, LAYERS
from app import MainWindow
import active_scan
from active_ui import ActiveDialog
import analysis_jobs as jobs
import circuit_store as store
from circuit_dialogs import OpenCircuit, EditSwitch
from circuit_ui import CircuitDialog
import devices
import multilayer_jobs as ml
from multilayer_ui import MultilayerDialog
import net_variants
from net_ui import VariantDialog
import switch_sim as sim


class CircuitWorkflows(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.p = Path(folder.name)
        setup(self.p, images())
        mock = patch("analysis_jobs.launch")
        mock.start()
        self.addCleanup(mock.stop)

    def complete(self, kind, **opts):
        key = jobs.submit(self.p, kind, **opts)["job_id"]
        jobs.run_worker(self.p)
        job = jobs.get(self.p, key)
        self.assertEqual(job["status"], "completed", job.get("error"))
        return key

    def active(self):
        return self.complete(
            "active", layer="Poly", active_layer="OD", contact_layer="Contact", rois=[ROI], pitch=12
        )

    def multilayer(self, active):
        return self.complete(
            "multilayer", layers=LAYERS, active_job_id=active, via_masks=["", "V12", "V23"]
        )

    def test_from_scan_through_vias_to_simulated_bank(self):
        active = self.active()
        self.assertEqual(len(store.from_job(self.p, active)["base"]["devices"]), 1)
        key = self.multilayer(active)
        b = store.from_job(self.p, key)
        c = store.effective(b)
        self.assertEqual(len(c["nets"]), 4)
        self.assertEqual(len(store.from_job(self.p, key, reviewed_only=True)["base"]["nets"]), 7)
        pins = c["devices"]["T1"]["pins"]
        self.assertIn("L4.1", c["nets"][pins["A"]]["terminals"])
        self.assertTrue(all(v == "Z" for v in sim.simulate(c)[0]["values"].values()))
        self.assertEqual(c["devices"]["T1"]["kind"], "unknown")
        q = store.effective(
            b, dict(types={"T1": "nmos"}, drives={pins["A"]: "1", pins["G"]: "clock"})
        )
        self.assertEqual([f["values"][pins["B"]] for f in sim.simulate(q, 4)], ["Z", "1", "Z", "1"])
        meta, gray, marked = store.evidence(self.p, b, device_id="T1")
        self.assertEqual(meta["point"]["layer"], "Poly")
        self.assertEqual(gray.shape, marked.shape[:2])
        points = b["base"]["nets"][pins["A"]]["locations"]
        idx = next(i for i, v in enumerate(points) if v["label"] == "L4.1")
        meta, _, _ = store.evidence(self.p, b, net_id=pins["A"], index=idx)
        self.assertEqual(meta["point"]["layer"], "M3")
        saved = store.save(self.p, b)
        self.assertFalse(saved["stale"])
        ml.review(self.p, key, "V2.1", "rejected", 0)
        old = store.read(self.p, saved["circuit_id"])
        self.assertTrue(old["stale"])
        self.assertEqual(old["base"], b["base"])
        with self.assertRaises(ValueError):
            store.evidence(self.p, old, device_id="T1")
        self.assertEqual(len(store.from_job(self.p, key)["base"]["nets"]), 5)

    def test_type_from_variant_and_historical_revision(self):
        key = self.multilayer(self.active())
        study = net_variants.create(self.p, "alternatives", key)
        sid = study["study_id"]
        a, b = [v["id"] for v in study["variants"]]
        base, _, _ = net_variants.read(self.p, sid)
        question = next(q["id"] for q in base["questions"] if q["kind"] == "type")
        snapshot = store.save(self.p, store.from_variant(self.p, sid, a))
        self.assertEqual(len(snapshot["base"]["nets"]), 4)
        self.assertEqual(len(store.from_variant(self.p, sid, b)["base"]["nets"]), 7)
        net_variants.edit(self.p, sid, a, 1, {question: "pmos"}, "assume PMOS")
        new = store.from_variant(self.p, sid, a)
        self.assertEqual(new["base"]["devices"]["T1"]["kind"], "pmos")
        old = store.from_variant(self.p, sid, a, 1)
        self.assertEqual(old["base"]["devices"]["T1"]["kind"], "unknown")
        self.assertTrue(store.read(self.p, snapshot["circuit_id"])["stale"])
        self.assertFalse(store.check(self.p, new["base"]["source"]))

    def test_active_review_invalidates_source_but_keeps_saved_circuit(self):
        key = self.active()
        saved = store.save(self.p, store.from_job(self.p, key))
        active_scan.review(self.p, key, 0, "T1", "rejected", "artifact")
        b = store.read(self.p, saved["circuit_id"])
        self.assertIn("reviews", b["stale"])
        self.assertIn("T1", b["base"]["devices"])
        with self.assertRaises(ValueError):
            store.from_job(self.p, key)

    def test_manual_mos_read_only_snapshot_and_incomplete_pin(self):
        with jobs.connection(self.p, True) as db:
            db.executemany(
                "INSERT INTO trace_candidates VALUES(?,?,?,?,?,?,?)",
                [(i, "M1", i * 10, 10, 6, 6, "accepted") for i in range(1, 5)],
            )
            devices.add_device(db, "P", "pmos", "Poly", 30, 10, 1, 2, 3)
            devices.add_device(db, "N", "nmos", "Poly", 30, 50, 1, 2, 4)
        b = store.manual(self.p)
        self.assertFalse(store.check(self.p, b["base"]["source"]))
        c = store.effective(b, dict(drives={"net_0003": "1", "net_0004": "0"}))
        self.assertEqual(
            [f["values"]["net_0002"] for f in sim.simulate(c, truth_inputs=["net_0001"])],
            ["1", "0"],
        )
        with jobs.connection(self.p, True) as db:
            self.assertFalse(
                db.execute("SELECT count(*) FROM sqlite_master WHERE name='net_roots'").fetchone()[
                    0
                ]
            )
            db.execute("UPDATE trace_candidates SET status='rejected' WHERE id=2")
        self.assertTrue(store.check(self.p, b["base"]["source"]))
        p = store.manual(self.p)["base"]["devices"]
        self.assertNotEqual(p["P"]["pins"]["A"], p["N"]["pins"]["A"])

    def test_same_revision_cannot_be_overwritten(self):
        b = store.save(self.p, store.example("inverter"))
        loaded = store.read(self.p, b["circuit_id"])
        b["settings"]["drives"]["IN"] = "1"
        b2 = store.save(self.p, b)
        self.assertEqual(b2["revision"], 2)
        with self.assertRaisesRegex(ValueError, "changed"):
            store.save(self.p, loaded)
        copy = store.save(self.p, loaded, fork=True)
        self.assertNotEqual(copy["circuit_id"], b["circuit_id"])
        self.assertEqual([v["revision"] for v in store.recent(self.p, b["circuit_id"])], [2, 1])
        self.assertEqual(store.read(self.p, b["circuit_id"], 1)["settings"]["drives"]["IN"], "0")

    def desktop(self):
        self.app = QApplication.instance() or QApplication([])
        window = MainWindow()
        window.project = self.p
        window.current_layer = "Poly"
        self.addCleanup(window.close)
        return window

    def test_desktop_sources_from_existing_dialogs(self):
        active = self.active()
        key = self.multilayer(active)
        sid = net_variants.create(self.p, "network", key)["study_id"]
        w = self.desktop()
        with patch("circuit_ui.open_circuit") as action:
            for dialog, kind in [
                (ActiveDialog(w, active), "active"),
                (MultilayerDialog(w, key), "multilayer"),
                (VariantDialog(w, key), "variant"),
            ]:
                if kind == "variant":
                    dialog.load_study(sid)
                dialog.simulate()
                self.assertEqual(action.call_args.args[1]["base"]["source"]["kind"], kind)
                dialog.close()
        self.assertEqual(action.call_count, 3)
        dlg = CircuitDialog(w, store.from_job(self.p, key))
        try:
            picker = OpenCircuit(dlg)
            self.assertEqual(picker.kind.currentData(), "multilayer")
            picker.reviewed.setChecked(True)
            picker.open_source()
            self.assertEqual(len(picker.bench["base"]["nets"]), 7)
            dlg.pick("device", "T1")
            with patch.object(QDialog, "exec", return_value=0):
                dlg.inspect()
        finally:
            dlg.dirty = False
            dlg.close()

    def test_qt_click_toggle_drag_scrub_export_and_reopen(self):
        w = self.desktop()
        dlg = CircuitDialog(w, store.example("inverter"))
        try:
            dlg.show()
            self.app.processEvents()
            v = dlg.canvas

            def coords(x, y):
                return (v.origin + QPointF(x, y) * v.scale).toPoint()

            box = next(b for b, t, k in v.drawing.hits if t == "net" and k == "IN" and b[0] == 16)
            pos = coords(60, (box[1] + box[3]) / 2)
            QTest.mouseDClick(v, Qt.MouseButton.LeftButton, pos=pos)
            self.assertEqual(dlg.frames[-1]["values"]["OUT"], "0")
            start = v.drawing.positions["P1"]
            pos = coords(*start)
            QTest.mouseClick(v, Qt.MouseButton.LeftButton, pos=pos)
            self.assertEqual(dlg.focus_device, "P1")
            QTest.mousePress(v, Qt.MouseButton.LeftButton, pos=pos)
            end = coords(start[0] + 40, start[1])
            QTest.mouseMove(v, end, 20)
            QTest.mouseRelease(v, Qt.MouseButton.LeftButton, pos=end)
            self.assertGreater(v.drawing.positions["P1"][0], start[0] + 20)
            dlg.truth()
            self.assertEqual(dlg.samples.rowCount(), 2)
            dlg.scrub(1)
            self.assertEqual(dlg.cursor, 1)
            dlg.pick("net", "IN")
            dlg.drive.setCurrentText("clock")
            dlg.apply_net()
            dlg.advance(7)
            self.assertEqual([r["tick"] for r in dlg.frames], list(range(8)))
            self.assertEqual([r["step"] for r in dlg.frames], list(range(8)))
            dlg.scrub(3)
            dlg.advance(1)
            self.assertEqual(dlg.frames[-1]["tick"], 4)
            dlg.search.setText("OUT")
            self.assertEqual(dlg.nets.item(0, 1).text(), "1")
            dlg.save()
            saved = store.read(self.p, dlg.bench["circuit_id"])
            self.assertIn("P1", saved["settings"]["positions"])
            for ext in (".png", ".json", ".svg", ".csv", ".vcd"):
                path = self.p / ("circuit" + ext)
                with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                    dlg.export()
                self.assertGreater(path.stat().st_size, 50)
                if ext == ".json":
                    self.assertEqual(len(json.loads(path.read_text(encoding="utf-8"))["frames"]), 5)
        finally:
            dlg.dirty = False
            dlg.close()

    def test_new_switch_and_restore_keep_original_topology(self):
        dlg = CircuitDialog(self.desktop(), store.example("inverter"))
        try:
            edit = EditSwitch(dlg)
            edit.ident.setText("M3")
            for pin, name in zip("GAB", ("IN", "OUT", "SENSE")):
                edit.pins[pin].setEditText(name)
            edit.apply()
            self.assertIn("SENSE", dlg.circuit["nets"])
            self.assertNotIn("M3", dlg.bench["base"]["devices"])
            dlg.pick("device", "M3")
            dlg.restore()
            self.assertNotIn("M3", dlg.circuit["devices"])
            self.assertNotIn("SENSE", dlg.circuit["nets"])
        finally:
            dlg.dirty = False
            dlg.close()
