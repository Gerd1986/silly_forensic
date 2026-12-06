"""Cross the MCP stdio boundary and open the same saved result in the native GUI."""

import asyncio
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "siliconre"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication
from app import MainWindow
from stack_ui import StackDialog, selected
from candidates import ensure_schema
import cell_library as cells
import stack_model as stack


def fixture(folder):
    rng = np.random.default_rng(42)
    with closing(sqlite3.connect(folder / "project.sqlite3")) as db, db:
        db.execute("CREATE TABLE layers(name TEXT PRIMARY KEY,path TEXT)")
        db.execute(
            "CREATE TABLE markers(id INTEGER PRIMARY KEY,layer TEXT,x REAL,y REAL,label TEXT)"
        )
        ensure_schema(db)
        for layer in ("M1", "poly"):
            image = rng.integers(10, 55, (80, 620), dtype=np.uint8)
            tile = rng.integers(40, 215, (18, 24), dtype=np.uint8)
            image[10:28, 10:34] = tile
            image[35:53, 510:534] = tile[:, ::-1]
            image[35:53, 530:534] = 0  # changed external metal in a mirrored masked area
            path = folder / (layer + ".png")
            Image.fromarray(image).save(path)
            db.execute("INSERT INTO layers VALUES(?,?)", (layer, str(path)))
        for tid, layer in [(1, "poly"), (2, "M1")]:
            db.execute(
                "INSERT INTO trace_candidates(id,layer,x,y,width,height,status) VALUES(?,?,510,35,3,3,'accepted')",
                (tid, layer),
            )


class StackMCPTests(unittest.TestCase):
    def test_reflected_heldout_and_native_review(self):
        async def run(folder):
            exe = os.environ.get("SILICONRE_TEST_MCP_EXECUTABLE")
            params = StdioServerParameters(
                command=exe or sys.executable,
                args=[]
                if exe
                else [str(Path(__file__).resolve().parents[1] / "siliconre" / "mcp_server.py")],
                env={**os.environ, "SILICONRE_PROJECT": str(folder)},
            )
            async with stdio_client(params) as streams, ClientSession(*streams) as s:
                await s.initialize()

                async def call(tool, error=False, **args):
                    result = await s.call_tool(tool, args)
                    self.assertEqual(bool(result.isError), error, str(result.content)[:500])
                    if error:
                        return
                    if result.structuredContent is not None:
                        return result.structuredContent.get("result", result.structuredContent)
                    return json.loads(result.content[0].text)

                self.assertEqual((await call("get_project_state"))["templates"], [])
                for point in ([2, 2], [60, 2], [20, 35]):
                    await call(
                        "upsert_stack_anchor",
                        source_layer="M1",
                        source_xy=point,
                        target_layer="poly",
                        target_xy=point,
                        role="check" if point[1] == 35 else "fit",
                    )
                preview = await s.call_tool(
                    "preview_stack", dict(reference="M1", layers=["M1", "poly"], roi=[0, 0, 80, 40])
                )
                self.assertFalse(preview.isError)
                self.assertEqual(sum(block.type == "image" for block in preview.content), 2)
                template = await call(
                    "save_cell_template",
                    name="Inverter fixture",
                    kind="NOT",
                    evidence="Labelled test fixture",
                    reference="M1",
                    layers=["M1", "poly"],
                    roi=[10, 10, 24, 18],
                    pins={
                        "A": {"layer": "poly", "xy": [3, 4]},
                        "Y": {"layer": "M1", "xy": [19, 8]},
                    },
                    excludes={l: [[0, 0, 4, 18]] for l in ("M1", "poly")},
                )
                job = await call("find_cell_instances", template_id=template["id"], threshold=0.97)

                async def advance(job, action="next"):
                    return await call(
                        "advance_cell_search",
                        search_id=job["id"],
                        expected_revision=job["revision"],
                        action=action,
                    )

                job = await advance(job)
                job = await advance(job, "pause")
                await call("advance_cell_search", True, search_id=job["id"], expected_revision=1)
                job = await advance(job, "resume")
                job = await advance(job)
                self.assertEqual(job["status"], "complete")
                hits = await call("list_cell_instances", search_id=job["id"])
                self.assertEqual(len(hits), 1)
                hit = hits[0]
                self.assertEqual((hit["roi"], hit["orientation"]), ([510, 35, 24, 18], "MX"))
                self.assertEqual(hit["pins"]["A"]["reference_xy"], [531, 39])
                np.testing.assert_allclose(hit["pins"]["A"]["source_xy"], [531, 39], atol=1e-8)
                compare = await s.call_tool("get_cell_comparison", dict(instance_id=hit["id"]))
                self.assertEqual(sum(b.type == "image" for b in compare.content), 4)
                app = QApplication.instance() or QApplication([])
                window = MainWindow()
                window.project = folder
                window.refresh_layers()
                dialog = StackDialog(window)
                try:
                    self.assertEqual(selected(dialog.matches)["id"], hit["id"])
                    # Save using the native review dialog and observe it through stdio.
                    from PySide6.QtCore import QTimer
                    from PySide6.QtWidgets import QComboBox, QLineEdit

                    def accept():
                        form = app.activeModalWidget()
                        form.findChild(QComboBox).setCurrentText("confirmed")
                        edits = form.findChildren(QLineEdit)
                        edits[0].setText("Reviewed two-layer fixture")
                        edits[1].setText("A=1,Y=2")
                        form.accept()

                    QTimer.singleShot(0, accept)
                    dialog.compare()
                    after = (await call("list_cell_instances", search_id=job["id"]))[0]
                    self.assertEqual(after["status"], "confirmed")
                    self.assertEqual(after["pins"], hit["pins"])
                    self.assertEqual(selected(dialog.matches)["revision"], after["revision"])
                    await call(
                        "review_cell_instance",
                        True,
                        instance_id=hit["id"],
                        expected_revision=hit["revision"],
                        status="rejected",
                        note="stale",
                    )
                    dialog.go_to_instance()
                    self.assertTrue(
                        any(i.data(0) == "cell_overlay" for i in window.viewer.scene_.items())
                    )
                    with closing(sqlite3.connect(folder / "project.sqlite3")) as db:
                        self.assertEqual(
                            db.execute("SELECT kind FROM logic_cells").fetchone()[0], "NOT"
                        )
                finally:
                    dialog.close()
                    if window.viewer.pix:
                        window.viewer.pix.close()
                    window.close()

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fixture(folder)
            asyncio.run(run(folder))

    def test_chain_holdout_reprojection_and_stale_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            fixture(p)
            side = p / "poly.sources.json"
            side.write_text(
                json.dumps(
                    {"tile_size": [620, 80], "sources": [{"path": "tileA", "position": [0, 0]}]}
                )
            )
            with closing(sqlite3.connect(p / "project.sqlite3")) as db, db:
                db.execute("INSERT INTO layers VALUES('M2',?)", (str(p / "M1.png"),))
                for x, y in [(5, 5), (100, 5)]:
                    stack.save_anchor(db, p, "poly", [x, y], "M1", [x + 2, y])
                    stack.save_anchor(db, p, "M1", [x, y], "M2", [x + 3, y])
                check = stack.save_anchor(db, p, "poly", [20, 25], "M1", [23, 25], "check")
                stack.configure(db, p, "M2", [0.5, 0.5], "similarity", 0)
                view, images = stack.preview(db, p, "M2", ["M2", "M1", "poly"], [0, 0, 64, 64])
                meta = view["layers"]["poly"]
                self.assertAlmostEqual(meta["source_to_frame"][0][2], 5)
                self.assertAlmostEqual(meta["checks"][0]["error_um"], 0.5)
                self.assertEqual(check["ends"]["poly"]["tile_xy"], [20, 25])
                template = cells.save_template(
                    db, p, "unknown", "M2", ["M2", "poly"], [10, 10, 24, 18], {}
                )
                side.write_text(
                    json.dumps(
                        {"tile_size": [620, 80], "sources": [{"path": "tileA", "position": [7, 0]}]}
                    )
                )
                meta, _ = stack.preview(db, p, "M2", ["poly"], [0, 0, 64, 64])
                self.assertAlmostEqual(meta["layers"]["poly"]["source_to_frame"][0][2], -2)
                with self.assertRaisesRegex(ValueError, "changed"):
                    cells.start_search(db, p, template["id"])
