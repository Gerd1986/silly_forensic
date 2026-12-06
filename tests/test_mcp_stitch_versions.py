"""Exercise multi-window registration, durable revisions and the packaged stdio tools."""

import asyncio
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "siliconre"))
import seam_refinement as seam
import stitch_runs as runs


def tiles(root):
    root.mkdir()
    rng = np.random.default_rng(815)
    image = cv2.GaussianBlur(rng.integers(0, 255, (768, 464), dtype=np.uint8), (3, 3), 0)
    for col, start in [(1, 0), (2, 208)]:
        Image.fromarray(image[:, start : start + 256]).save(root / f"Tile_001-00{col}_a.tif")


class StitchTests(unittest.TestCase):
    def test_featureless_and_repeated_patterns_do_not_move(self):
        for image in (
            np.full((768, 256), 77, np.uint8),
            np.tile(np.arange(256, dtype=np.uint8) % 8, (768, 1)) * 30,
        ):
            result = seam.refine_pair(image, image, [192, 0])
            self.assertEqual(result["status"], "unresolved")

    def test_subpixel_window_consensus(self):
        rng = np.random.default_rng(843)
        scene = cv2.GaussianBlur(rng.integers(0, 255, (784, 480), dtype=np.uint8), (5, 5), 0)
        a = scene[:768, :256]
        true = np.array([184.3, 1.6])
        b = cv2.getRectSubPix(scene, (256, 768), tuple(true + [127.5, 383.5]))
        m = seam.refine_pair(a, b, [179, 3])
        self.assertEqual(m["status"], "proposed")
        np.testing.assert_allclose(m["proposal"], true, atol=0.45)
        self.assertGreater(m["proposed_metrics"]["ncc"], 0.9)
        self.assertLess(m["before_metrics"]["ncc"], 0.85)

    def test_stdio_import_remeasure_compare_and_publish(self):
        async def run(p):
            exe = os.environ.get("SILICONRE_TEST_MCP_EXECUTABLE")
            params = StdioServerParameters(
                command=exe or sys.executable,
                args=[]
                if exe
                else [str(Path(__file__).resolve().parents[1] / "siliconre" / "mcp_server.py")],
                env={**os.environ, "SILICONRE_PROJECT": str(p)},
            )
            async with stdio_client(params) as streams, ClientSession(*streams) as s:
                await s.initialize()

                async def call(tool, error=False, **args):
                    reply = await s.call_tool(tool, args)
                    self.assertEqual(bool(reply.isError), error, str(reply.content)[:350])
                    if error:
                        return
                    if reply.structuredContent is not None:
                        return reply.structuredContent.get("result", reply.structuredContent)
                    return json.loads(reply.content[0].text)

                first = await call(
                    "import_tile_grid",
                    folder=str(p / "tiles"),
                    layer_name="M2",
                    overlap_percent=[18.75, 18.75],
                )
                original = Path(first["image"]).read_bytes()
                j = await call("start_seam_refinement", layer="M2", seam_indices=[0])
                j = await call(
                    "advance_seam_refinement", run_id=j["id"], expected_revision=j["revision"]
                )
                await call("advance_seam_refinement", True, run_id=j["id"], expected_revision=1)
                j = await call(
                    "solve_stitch_layout", run_id=j["id"], expected_revision=j["revision"]
                )
                inspected = await call("list_stitch_seams", run_id=j["id"])
                self.assertEqual(inspected["seams"][0]["decision"], "baseline_supported")
                preview = await s.call_tool(
                    "compare_stitch_seam", dict(run_id=j["id"], seam_index=0)
                )
                self.assertFalse(preview.isError, str(preview.content)[:350])
                self.assertEqual(sum(block.type == "image" for block in preview.content), 2)
                await call(
                    "publish_stitch_version",
                    True,
                    run_id=j["id"],
                    expected_revision=j["revision"],
                    layer_name="M2",
                )
                output = await call(
                    "publish_stitch_version",
                    run_id=j["id"],
                    expected_revision=j["revision"],
                    layer_name="M2 checked",
                )
                self.assertEqual(Path(first["image"]).read_bytes(), original)
                self.assertNotEqual(first["image"], output["image"])
                manifest = json.loads(Path(output["manifest"]).read_bytes())
                self.assertEqual(manifest["output"], output["image"])
                self.assertEqual(manifest["stitch_run"], j["id"])
                with closing(sqlite3.connect(p / "project.sqlite3")) as db:
                    self.assertEqual(runs.list_runs(db)[0]["published"]["image"], output["image"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tiles(root / "tiles")
            with closing(sqlite3.connect(root / "project.sqlite3")) as db:
                db.execute("create table layers(name text primary key,path text not null)")
                db.commit()
            asyncio.run(run(root))
