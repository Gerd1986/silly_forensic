"""End-to-end test against both the Python and bundled Windows stdio server."""

import asyncio
import base64
from contextlib import closing
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import numpy as np
from PIL import Image
import tifffile


class ActiveMCPTests(unittest.TestCase):
    def test_scan_images_paging_and_evidence(self):
        async def run(project):
            executable = os.environ.get("SILICONRE_TEST_MCP_EXECUTABLE")
            params = StdioServerParameters(
                command=executable or sys.executable,
                args=[]
                if executable
                else [str(Path(__file__).resolve().parents[1] / "siliconre" / "mcp_server.py")],
                env={**os.environ, "SILICONRE_PROJECT": str(project)},
            )
            async with stdio_client(params) as streams, ClientSession(*streams) as client:
                await client.initialize()

                async def call(name, **kw):
                    result = await client.call_tool(name, kw)
                    self.assertFalse(result.isError, str(result.content)[:500])
                    v = result.structuredContent
                    if v is not None:
                        return v["result"] if set(v) == {"result"} else v
                    return json.loads(result.content[0].text)

                job = await call(
                    "start_active_scan", layer="Poly", rois=[[0, 0, 180, 128]], pitch=12
                )
                key = job["job_id"]
                for _ in range(250):
                    job = await call("get_analysis_job", job_id=key)
                    if job["status"] in ("failed", "completed"):
                        break
                    await asyncio.sleep(0.1)
                self.assertEqual(job["status"], "completed", job)
                self.assertEqual(job["result"]["transistors"], 2)
                page = await call("list_active_candidates", job_id=key, kind="transistor", limit=1)
                self.assertEqual((page["matching"], page["next_offset"]), (2, 1))
                self.assertNotIn("outline", page["candidates"][0])
                second = await call(
                    "list_active_candidates",
                    job_id=key,
                    kind="transistor",
                    offset=1,
                    include_outlines=True,
                )
                self.assertEqual(second["candidates"][0]["id"], "T2")
                self.assertEqual(len(second["candidates"][0]["outline"]), 4)
                self.assertTrue(second["candidates"][0]["centerline"])
                self.assertIn("confidence", second["candidates"][0])
                self.assertEqual(second["candidates"][0]["similarity"]["id"], "T1")
                groups = await call("list_active_diagnostics", job_id=key, section="finger_groups")
                self.assertEqual(groups["items"][0]["members"], ["T1", "T2"])
                self.assertNotIn("rejections", groups)
                for mode in ("rejected", "merged"):
                    image = await client.call_tool("get_active_preview", {"job_id": key, "mode": mode})
                    self.assertFalse(image.isError)
                    self.assertEqual(sum(f.type == "image" for f in image.content), 1)
                self.assertFalse((await call("get_active_model"))["available"])
                examples = [
                    dict(layer="Poly", x=x, y=42, width=6, height=42, axis="vertical",
                         label=label, group=group)
                    for x, label, group in [(56, 1, "a"), (102, 1, "b"),
                                            (35, 0, "a"), (80, 0, "b")]
                ]
                model = await call("train_active_model", source="regions", samples=examples)
                self.assertEqual(model["counts"]["total"], 4)
                self.assertEqual((await call("get_active_model"))["revision"], model["revision"])
                local = await call("start_active_scan", layer="Poly", rois=[[0, 0, 180, 128]],
                                   pitch=12, adaptive=True, use_model=True)
                for _ in range(250):
                    state = await call("get_analysis_job", job_id=local["job_id"])
                    if state["status"] in ("failed", "completed"):
                        break
                    await asyncio.sleep(.1)
                self.assertEqual(state["status"], "completed", state)
                page = await call("list_active_candidates", job_id=local["job_id"], kind="transistor")
                self.assertEqual(page["model_summary"]["revision"], model["revision"])
                self.assertTrue(page["adaptive"])
                self.assertIn("ml_score", page["candidates"][0])
                self.assertEqual(page["candidates"][0]["status"], "candidate")
                self.assertNotIn("model_summary", await call("list_active_candidates", job_id=key))
                frames = await client.call_tool("get_active_preview", {"job_id": key})
                self.assertFalse(frames.isError, str(frames.content)[:300])
                images = [x for x in frames.content if x.type == "image"]
                self.assertEqual(len(images), 3)
                with Image.open(BytesIO(base64.b64decode(images[-1].data))) as overlay:
                    self.assertEqual(overlay.size, (180, 128))
                    self.assertEqual(overlay.mode, "RGB")
                added = await call("review_active_candidate", job_id=key, candidate_id="T1")
                self.assertEqual(added["status"], "candidate")
                self.assertEqual(added["provenance"]["active_job_id"], key)
                stale = await client.call_tool(
                    "review_active_candidate", dict(job_id=key, candidate_id="T1")
                )
                self.assertTrue(stale.isError)
                await call(
                    "review_active_candidate",
                    job_id=key,
                    candidate_id="T1",
                    expected_revision=added["revision"],
                    status="rejected",
                    note="Synthetic test",
                )
                after = await call("list_active_candidates", job_id=key)
                self.assertEqual(after["candidates"][0]["review"]["status"], "rejected")
                bad = await client.call_tool("list_active_candidates", dict(job_id=key, index=1))
                self.assertTrue(bad.isError)

        with tempfile.TemporaryDirectory() as d:
            project = Path(d)
            raw = np.full((128, 180), 36000, np.uint16)
            raw[42:84, 24:146] += 9
            raw[12:110, 56:62] += 32
            raw[12:110, 102:108] += 32
            tifffile.imwrite(project / "poly.tif", raw, bigtiff=True)
            with closing(sqlite3.connect(project / "project.sqlite3")) as db, db:
                db.execute("CREATE TABLE layers(name TEXT PRIMARY KEY, path TEXT)")
                db.execute("INSERT INTO layers VALUES('Poly','poly.tif')")
            asyncio.run(run(project))


if __name__ == "__main__":
    unittest.main()
