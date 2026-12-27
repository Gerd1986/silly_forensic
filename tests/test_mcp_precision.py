"""Use the real stdio client against the Python and packaged Windows servers."""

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
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import numpy as np
import tifffile


class PrecisionMCPTests(unittest.TestCase):
    def test_stack_proposal_refit_activate_reconnect_and_restore(self):
        async def run(p):
            rng = np.random.default_rng(42)
            image = cv2.GaussianBlur(
                rng.integers(31000, 33000, (320, 384), dtype=np.uint16), (0, 0), 1.6
            )
            with closing(sqlite3.connect(p / "project.sqlite3")) as db, db:
                db.execute("CREATE TABLE layers(name TEXT PRIMARY KEY, path TEXT)")
                for n, data in (("Poly", image), ("M1", np.roll(image, 5, axis=1))):
                    tifffile.imwrite(p / (n + ".tif"), data, bigtiff=True)
                    db.execute("INSERT INTO layers VALUES (?,?)", (n, n + ".tif"))
            exe = os.environ.get("SILICONRE_TEST_MCP_EXECUTABLE")
            params = StdioServerParameters(
                command=exe or sys.executable,
                args=[]
                if exe
                else [str(Path(__file__).resolve().parents[1] / "siliconre" / "mcp_server.py")],
                env={**os.environ, "SILICONRE_PROJECT": str(p)},
            )

            async def call(tool, **kwargs):
                r = await client.call_tool(tool, kwargs)
                self.assertFalse(r.isError, str(r.content)[:500])
                return (
                    r.structuredContent
                    if r.structuredContent is not None
                    else json.loads(r.content[0].text)
                )

            async def wait(key):
                for _ in range(300):
                    r = await call("get_analysis_job", job_id=key)
                    if r["status"] in ("failed", "completed"):
                        break
                    await asyncio.sleep(0.1)
                self.assertEqual(r["status"], "completed", r)
                self.assertTrue(r["result"]["ready"], r)

            async with stdio_client(params) as streams, ClientSession(*streams) as client:
                await client.initialize()
                job = await call(
                    "start_precision_stack",
                    reference="Poly",
                    layers=["M1"],
                    density=6,
                    focus=[40, 40, 180, 210],
                )
                key = job["job_id"]
                await wait(key)
                info = await call("get_precision_stack", job_id=key, role="fit", limit=1)
                self.assertEqual(info["selection"]["revision"], 0)
                view = await client.call_tool(
                    "get_precision_preview", dict(job_id=key, layer="M1", max_side=128)
                )
                self.assertFalse(view.isError, str(view.content)[:200])
                self.assertEqual(sum(f.type == "image" for f in view.content), 4)
                child = await call(
                    "refit_precision_stack", job_id=key, excluded_ids=[info["points"][0]["id"]]
                )
                key = child["job_id"]
                await wait(key)
                saved = await call("select_precision_stack", job_id=key, expected_revision=0)
                self.assertEqual(saved["revision"], 1)
            async with stdio_client(params) as streams, ClientSession(*streams) as client:
                await client.initialize()
                info = await call("get_precision_stack", role="excluded")
                self.assertEqual(info["selection"]["job_id"], key)
                self.assertEqual(info["matching"], 1)
                pt = await call("map_stack_point", source="M1", target="Poly", xy=[125.0, 70.0])
                np.testing.assert_allclose(pt["target_xy"], [120.0, 70.0], atol=0.2)
                for tool, args in (
                    (
                        "compare_layer_region",
                        dict(base_layer="Poly", overlay_layer="M1", x=5, y=5, width=80, height=80),
                    ),
                    (
                        "preview_stack",
                        dict(reference="M1", layers=["Poly"], roi=[10, 20, 128, 112]),
                    ),
                ):
                    r = await client.call_tool(tool, args)
                    self.assertFalse(r.isError, str(r.content)[:200])
                    self.assertIn(key, r.content[0].text)
                clear = await call("select_precision_stack", job_id="", expected_revision=1)
                self.assertEqual(clear["job_id"], "")

        with tempfile.TemporaryDirectory() as root:
            asyncio.run(run(Path(root)))
