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


class MultilayerMCPTests(unittest.TestCase):
    def test_multilayer_scan_review_trace_and_reconnect(self):
        async def run(p):
            first = np.zeros((90, 125), np.uint16)
            second = first.copy()
            via = first.copy()
            first[34:47, 10:95] = 33000
            first[56:70, 10:95] = 33000
            second[15:80, 56:69] = 62000
            cv2.circle(via, (62, 40), 3, 65535, -1)
            with closing(sqlite3.connect(p / "project.sqlite3")) as db, db:
                db.execute("CREATE TABLE layers(name TEXT PRIMARY KEY, path TEXT)")
                for n, data in (("M1", first), ("M2", second), ("V12", via)):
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
                self.assertEqual(r["result"]["nets"], 2)

            async with stdio_client(params) as streams, ClientSession(*streams) as client:
                await client.initialize()
                job = await call(
                    "start_multilayer_scan",
                    layers=["M1", "M2"],
                    roi=[4, 5, 116, 82],
                    levels=[15000, None],
                    same_grid=True,
                    via_masks=["V12"],
                )
                key = job["job_id"]
                await wait(key)
                info = await call("get_multilayer_scan", job_id=key, limit=1)
                self.assertEqual(info["total"], 2)
                self.assertEqual(info["next_offset"], 1)
                self.assertFalse(info["electrically_verified"])
                main = info["items"][0]["id"]
                info = await call(
                    "get_multilayer_scan", job_id=key, section="components", net_id=main
                )
                self.assertEqual(info["total"], 2)
                info = await call(
                    "get_multilayer_scan", job_id=key, section="links", state="proposed"
                )
                self.assertEqual(info["revision"], 0)
                link = info["items"][0]["id"]
                point = await call("locate_multilayer_point", job_id=key, xy=[62, 62])
                self.assertEqual(len({h["net_id"] for h in point["hits"]}), 2)
                view = await client.call_tool(
                    "get_multilayer_preview", dict(job_id=key, layer="M2", link_id=link, window=64)
                )
                self.assertFalse(view.isError, str(view.content)[:200])
                self.assertEqual(sum(f.type == "image" for f in view.content), 1)
                query = dict(job_id=key, source="L1.1", target="L2.1", reviewed_only=True)
                self.assertFalse((await call("trace_multilayer_net", **query))["connected"])
                rv = await call(
                    "review_multilayer_link",
                    job_id=key,
                    link_id=link,
                    decision="accepted",
                    expected_revision=0,
                    note="mask checked",
                )
                self.assertEqual(rv["revision"], 1)
                study = await call("create_net_study", name="Interconnects", job_id=key)
            async with stdio_client(params) as streams, ClientSession(*streams) as client:
                await client.initialize()
                traced = await call("trace_multilayer_net", **query)
                self.assertTrue(traced["connected"])
                self.assertEqual(traced["steps"][0]["link_id"], link)
                history = await call("get_multilayer_scan", job_id=key, section="history")
                self.assertEqual(history["items"][0]["note"], "mask checked")
                rv = await call(
                    "review_multilayer_link",
                    job_id=key,
                    link_id=link,
                    decision="rejected",
                    expected_revision=1,
                )
                self.assertEqual(rv["revision"], 2)
                self.assertFalse((await call("trace_multilayer_net", **query))["connected"])
                check = await call("get_net_study", study_id=study["study_id"])
                self.assertTrue(check["stale"])

        with tempfile.TemporaryDirectory() as root:
            asyncio.run(run(Path(root)))
