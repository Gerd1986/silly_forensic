"""Real client disconnect, durable server restart and registered family analysis."""

import asyncio
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
import subprocess
import tempfile
import unittest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import numpy as np
import tifffile


def fixture(p):
    data = np.random.default_rng(42).integers(32000, 32007, (128, 396), dtype=np.uint16)
    cell = data[:, 0:128].copy()
    cell[:, 64:] += 5
    data[:, :128] = cell
    data[:, 134:262] = cell[:, ::-1]
    data[:, 268:] = cell
    with closing(sqlite3.connect(p / "project.sqlite3")) as db, db:
        db.execute("CREATE TABLE layers(name TEXT PRIMARY KEY, path TEXT)")
        for name in ("Poly", "M1"):
            path = p / (name + ".tif")
            tifffile.imwrite(path, data, bigtiff=True)
            db.execute("INSERT INTO layers VALUES(?,?)", (name, str(path)))
    return cell


class DurableMCPTests(unittest.TestCase):
    def test_disconnect_resume_and_consensus(self):
        async def run(p):
            cell = fixture(p)
            exe = os.environ.get("SILICONRE_TEST_MCP_EXECUTABLE")
            params = StdioServerParameters(
                command=exe or sys.executable,
                args=[]
                if exe
                else [str(Path(__file__).resolve().parents[1] / "siliconre" / "mcp_server.py")],
                env={**os.environ, "SILICONRE_PROJECT": str(p)},
            )

            async def call(tool, **kw):
                reply = await client.call_tool(tool, kw)
                self.assertFalse(reply.isError, str(reply.content)[:600])
                v = reply.structuredContent
                if v is not None:
                    return v["result"] if set(v) == {"result"} else v
                return json.loads(reply.content[0].text)

            async def wait(key):
                for _ in range(250):
                    job = await call("get_analysis_job", job_id=key)
                    if job["status"] in ("failed", "completed"):
                        self.assertEqual(job["status"], "completed", job)
                        return job["result"]
                    await asyncio.sleep(0.1)
                self.fail("worker timeout")

            # Windows MCP clients put descendants in a kill-on-close Job Object.
            # Exercise the supported independent monitor, outside the stdio session.
            # On POSIX the standalone job itself suffices.
            monitor = None
            if sys.platform == "win32":
                monitor = subprocess.Popen(
                    [params.command, *params.args, "--watch-project", str(p)],
                    env=params.env,
                    stdin=subprocess.DEVNULL,
                )
            try:
                async with stdio_client(params) as streams, ClientSession(*streams) as client:
                    await client.initialize()
                    self.assertEqual((await call("get_active_project"))["server_version"], "1.20.1")
                    batch = await call(
                        "start_analysis_job",
                        kind="histogram",
                        layer="Poly",
                        rois=[[0, 0, 128, 128]] * 12,
                        bins=65536,
                    )
                # Do not open a second server until the independent worker has finished.
                for _ in range(250):
                    with closing(sqlite3.connect(p / "project.sqlite3")) as db:
                        state = db.execute(
                            "SELECT status FROM analysis_jobs WHERE job_id=?", (batch["job_id"],)
                        ).fetchone()[0]
                    if state in ("completed", "failed"):
                        break
                    await asyncio.sleep(0.1)
                self.assertEqual(state, "completed")
            finally:
                if monitor is not None:
                    self.assertIsNone(monitor.poll())
                    monitor.terminate()
                    monitor.wait(timeout=10)
            async with stdio_client(params) as streams, ClientSession(*streams) as client:
                await client.initialize()
                history = await call("list_analysis_jobs")
                self.assertEqual(history[0]["job_id"], batch["job_id"])
                hist = await call(
                    "get_analysis_histogram",
                    job_id=batch["job_id"],
                    index=11,
                    start_bin=32000,
                    limit=20,
                )
                self.assertEqual(sum(hist["counts"]), cell.size)
                for xy in ([2, 2], [60, 2]):
                    await call(
                        "upsert_stack_anchor",
                        source_layer="M1",
                        target_layer="Poly",
                        source_xy=xy,
                        target_xy=xy,
                    )
                t = await call(
                    "save_cell_template",
                    name="A",
                    reference="Poly",
                    layers=["Poly"],
                    roi=[0, 0, 128, 128],
                    pins={},
                    excludes={"Poly": [[0, 0, 3, 3]]},
                )
                scan = (await call("scan_cell_families", template_ids=[t["id"]], threshold=0.99))[0]
                self.assertEqual((await wait(scan["job_id"]))["hits"], 2)
                family = await call(
                    "build_cell_consensus", search_id=scan["search_id"], layer="Poly", overlay="M1"
                )
                key = family["job_id"]
                summary = await wait(key)
                self.assertEqual(len(summary["cells"]), 3)
                self.assertGreater(summary["review_count"], 0)
                data = await call("get_consensus_values", job_id=key, x=6, y=25, index=1)
                v = data["values"][0][0]
                self.assertEqual(
                    (v["median"], v["mean"], v["mad"], v["count"]), (cell[25, 6], cell[25, 6], 0, 3)
                )
                hidden = await call("get_consensus_values", job_id=key, x=1, y=1)
                self.assertIsNone(hidden["values"][0][0]["median"])
                view = await client.call_tool("get_analysis_preview", dict(job_id=key, index=1))
                self.assertFalse(view.isError, str(view.content)[:200])
                self.assertEqual(sum(b.type == "image" for b in view.content), 6)
                self.assertGreater(len((await call("get_open_questions", job_id=key))["points"]), 0)
                coverage = await call("get_analysis_coverage")
                self.assertEqual(coverage["jobs"]["completed"], 3)
                self.assertEqual(coverage["instances"]["candidate"], 2)

        with tempfile.TemporaryDirectory() as d:
            asyncio.run(run(Path(d)))
