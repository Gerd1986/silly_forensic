"""Use the real stdio client against the Python and packaged Windows servers."""

import asyncio
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import numpy as np
import tifffile


class CircuitMCPTests(unittest.TestCase):
    def test_stdio_shutdown_preserves_launcher_flush(self):
        executable = os.environ.get("SILICONRE_TEST_MCP_EXECUTABLE")
        command = (
            [executable]
            if executable
            else [
                sys.executable,
                "-c",
                "import sys; from mcp_server import server; server.run(transport='stdio'); "
                "sys.stdout.flush(); assert not sys.stdin.closed",
            ]
        )
        with tempfile.TemporaryDirectory() as root:
            with closing(sqlite3.connect(Path(root) / "project.sqlite3")) as db, db:
                db.execute("CREATE TABLE layers(name TEXT PRIMARY KEY, path TEXT)")
            result = subprocess.run(
                command,
                input=b"",
                capture_output=True,
                timeout=30,
                cwd=Path(__file__).resolve().parents[1] / "siliconre",
                env={**os.environ, "SILICONRE_PROJECT": root},
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(b"I/O operation on closed file", result.stderr)
        self.assertNotIn(b"Traceback", result.stderr)

    def test_schematic_simulate_reconnect_and_compare(self):
        async def run(p):
            first = np.zeros((80, 120), np.uint16)
            first[10:20, 10:110] = 40000
            with closing(sqlite3.connect(p / "project.sqlite3")) as db, db:
                db.execute("CREATE TABLE layers(name TEXT PRIMARY KEY, path TEXT)")
                for n, data in (("M1", first), ("M2", first)):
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
                ex = await call("create_circuit", source="example", example="nand")
                key = ex["circuit_id"]
                self.assertEqual(ex["devices"], 4)
                rows = await call(
                    "simulate_circuit",
                    circuit_id=key,
                    truth_inputs=["A", "B"],
                    probes=["Y"],
                    frame_limit=3,
                )
                self.assertEqual(rows["next_offset"], 3)
                self.assertEqual(rows["total"], 4)
                self.assertEqual([r["levels"]["Y"] for r in rows["frames"]], ["1"] * 3)
                plot = await client.call_tool(
                    "get_circuit_diagram",
                    dict(circuit_id=key, net_id="Y", steps=4, changes=dict(drives={"A": "clock"})),
                )
                self.assertFalse(plot.isError, str(plot.content)[:200])
                self.assertEqual(sum(f.type == "image" for f in plot.content), 2)
                self.assertEqual(json.loads(plot.content[0].text)["levels"]["Y"], "0")
                rv = await call(
                    "configure_circuit",
                    circuit_id=key,
                    expected_revision=1,
                    changes=dict(disabled=["N2"], names={"Y": "Test output"}),
                )
                self.assertEqual(rv["revision"], 2)
                stale = await client.call_tool(
                    "configure_circuit", dict(circuit_id=key, expected_revision=1, changes={})
                )
                self.assertTrue(stale.isError)
                job = await call(
                    "start_multilayer_scan",
                    layers=["M1", "M2"],
                    roi=[0, 0, 120, 80],
                    auto_spots=False,
                    same_grid=True,
                )
                await wait(job["job_id"])
                snap = await call("create_circuit", source="multilayer", job_id=job["job_id"])
                self.assertEqual(snap["devices"], 0)
                view = await client.call_tool(
                    "get_circuit_source", dict(circuit_id=snap["circuit_id"], net_id="N_L1_1")
                )
                self.assertFalse(view.isError, str(view.content)[:200])
                self.assertEqual(sum(f.type == "image" for f in view.content), 2)
            async with stdio_client(params) as streams, ClientSession(*streams) as client:
                await client.initialize()
                info = await call("get_circuit", circuit_id=key, section="devices")
                self.assertTrue(next(d for d in info["items"] if d["id"] == "N2")["disabled"])
                history = await client.call_tool("list_circuits", dict(circuit_id=key))
                self.assertFalse(history.isError)
                result = await call(
                    "compare_circuits",
                    circuit_id=key,
                    revision=1,
                    other_id=key,
                    other_revision=2,
                    inputs=["A", "B"],
                    outputs=["Y"],
                )
                self.assertEqual(result["counts"], dict(match=3, inconclusive=1, different=0))
                other = await call(
                    "create_circuit",
                    source="custom",
                    switches=[dict(id="M", kind="nmos", G="C", A="D", B="Q")],
                    settings=dict(drives={"D": "1", "C": "clock"}),
                )
                result = await call(
                    "simulate_circuit", circuit_id=other["circuit_id"], steps=4, probes=["Q"]
                )
                self.assertEqual([f["levels"]["Q"] for f in result["frames"]], ["Z", "1", "Z", "1"])

        with tempfile.TemporaryDirectory() as root:
            asyncio.run(run(Path(root)))
