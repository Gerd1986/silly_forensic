"""Fresh headless project creation, path constraints, dynamic session and background jobs."""
import asyncio
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
import hashlib
from contextlib import closing

import numpy as np
import tifffile
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from siliconre.project_session import ProjectSession


def make_tiles(folder):
    folder.mkdir()
    data=np.random.default_rng(42).integers(32000,32030,(128,218),dtype=np.uint16)
    tifffile.imwrite(folder/"Tile_001-001.tif",data[:,:128])
    tifffile.imwrite(folder/"Tile_001-002.tif",data[:,90:])
    return data


class ProjectSessionTests(unittest.TestCase):
    def test_pinned_paths_and_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/"projects"
            env={"SILICONRE_PROJECT_ROOTS":str(root),"SILICONRE_SOURCE_ROOTS":str(Path(temp)/"source")}
            s=ProjectSession(env)
            self.assertFalse(s.describe()["active"])
            first=s.create("first")["project"]
            second=s.create("second",activate=False)["project"]
            with s.pin():
                self.assertEqual(Path(s),Path(first))
                s.open(second)
                self.assertEqual(Path(s),Path(first))
            self.assertEqual(Path(s),Path(second))
            self.assertEqual(ProjectSession(env).describe()["project"],second)
            with self.assertRaises((ValueError,OSError)):
                s.create("first")
            for name in ("../escape","a/b","C:evil","NUL",".."):
                with self.assertRaises(ValueError):
                    s.create(name)
            with self.assertRaises(ValueError):
                s.open(str(Path(temp)/"outside"))
            self.assertEqual(s.list_projects()["total"],2)
            with closing(sqlite3.connect(Path(first)/"project.sqlite3")) as db:
                tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertTrue({"layers","markers","trace_candidates","alignments"}<=tables)
            outside=Path(temp)/"outside";outside.mkdir()
            with self.assertRaises(ValueError):s.resolve_source(str(outside))

    def test_explicit_project_root_restricts_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            home=Path(temp)
            existing=home/"original";existing.mkdir()
            with closing(sqlite3.connect(existing/"project.sqlite3")) as db:
                db.execute("CREATE TABLE layers(name TEXT PRIMARY KEY,path TEXT)")
                db.commit()
            s=ProjectSession({"SILICONRE_PROJECT":str(existing),
                        "SILICONRE_PROJECT_ROOTS":str(home/"allowed"),
                        "SILICONRE_SOURCE_ROOTS":str(home/"source")})
            self.assertFalse(s.describe()["active"])
            self.assertEqual(s.describe()["allowed_source_roots"],[str((home/"source").resolve())])
            with self.assertRaises(ValueError):
                s.open(str(existing))


class MCPProjectLifecycleTests(unittest.TestCase):
    def test_stdio_create_inspect_queue_switch_and_preserve_sources(self):
        async def exercise(root):
            sources=root/"sources"
            data=make_tiles(sources)
            hashes={p.name:hashlib.sha256(p.read_bytes()).digest() for p in sources.glob("*.tif")}
            exe=os.environ.get("SILICONRE_TEST_MCP_EXECUTABLE")
            env={**os.environ,"SILICONRE_PROJECT":"",
                 "SILICONRE_PROJECT_ROOTS":str(root/"projects"),
                 "SILICONRE_SOURCE_ROOTS":str(sources)}
            params=StdioServerParameters(command=exe or sys.executable,
                args=[] if exe else [str(Path(__file__).resolve().parents[1]/"siliconre"/"mcp_server.py")],
                env=env)
            async with stdio_client(params) as streams, ClientSession(*streams) as s:
                await s.initialize()
                async def call(tool_name,error=False,**args):
                    reply=await s.call_tool(tool_name,args)
                    self.assertEqual(bool(reply.isError),error,str(reply.content)[:500])
                    if error:return
                    if reply.structuredContent is not None:
                        return reply.structuredContent.get("result",reply.structuredContent)
                    return json.loads(reply.content[0].text)
                start=await call("get_active_project")
                self.assertFalse(start["active"])
                await call("list_layers",True)
                info=await call("inspect_image_folder",folder=str(sources),limit=1)
                self.assertEqual(info["total_files"],2)
                self.assertEqual(info["files"][0]["bits"],16)
                self.assertEqual(info["next_offset"],1)
                self.assertEqual(info["page_bit_depth_counts"],{"16":1})
                await call("inspect_image_folder",True,folder=str(root))
                a=await call("create_project",name="first")
                await call("create_project",True,name="first")
                await call("create_project",True,name="../escape")
                await call("open_project",True,path=str(root))
                b=await call("create_project",name="second",activate=False)
                self.assertEqual((await call("get_active_project"))["project"],a["project"])
                self.assertEqual((await call("list_projects"))["total"],2)
                j=await call("start_stitch_job",folder=str(sources),layer_name="M1")
                self.assertEqual(j["project"],a["project"])
                self.assertIn(j["status"],("queued","running","completed"))
                await call("open_project",path=b["project"])
                for _ in range(300):
                    j=await call("get_stitch_progress",job_id=j["job_id"])
                    if j["status"] in ("completed","failed","cancelled"):
                        break
                    await asyncio.sleep(.05)
                self.assertEqual(j["status"],"completed",j)
                self.assertEqual(j["percent"],100)
                self.assertEqual((await call("list_layers")),[])
                await call("open_project",path=a["project"])
                self.assertEqual((await call("get_active_project"))["layers"],["M1"])
                m=await call("get_image_metadata",layer="M1")
                self.assertEqual(m["bits"],16)
                np.testing.assert_array_equal(tifffile.imread(j["result"]["image"]),data)
                await call("start_stitch_job",True,folder=str(sources),layer_name="M1")
                self.assertEqual((await call("list_stitch_jobs"))[0]["job_id"],j["job_id"])
                self.assertEqual({p.name:hashlib.sha256(p.read_bytes()).digest()
                                  for p in sources.glob("*.tif")},hashes)
            # Default (no explicit project) restarts on the last selected project.
            async with stdio_client(params) as streams, ClientSession(*streams) as s:
                await s.initialize()
                reply=await s.call_tool("get_active_project",{})
                self.assertFalse(reply.isError,str(reply.content))
                obj=reply.structuredContent or json.loads(reply.content[0].text)
                self.assertEqual(obj["project"],a["project"])
        with tempfile.TemporaryDirectory() as temp:
            asyncio.run(exercise(Path(temp)))


class StitchQueueCancellationTests(unittest.TestCase):
    def test_running_and_queued_cancellation(self):
        import threading
        import time
        from unittest.mock import patch
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"siliconre"))
        from stitch_jobs import StitchJobs
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source=root/"source";make_tiles(source)
            projects=ProjectSession({"SILICONRE_PROJECT_ROOTS":str(root/"projects"),
                                      "SILICONRE_SOURCE_ROOTS":str(source)})
            p=Path(projects.create("new")["project"])
            jobs=StitchJobs(projects)
            entered=threading.Event();proceed=threading.Event()
            import analysis_jobs
            workers=[]
            def run_local(project):
                thread=threading.Thread(target=analysis_jobs.run_worker,args=(project,))
                thread.start()
                workers.append(thread)
            def controlled_import(db,project,folder,name,overlap,progress,on_publish=None):
                entered.set()
                if not proceed.wait(5):
                    raise RuntimeError("Test worker timed out")
                progress(500,1000,"Checkpoint")  # cancellation must interrupt
                raise AssertionError("Cancellation not checked")
            with (patch.dict(os.environ, {"SILICONRE_SOURCE_ROOTS":str(source)}),
                  patch("analysis_jobs.launch",side_effect=run_local),
                  patch("analysis_jobs.runs.import_folder",side_effect=controlled_import)):
                try:
                    first=jobs.start(str(source),"M1",None)
                    self.assertTrue(entered.wait(5))
                    second=jobs.start(str(source),"M2",None)
                    self.assertEqual(jobs.cancel(second["job_id"])["status"],"cancelled")
                    self.assertTrue(jobs.cancel(first["job_id"])["cancel_requested"])
                finally:
                    proceed.set()
                for thread in workers:
                    thread.join(10)
                    self.assertFalse(thread.is_alive())
                for _ in range(200):
                    if jobs.get(first["job_id"])["status"]=="cancelled":
                        break
                    time.sleep(.025)
                self.assertEqual(jobs.get(first["job_id"])["status"],"cancelled")
                self.assertEqual(jobs.get(second["job_id"])["status"],"cancelled")
                with closing(sqlite3.connect(p/"project.sqlite3")) as db:
                    self.assertEqual(db.execute("SELECT COUNT(*) FROM layers").fetchone()[0],0)
