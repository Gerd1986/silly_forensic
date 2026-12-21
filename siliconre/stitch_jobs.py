"""Session-local, one-worker stitching queue, independent of active project switching."""
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import math
import queue
import sqlite3
import threading
from uuid import uuid4

from mcp.types import ToolAnnotations
import stitch_runs as runs

TERMINAL={"completed","failed","cancelled"}


def now():
    return datetime.now(timezone.utc).isoformat()


class StitchJobs:
    def __init__(self,projects):
        self.projects=projects
        self.lock=threading.RLock()
        self.pending=queue.Queue()
        self.records={}
        self.events={}
        self.worker=None

    def _snapshot(self,ident):
        if ident not in self.records:
            raise ValueError("Unknown stitch job in this server session")
        return dict(self.records[ident])

    def start(self,folder,layer_name,overlap_percent):
        if not isinstance(layer_name,str) or not layer_name.strip() or len(layer_name)>200:
            raise ValueError("Provide a new layer name (1..200 characters)")
        if overlap_percent is not None and (len(overlap_percent)!=2 or not all(
                math.isfinite(v) and 0<v<100 for v in overlap_percent)):
            raise ValueError("Provide two overlap percentages between 0 and 100")
        project=self.projects.current() # concrete immutable Path, not project proxy
        source,files=self.projects.source_files(folder)
        if len(files)<2:
            raise ValueError("The folder must contain at least two image tiles")
        db=project/"project.sqlite3"
        if not db.is_file():
            raise ValueError("Active project database no longer exists")
        with closing(sqlite3.connect(db.as_uri()+"?mode=ro",uri=True)) as cx:
            runs.layer_name_available(cx,layer_name)
        with self.lock:
            active=[r for r in self.records.values() if r["status"] not in TERMINAL]
            if len(active)>=32:
                raise ValueError("At most 32 queued/running stitch jobs")
            if any(r["project"]==str(project) and r["layer"].casefold()==layer_name.casefold()
                   for r in active):
                raise ValueError("A stitch job for this project layer is already queued")
            # Bound old in-memory records, preserving active jobs and their IDs.
            while len(self.records)>=256:
                old=next((k for k,v in self.records.items() if v["status"] in TERMINAL),None)
                if old is None:
                    raise ValueError("Job history full")
                del self.records[old];del self.events[old]
            ident=uuid4().hex
            self.records[ident]=dict(job_id=ident,project=str(project),folder=str(source),
                layer=layer_name,source_count=len(files),overlap_percent=overlap_percent,
                status="queued",done=0,total=1000,percent=0.,message="Queued",
                created_at=now(),updated_at=now(),cancel_requested=False,result=None,error=None)
            self.events[ident]=threading.Event()
            self.pending.put(ident)
            if self.worker is None:
                self.worker=threading.Thread(target=self._work,name="siliconre-stitch",daemon=True)
                self.worker.start()
            return self._snapshot(ident)

    def get(self,job_id):
        with self.lock:
            return self._snapshot(job_id)

    def list(self,limit):
        if not 1<=limit<=100:
            raise ValueError("limit must be 1..100")
        with self.lock:
            return [dict(r) for r in reversed(list(self.records.values()))][:limit]

    def cancel(self,job_id):
        with self.lock:
            r=self._snapshot(job_id)
            if r["status"] not in TERMINAL:
                self.events[job_id].set()
                self.records[job_id].update(cancel_requested=True,updated_at=now(),
                    message="Cancellation requested; waiting for safe checkpoint")
                if r["status"]=="queued":
                    self.records[job_id].update(status="cancelled",message="Cancelled before start")
            return self._snapshot(job_id)

    def _work(self):
        while True:
            ident=self.pending.get()
            try:
                with self.lock:
                    if ident not in self.records or self.records[ident]["status"]=="cancelled":
                        continue
                    rec=self._snapshot(ident)
                    event=self.events[ident]
                    self.records[ident].update(status="running",message="Checking source tiles",updated_at=now())
                def progress(done,total,message):
                    if event.is_set():
                        raise InterruptedError("Cancelled at stitching checkpoint")
                    with self.lock:
                        self.records[ident].update(done=int(done),total=int(total),
                            percent=100*done/max(1,total),message=str(message),updated_at=now())
                try:
                    progress(0,1000,"Checking source tiles")
                    project=Path(rec["project"])
                    source,_=self.projects.source_files(rec["folder"])
                    db=project/"project.sqlite3"
                    if not db.is_file():
                        raise ValueError("Project was removed before the job started")
                    with closing(sqlite3.connect(db.as_uri()+"?mode=rw",uri=True,timeout=30)) as cx:
                        with cx:
                            result=runs.import_folder(cx,project,str(source),rec["layer"],
                                                      rec["overlap_percent"],progress=progress)
                    outcome=dict(status="completed",done=1000,total=1000,percent=100.,
                                 message="Mosaic published",result=result)
                except InterruptedError as exc:
                    outcome=dict(status="cancelled",message="Cancelled before publication",error=str(exc))
                except Exception as exc:
                    outcome=dict(status="failed",message="Stitching failed",error=f"{type(exc).__name__}: {exc}")
                with self.lock:
                    self.records[ident].update(**outcome,updated_at=now())
            finally:
                self.pending.task_done()


def register(server, projects):
    jobs=StitchJobs(projects)
    reader=ToolAnnotations(readOnlyHint=True)
    writer=ToolAnnotations(readOnlyHint=False,destructiveHint=False,idempotentHint=False)

    @server.tool(annotations=writer)
    def start_stitch_job(folder: str, layer_name: str,
                         overlap_percent: list[float] | None = None) -> dict:
        """Queue a native-depth grid mosaic for the active project and return immediately.
        Poll get_stitch_progress. One worker builds mosaics in order; originals are read-only.
        The job keeps its initial project even if open_project is called later.
        """
        return jobs.start(folder,layer_name,overlap_percent)

    @server.tool(annotations=reader)
    def get_stitch_progress(job_id: str) -> dict:
        """Read queue/running/terminal status, phase, progress and publication results.
        Job IDs are valid for this MCP server process; mosaics persist on disk.
        """
        return jobs.get(job_id)

    @server.tool(annotations=reader)
    def list_stitch_jobs(limit: int = 50) -> list[dict]:
        """List recent jobs in this MCP server process, with captured project paths."""
        return jobs.list(limit)

    @server.tool(annotations=writer)
    def cancel_stitch_job(job_id: str) -> dict:
        """Request cooperative cancellation. Completion may win a late cancellation race.
        No existing layer or source image is deleted.
        """
        return jobs.cancel(job_id)
