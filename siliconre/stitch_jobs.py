"""Compatibility facade for durable stitch jobs and pinned in-session handles."""

import math
import threading
from mcp.types import ToolAnnotations
import analysis_jobs as jobs
import stack_model as stack


class StitchJobs:
    def __init__(self, projects):
        self.projects = projects
        self.handles = {}
        self.lock = threading.RLock()

    def start(self, folder, layer_name, overlap_percent):
        if overlap_percent is not None and (
            len(overlap_percent) != 2
            or not all(math.isfinite(v) and 0 < v < 100 for v in overlap_percent)
        ):
            raise ValueError("Provide two overlap percentages between 0 and 100")
        project = self.projects.current()
        source, files = self.projects.source_files(folder)
        if len(files) < 2:
            raise ValueError("The folder must contain at least two image tiles")
        revision = stack.fingerprint([stack.stamp(p) for p in files])
        job = jobs.submit(
            project,
            "stitch",
            layer=layer_name,
            folder=str(source),
            source_count=len(files),
            source_revision=revision,
            overlap_percent=overlap_percent,
        )
        with self.lock:
            self.handles[job["job_id"]] = project
        return job

    def _project(self, key):
        with self.lock:
            project = self.handles.get(key)
        project = project or self.projects.current()
        if jobs.get(project, key)["kind"] != "stitch":
            raise ValueError("Not a stitching job")
        return project

    def get(self, key):
        return jobs.get(self._project(key), key)

    def list(self, limit):
        return jobs.recent(self.projects.current(), limit, "stitch")

    def cancel(self, key):
        return jobs.control(self._project(key), key, "cancel")


def register(server, projects):
    queue = StitchJobs(projects)
    reader = ToolAnnotations(readOnlyHint=True)
    writer = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False)

    @server.tool(annotations=writer)
    def start_stitch_job(
        folder: str, layer_name: str, overlap_percent: list[float] | None = None
    ) -> dict:
        """Queue a persistent native-depth mosaic. On interruption resume_analysis rebuilds staging."""
        return queue.start(folder, layer_name, overlap_percent)

    @server.tool(annotations=reader)
    def get_stitch_progress(job_id: str) -> dict:
        """Read a saved job. After reconnect, open its project first."""
        return queue.get(job_id)

    @server.tool(annotations=reader)
    def list_stitch_jobs(limit: int = 50) -> list[dict]:
        """List saved stitch jobs in the selected project, newest first."""
        return queue.list(limit)

    @server.tool(annotations=writer)
    def cancel_stitch_job(job_id: str) -> dict:
        """Stop at a progress boundary. Previously published layers remain untouched."""
        return queue.cancel(job_id)
