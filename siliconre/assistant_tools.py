"""One write action and two optional inspection calls over the same desktop workflow."""

from mcp.types import ToolAnnotations
import assistant_plan
import project_assistant


def register(server, projects):
    reader = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
    writer = ToolAnnotations(
        readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False
    )

    @server.tool(annotations=reader)
    def preview_project_assistant(
        folder: str = "",
        folders: list[str] | None = None,
        overlap_percent: list[float] | None = None,
        pitch: int = 22,
        rois: list[list[int]] | None = None,
        max_regions: int = 3,
        auto_activate: bool = True,
    ) -> dict:
        """Optional read-only preflight. Discover Poly/M1 through M5, inspect image metadata
        and report ignored directories. No project needed. Same settings as start_project_assistant.
        """
        return assistant_plan.plan(
            projects, folder, folders, overlap_percent, pitch, rois, max_regions, auto_activate
        )

    @server.tool(annotations=writer)
    def start_project_assistant(
        name: str,
        folder: str = "",
        parent: str = "",
        folders: list[str] | None = None,
        overlap_percent: list[float] | None = None,
        pitch: int = 22,
        rois: list[list[int]] | None = None,
        max_regions: int = 3,
        auto_activate: bool = True,
    ) -> dict:
        """Create and activate a NEW project and queue the entire local analysis in one call.
        Only name is required. Defaults to the first allowed source (normally Downloads/bildlayer)
        and project root. Auto-detect Poly and consecutive metals, or pass 2..6 exact subfolder names
        in physical order. Accept single images, Tile_ROW-COL grids or small unordered 8-bit sets.
        Optional overlap_percent [horizontal,vertical] is for grids. Inspect quality and run precision
        stacking. Activate only a passing stack if auto_activate. Scan Poly (pitch 4..128 px) in up to
        max_regions (1..16) sampled windows or supply 1..16 disjoint rois [[x,y,w,h]].
        Draft multilayer nets only with a valid stack. Writes HTML/JSON. Never accepts evidence.
        Read get_project_assistant for progress. Use pause_analysis, resume_analysis, cancel_analysis
        with the returned job_id. A preview is not required.
        """
        return project_assistant.start(
            projects,
            name,
            folder,
            parent,
            folders=folders,
            overlap_percent=overlap_percent,
            pitch=pitch,
            rois=rois,
            max_regions=max_regions,
            auto_activate=auto_activate,
        )

    @server.tool(annotations=reader)
    def get_project_assistant(job_id: str = "", include_samples: bool = False) -> dict:
        """Read a project assistant job (latest by default) in the active project. Returns the plan,
        child progress, coverage, QC, candidate counts, net job IDs and local report paths.
        If paused for registration, review the proposal, activate a passing Poly stack and resume.
        Include raw sample statistics with include_samples. Job results are historical drafts.
        """
        return project_assistant.read(projects.current(), job_id, include_samples)
