"""MCP operations for the tile-grid import and seam review workflow."""

from mcp.types import ToolAnnotations
import stitch_runs as runs


def register(server, project, read, write, image_result):
    reader = ToolAnnotations(readOnlyHint=True)
    writer = ToolAnnotations(readOnlyHint=False, destructiveHint=False)

    @server.tool(annotations=writer)
    def import_tile_grid(
        folder: str, layer_name: str, overlap_percent: list[float] | None = None
    ) -> dict:
        """Stitch a local folder of Tile_ROW-COL images into a new BigTIFF layer. Optional horizontal/vertical overlap percentages."""
        # Legacy synchronous endpoint shares the configured source-root checks.
        if hasattr(project,"source_files"):
            folder,_=project.source_files(folder)
            folder=str(folder)
        with write() as db:
            return runs.import_folder(db, project, folder, layer_name, overlap_percent)

    @server.tool(annotations=writer)
    def start_seam_refinement(layer: str, seam_indices: list[int] | None = None) -> dict:
        """Start a persistent second pass on flagged seams, or specified zero-based manifest edge indices."""
        with write() as db:
            return runs.start(db, project, layer, seam_indices)

    @server.tool(annotations=reader)
    def list_stitch_runs() -> list[dict]:
        """List saved stitch run IDs, revisions, progress, and published versions."""
        with read() as db:
            return runs.list_runs(db)

    @server.tool(annotations=writer)
    def advance_seam_refinement(run_id: str, expected_revision: int, count: int = 1) -> dict:
        """Measure 1..32 seams, commit the batch and return a resumable cursor. Stop calling to pause."""
        with write() as db:
            return runs.advance(db, project, run_id, expected_revision, count)

    @server.tool(annotations=writer)
    def solve_stitch_layout(run_id: str, expected_revision: int) -> dict:
        """Reconcile measured offsets across the grid and evaluate actual placements on withheld image patches."""
        with write() as db:
            return runs.finalize(db, project, run_id, expected_revision)

    @server.tool(annotations=reader)
    def list_stitch_seams(run_id: str, offset: int = 0, limit: int = 50) -> dict:
        """Read seam decisions, before/after scores and geometric residuals for one page."""
        with read() as db:
            return runs.inspect_run(db, run_id, offset, limit)

    @server.tool(annotations=reader)
    def compare_stitch_seam(run_id: str, seam_index: int, check_number: int = 0):
        """Show red/cyan overlap at the same held-out patch before and after registration."""
        with read() as db:
            return image_result(*runs.compare(db, project, run_id, seam_index, check_number))

    @server.tool(annotations=writer)
    def publish_stitch_version(run_id: str, expected_revision: int, layer_name: str) -> dict:
        """Write a separate BigTIFF mosaic and manifest and register them as a new layer in this project."""
        with write() as db:
            return runs.publish(db, project, run_id, expected_revision, layer_name)
