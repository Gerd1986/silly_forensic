"""GUI/MCP project inventory and stdio tools for stack and cell work."""

import json

import cell_library as cells
import stack_model as stack
from image_regions import layer_path, render_region


def state(db):
    library = []
    if stack.exists(db, "cell_templates"):
        for key, rev, body in db.execute(
            "SELECT id,rev,json_remove(body,'$.samples') FROM cell_templates ORDER BY id"
        ):
            library.append(dict(json.loads(body), id=key, revision=rev))
    return dict(
        layers=[r[0] for r in db.execute("SELECT name FROM layers ORDER BY name")],
        settings=stack.settings(db),
        anchors=stack.records(db, "stack_anchors"),
        templates=library,
        searches=stack.records(db, "cell_searches"),
    )


def anchor_detail(db, project, anchor_id, side=128):
    if not 16 <= side <= 1024:
        raise ValueError("Choose a crop width of 16..1024 original pixels")
    a = stack.get(db, "stack_anchors", anchor_id)
    frames = []
    coordinates = {}
    for layer, point in a["ends"].items():
        path = layer_path(db, project, layer)
        xy = stack.locate(path, point)
        coords = [xy[0] - side / 2, xy[1] - side / 2, side, side]
        gray, mask, _ = render_region(path, coords, max(64, side))
        frames.append((layer, gray, mask))
        coordinates[layer] = dict(xy=xy, roi=coords)
    return dict(anchor=a, endpoints=coordinates), frames


def register(server, project, read, write, image_result):
    from mcp.types import ToolAnnotations

    reader = ToolAnnotations(readOnlyHint=True)
    writer = ToolAnnotations(readOnlyHint=False, destructiveHint=False)

    @server.tool(annotations=reader)
    def get_project_state() -> dict:
        """List layer names, reference and calibration, anchors, templates, search cursors and revisions."""
        with read() as db:
            db.execute("BEGIN")
            from precision_jobs import status
            result = state(db)
            result["precision"] = status(db, project)
            return result

    @server.tool(annotations=writer)
    def configure_stack(
        reference: str,
        pixel_size_um: list[float] | None = None,
        model: str = "similarity",
        expected_revision: int = 0,
    ) -> dict:
        """Set the project reference, optional calibrated X/Y micrometres per pixel and anchor fit model."""
        with write() as db:
            return stack.configure(db, project, reference, pixel_size_um, model, expected_revision)

    @server.tool(annotations=writer)
    def upsert_stack_anchor(
        source_layer: str,
        source_xy: list[float],
        target_layer: str,
        target_xy: list[float],
        role: str = "fit",
        label: str = "",
        anchor_id: str | None = None,
        expected_revision: int | None = None,
    ) -> dict:
        """Save an original-pixel landmark pair. Roles are fit, check or disabled. Edits require revision."""
        with write() as db:
            return stack.save_anchor(
                db,
                project,
                source_layer,
                source_xy,
                target_layer,
                target_xy,
                role,
                label,
                anchor_id,
                expected_revision,
            )

    @server.tool(annotations=reader)
    def get_stack_anchor_detail(anchor_id: str, side: int = 128):
        """Show separate original-image patches centered on each anchor endpoint and its tile coordinates."""
        with read() as db:
            db.execute("BEGIN")
            return image_result(*anchor_detail(db, project, anchor_id, side))

    @server.tool(annotations=reader)
    def preview_stack(reference: str, layers: list[str], roi: list[float], max_side: int = 768):
        """All selected layer PNGs on one reference ROI [x,y,width,height], with transform paths and check residuals."""
        with read() as db:
            db.execute("BEGIN")
            return image_result(*stack.preview(db, project, reference, layers, roi, max_side))

    @server.tool(annotations=writer)
    def save_cell_template(
        name: str,
        reference: str,
        layers: list[str],
        roi: list[int],
        pins: dict,
        excludes: dict | None = None,
        kind: str = "",
        evidence: str = "",
        template_id: str | None = None,
        expected_revision: int | None = None,
        expected_stack_revision: str | None = None,
    ) -> dict:
        """Save a multilayer rectangular footprint. Pins map names to {layer,xy:[x,y]} relative to its top-left.
        Excludes maps each layer to masked relative [x,y,width,height] rectangles. Omit kind for unknown function."""
        with write() as db:
            return cells.save_template(
                db,
                project,
                name,
                reference,
                layers,
                roi,
                pins,
                excludes,
                kind,
                evidence,
                template_id,
                expected_revision,
                expected_stack_revision,
            )

    @server.tool(annotations=writer)
    def find_cell_instances(
        template_id: str, roi: list[int] | None = None, threshold: float = 0.8
    ) -> dict:
        """Start a persistent mirrored-cell search, whole reference layer by default. Advance with advance_cell_search."""
        with write() as db:
            return cells.start_search(db, project, template_id, roi, threshold)

    @server.tool(annotations=writer)
    def advance_cell_search(
        search_id: str, expected_revision: int, action: str = "next", tiles: int = 1
    ) -> dict:
        """Process up to 16 tiles with separate atomic checkpoints, or pause/resume. Returns progress and revision."""
        if not 1 <= tiles <= 16:
            raise ValueError("Choose 1 to 16 tiles")
        for _ in range(tiles):
            with write() as db:
                job = cells.advance(db, project, search_id, expected_revision, action)
            expected_revision = job["revision"]
            if action != "next" or job["status"] == "complete":
                break
        return job

    @server.tool(annotations=reader)
    def list_cell_instances(search_id: str, limit: int = 50, offset: int = 0) -> list[dict]:
        """Ranked search hits, stable IDs, orientation, named pins, per-layer scores and reviews."""
        with read() as db:
            db.execute("BEGIN")
            return cells.hits(db, search_id, limit, offset)

    @server.tool(annotations=reader)
    def get_cell_comparison(instance_id: str):
        """Show oriented reference and match side by side in frame order for every layer, plus projected pins."""
        with read() as db:
            db.execute("BEGIN")
            return image_result(*cells.compare(db, project, instance_id))

    @server.tool(annotations=writer)
    def review_cell_instance(
        instance_id: str,
        expected_revision: int,
        status: str,
        note: str,
        trace_ids: dict[str, int] | None = None,
    ) -> dict:
        """Review a candidate, confirmed or rejected instance. Optional accepted per-pin traces link a typed cell to logic."""
        with write() as db:
            return cells.review(
                db, project, instance_id, expected_revision, status, note, trace_ids
            )
