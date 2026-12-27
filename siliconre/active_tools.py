"""MCP front end to the same OD analysis as the desktop."""

from mcp.types import ToolAnnotations
import active_detection as detector
import active_scan as scan
import analysis_jobs as jobs


def register(server, projects, image_result):
    reader = ToolAnnotations(readOnlyHint=True)
    writer = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False)

    @server.tool(annotations=writer)
    def start_active_scan(
        layer: str,
        rois: list[list[int]] | None = None,
        active_layer: str = "",
        contact_layer: str = "",
        well_layer: str = "",
        family_job_id: str = "",
        same_grid: bool = False,
        pitch: int = 22,
        min_area: int = 0,
        min_delta: float = 2.0,
        poly_polarity: str = "auto",
        active_polarity: str = "auto",
        contact_polarity: str = "bright",
        well_polarity: str = "bright",
        poly_level: float | None = None,
        active_level: float | None = None,
    ) -> dict:
        """Queue automatic Active (OD) and transistor detection from a Poly layer.
        Give 1..256 native [x,y,width,height] rois (8..1536 per side, 64 MP total)
        OR a completed consensus family_job_id with R0 first cell and reference=layer.
        Optional registered Active, contact and well mask layers must be distinct.
        Set same_grid only for known pixel-identical coordinates to bypass registration.
        pitch is flank distance (4..128 px), min_area=0 scales with pitch, min_delta
        is native contrast. Polarity auto/bright/dark. Levels are optional native cutoffs.
        Poll get_analysis_job. Use list_active_candidates and get_active_preview per index.
        """
        return jobs.submit(
            projects.current(),
            "active",
            layer=layer,
            rois=rois,
            active_layer=active_layer,
            contact_layer=contact_layer,
            well_layer=well_layer,
            family_job_id=family_job_id,
            same_grid=same_grid,
            pitch=pitch,
            min_area=min_area,
            min_delta=min_delta,
            poly_polarity=poly_polarity,
            active_polarity=active_polarity,
            contact_polarity=contact_polarity,
            well_polarity=well_polarity,
            poly_level=poly_level,
            active_level=active_level,
        )

    @server.tool(annotations=reader)
    def list_active_candidates(
        job_id: str,
        index: int = 0,
        kind: str = "",
        offset: int = 0,
        limit: int = 20,
        include_outlines: bool = False,
    ) -> dict:
        """Read a completed zero-based ROI of an Active job. Filter active, transistor or well.
        Source coordinates are Poly pixel edges. Bank A/B carry no source/drain assignment.
        Original suggestions stay candidates. Review decisions are in the separate review field.
        """
        if kind not in ("", "transistor", "active", "well") or not 1 <= limit <= 100 or offset < 0:
            raise ValueError("Choose a valid kind, a nonnegative offset and 1..100 entries")
        report, _ = scan.read(projects.current(), job_id, index)
        found = [c for c in report["candidates"] if not kind or c["kind"] == kind]
        page = found[offset : offset + limit]
        for c in page:
            if not include_outlines:
                c.pop("outline")
        return dict(
            report,
            candidates=page,
            matching=len(found),
            offset=offset,
            next_offset=offset + limit if offset + limit < len(found) else None,
        )

    @server.tool(annotations=reader)
    def get_active_preview(job_id: str, index: int = 0, mode: str = "comparison"):
        """Inspect one scan region. Modes comparison, overlay, gray, field, active,
        transistors, poly, contacts, wells. Display mappings never feed detection.
        """
        report, maps = scan.read(projects.current(), job_id, index)
        report.pop("candidates")
        report["colors_rgb"] = detector.COLORS
        frames = []
        if mode in ("gray", "comparison"):
            frames.append(("Poly · display stretch", maps["gray"], None))
        if mode in ("field", "comparison"):
            frames.append(("OD field · " + report["active_method"], maps["field"], maps["valid"]))
        if mode in ("overlay", "comparison"):
            frames.append(
                ("Active / Poly / gates / contact hints / wells", detector.overlay(maps), None)
            )
        if mode in detector.COLORS:
            frames.append((mode, maps[mode].astype("uint8") * 255, None))
        if not frames:
            raise ValueError("Unknown Active preview mode")
        return image_result(report, frames)

    @server.tool(annotations=writer)
    def review_active_candidate(
        job_id: str,
        candidate_id: str,
        index: int = 0,
        status: str = "candidate",
        note: str = "",
        expected_revision: int | None = None,
    ) -> dict:
        """Save one scan proposal as reversible research evidence on Poly.
        Status candidate, confirmed or rejected. A decision needs a note.
        Supply review.revision on update. This never edits devices, nets or source images.
        """
        return scan.review(
            projects.current(), job_id, index, candidate_id, status, note, expected_revision
        )
