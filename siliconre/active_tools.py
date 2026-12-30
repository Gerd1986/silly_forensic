"""MCP front end to the same OD analysis as the desktop."""

from mcp.types import ToolAnnotations
import active_detection as detector
import active_scan as scan
import analysis_jobs as jobs
import active_models
from pathlib import Path


def _brief(report):
    for key in ("candidates", "rejections", "finger_groups", "merged_regions"):
        report.pop(key, None)
    return report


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
        adaptive: bool = False,
        use_model: bool = False,
    ) -> dict:
        """Queue automatic Active (OD) and transistor detection from a Poly layer.
        Give 1..256 native [x,y,width,height] rois (8..1536 per side, 64 MP total)
        OR a completed consensus family_job_id with R0 first cell and reference=layer.
        Optional registered Active, contact and well mask layers must be distinct.
        Set same_grid only for known pixel-identical coordinates to bypass registration.
        pitch is flank distance (4..128 px), min_area=0 scales with pitch, min_delta
        is native contrast. Polarity auto/bright/dark. Levels are optional native cutoffs.
        Poll get_analysis_job. Use list_active_candidates and get_active_preview per index.
        Set adaptive=True for local thresholds and tracked centerlines. Explicit cutoffs win.
        use_model=True pins the current project's local optical classifier. Scores never
        confirm devices. list_active_diagnostics shows rejections, merges and finger groups.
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
            adaptive=adaptive,
            use_model=use_model,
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
                c.pop("centerline", None)
        _brief(report)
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
        transistors, poly, contacts, wells, rejected, merged. Display never feeds detection.
        """
        report, maps = scan.read(projects.current(), job_id, index)
        _brief(report)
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
            if mode not in maps:
                raise ValueError("This overlay is unavailable in the saved scan. Run a new scan.")
            frames.append((mode, maps[mode].astype("uint8") * 255, None))
        if not frames:
            raise ValueError("Unknown Active preview mode")
        return image_result(report, frames)

    @server.tool(annotations=reader)
    def list_active_diagnostics(
        job_id: str, index: int = 0, section: str = "rejections",
        reason: str = "", offset: int = 0, limit: int = 20,
    ) -> dict:
        """Page rejections, finger_groups or merged_regions for a completed scan region.
        Rejection counts cover all inspected objects. Up to 2000 objects have full detail.
        Optical group membership and mirror matches do not establish electrical connections.
        """
        if section not in ("rejections", "finger_groups", "merged_regions"):
            raise ValueError("Select rejections, finger_groups or merged_regions")
        if offset < 0 or not 1 <= limit <= 100:
            raise ValueError("Use a nonnegative offset and a limit within 1..100")
        report, _ = scan.read(projects.current(), job_id, index)
        if section not in report:
            raise ValueError("Saved scan predates diagnostics. Run a new scan.")
        rows = [r for r in report[section] if not reason or r.get("reason") == reason]
        return dict(_brief(report), section=section, matching=len(rows), offset=offset,
                    items=rows[offset:offset+limit],
                    next_offset=offset+limit if offset+limit < len(rows) else None)

    @server.tool(annotations=reader)
    def get_active_model() -> dict:
        """Inspect the latest project-local model, label counts and grouped checks."""
        return active_models.status(projects.current())

    @server.tool(annotations=writer)
    def train_active_model(
        source: str = "reviews", samples: list[dict] | None = None, folder: str = "",
    ) -> dict:
        """Fit and save a new local optical model revision, leaving earlier scans unchanged.
        reviews uses confirmed/rejected transistor reviews. regions accepts a list of
        {layer,x,y,width,height,label,group,axis} on project layers, labels 1/0, measurements
        from one source grouped together. Supply at least two examples per class.
        catalog uses Katalog.json and Referenzen.zip in a permitted source folder as
        provisional standard-cell labels. No automatic promotion or netlist changes.
        """
        project = projects.current()
        if source == "reviews" and samples is None and not folder:
            return active_models.train_reviews(project)
        if source == "regions" and samples is not None and not folder:
            return active_models.train_regions(project, samples)
        if source == "catalog" and samples is None and folder:
            root = projects.resolve_source(folder)
            path = (root / "Katalog.json").resolve()
            if path.parent != Path(root).resolve():
                raise ValueError("Catalogue must reside inside the selected source directory")
            return active_models.train_catalog(project, path)
        raise ValueError("Use reviews, regions with samples, or catalog with folder")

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
