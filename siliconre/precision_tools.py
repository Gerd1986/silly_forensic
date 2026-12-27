"""Typed tools for reviewing and selecting the desktop's precision stack."""

import numpy as np
from mcp.types import ToolAnnotations
import analysis_jobs as jobs
import precision_jobs as ps
import precision_geometry as geo
from precision_review import preview


def register(server, projects, image_result):
    reader = ToolAnnotations(readOnlyHint=True)
    writer = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False)

    @server.tool(annotations=writer)
    def start_precision_stack(
        reference: str,
        layers: list[str],
        density: int = 10,
        radius: int = 14,
        nodes: int = 5,
        limit: float = 5.0,
        tolerance: float = 2.5,
        focus: list[int] | None = None,
    ) -> dict:
        """Queue a reversible stack proposal for 2..6 layers including reference.
        Uses saved manual geometry (identity fallback), automatic contact/patch
        matches and a joint fit. Density 4..20, search radius 4..64 px, grid nodes
        per side 3..7, local limit 0..24 px (0 = affine only), check tolerance
        0.1..12 px. Optional focus [x,y,w,h] increases sampling within the full
        reference. Poll get_analysis_job. Activation is always separate.
        """
        return jobs.submit(
            projects.current(),
            "precision",
            reference=reference,
            layers=layers,
            density=density,
            radius=radius,
            nodes=nodes,
            limit=limit,
            tolerance=tolerance,
            focus=focus,
        )

    @server.tool(annotations=reader)
    def get_precision_stack(
        job_id: str = "",
        layer: str = "",
        role: str = "",
        offset: int = 0,
        limit: int = 30,
        include_models: bool = False,
    ) -> dict:
        """Read current selection and a completed run (default active), worst errors first.
        Roles: fit, check, outlier, unsupported, excluded. a/b are original pixel-edge
        coordinates in pair order. at is the approximate site in the reference layer.
        Per-layer residuals include indirect pairs. A spot is a candidate, not an electrical link.
        """
        if (
            not 1 <= limit <= 100
            or offset < 0
            or role not in ("", "fit", "check", "outlier", "unsupported", "excluded")
        ):
            raise ValueError("Invalid point page or role")
        project = projects.current()
        with jobs.connection(project) as db:
            selection = ps.status(db, project)
            key = job_id or selection["job_id"]
            if not key:
                return dict(selection=selection)
            report, opts = ps.load(db, key)
            try:
                ps.validate(db, project, opts)
                stale = False
            except (ValueError, OSError):
                stale = True
        points = [
            p
            for p in report["points"]
            if (not layer or layer in p["pair"]) and (not role or p["role"] == role)
        ]
        points.sort(key=lambda p: -p["after"])
        return dict(
            job_id=key,
            selection=selection,
            summary=report["summary"],
            stale=stale,
            matching=len(points),
            points=points[offset : offset + limit],
            models=report["models"] if include_models else None,
        )

    @server.tool(annotations=reader)
    def get_precision_preview(
        job_id: str, layer: str, roi: list[int] | None = None, max_side: int = 768
    ):
        """Red/cyan overlays and measured error maps before/after for a non-reference layer.
        Optional ROI in reference pixels. Slate bins have no check. Does not select the proposal."""
        return image_result(*preview(projects.current(), job_id, layer, roi, max_side))

    @server.tool(annotations=writer)
    def refit_precision_stack(job_id: str, excluded_ids: list[str]) -> dict:
        """Fork a proposal, dropping specific automatic fit IDs. Keeps checks and prior results."""
        return ps.refit(projects.current(), job_id, excluded_ids)

    @server.tool(annotations=writer)
    def select_precision_stack(job_id: str, expected_revision: int) -> dict:
        """Activate a QC-passing proposal for this project or give an empty ID to revert.
        Pass selection.revision from get_precision_stack. Does not alter originals or manual pairs."""
        return ps.select(projects.current(), job_id, expected_revision)

    @server.tool(annotations=reader)
    def map_stack_point(source: str, target: str, xy: list[float]) -> dict:
        """Map one source pixel-edge point through the selected stack, including local distortion."""
        if len(xy) != 2 or not np.isfinite(xy).all():
            raise ValueError("Expected finite x and y")
        project = projects.current()
        with jobs.connection(project) as db:
            _, frames, rev, _ = ps.stack.resolve(db, project, target, [source])
            f = frames[source]
        return dict(
            source=source,
            target=target,
            xy=xy,
            target_xy=geo.point(f, xy, reverse=True).tolist(),
            stack_revision=rev,
            route=f["route"],
        )
