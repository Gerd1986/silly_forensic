"""MCP tools for the same draft networks, evidence and reviews as the GUI."""

from mcp.types import ToolAnnotations
import analysis_jobs as jobs
from net_tools import page
import multilayer_jobs as ml
import multilayer_graph as graph
import multilayer_view as view


def register(server, projects, image_result):
    reader = ToolAnnotations(readOnlyHint=True)
    writer = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False)

    @server.tool(annotations=writer)
    def start_multilayer_scan(
        layers: list[str],
        roi: list[int] | None = None,
        active_job_id: str = "",
        active_index: int = 0,
        via_masks: list[str] | None = None,
        levels: list[float | None] | None = None,
        polarities: list[str] | None = None,
        min_area: int = 12,
        tolerance: float = 3.0,
        auto_spots: bool = True,
        same_grid: bool = False,
    ) -> dict:
        """Queue draft nets from 2..6 adjacent conductors in physical order, e.g. Poly,M1,M2,M3.
        First layer is the reference. Give [x,y,width,height] with 8..1536 pixels per side,
        or an Active job and zero-based region to include G/A/B terminals on the same Poly.
        Optional via_masks has one bright mask layer per boundary, empty string for detection.
        Optional levels = native cutoff per layer, null for Otsu. Polarities are bright/dark/auto.
        The Active input supplies its own first mask. Tolerance 0.25..24 reference pixels.
        Use same_grid only for known coincident grids. Poll get_analysis_job.
        No edits to accepted project connections. Follow with get_multilayer_scan.
        """
        return jobs.submit(
            projects.current(),
            ml.KIND,
            layers=layers,
            roi=roi,
            active_job_id=active_job_id,
            active_index=active_index,
            via_masks=via_masks,
            levels=levels,
            polarities=polarities,
            min_area=min_area,
            tolerance=tolerance,
            auto_spots=auto_spots,
            same_grid=same_grid,
        )

    @server.tool(annotations=reader)
    def get_multilayer_scan(
        job_id: str,
        section: str = "nets",
        net_id: str = "",
        state: str = "",
        reviewed_only: bool = False,
        offset: int = 0,
        limit: int = 30,
    ) -> dict:
        """Page nets, components, links, devices or history. Optionally select a net or a link
        state (proposed, open, blocked, accepted, rejected). XY uses reference pixel edges.
        Reviewed-only uses just explicitly accepted draft links. Net IDs are run-local.
        The latest revision is required for review. A stale snapshot stays inspectable.
        Use create_net_study with this job ID for A/B variants.
        """
        r = ml.read(projects.current(), job_id, reviewed_only)
        if section not in ("nets", "components", "links", "devices", "history"):
            raise ValueError("Unknown result section")
        if state and (section != "links" or state not in view.MARKS):
            raise ValueError("Choose a valid link state for the links section")
        if net_id and (section == "history" or net_id not in r["assignments"].values()):
            raise ValueError("Choose a net in this view and a result section other than history")
        items = r[section]
        if section == "components":
            items = [dict(v, id=k, net_id=r["assignments"][k]) for k, v in items.items()]
        if state:
            items = [e for e in items if e["state"] == state]
        if net_id:

            def belongs(v):
                if section == "nets":
                    return v["id"] == net_id
                if section == "components":
                    return v["net_id"] == net_id
                if section == "links":
                    return any(r["assignments"].get(k) == net_id for k in v["ends"])
                return net_id in v["pins"].values()

            items = [v for v in items if belongs(v)]
        result = {
            k: r[k]
            for k in (
                "job_id",
                "reference",
                "layers",
                "roi",
                "revision",
                "summary",
                "reviewed_only",
                "stale",
                "stack_revision",
                "layer_info",
                "electrically_verified",
            )
        }
        return dict(
            result, section=section, warnings=r["warnings"][:40], **page(items, offset, limit)
        )

    @server.tool(annotations=reader)
    def get_multilayer_preview(
        job_id: str,
        layer: str = "",
        net_id: str = "",
        link_id: str = "",
        window: int = 0,
        plain: bool = False,
        reviewed_only: bool = False,
    ):
        """Show a saved overlay, single layer, net or contact. For a link, set window to 32..1536
        to inspect the same site in both registered layers. Plain returns unmarked display pixels.
        """
        project = projects.current()
        r = ml.read(project, job_id, reviewed_only)
        meta, image = view.draw(r, view.rasters(project, r), layer, net_id, link_id, plain, window)
        return image_result(meta, [("Multilayer image evidence", image, None)])

    @server.tool(annotations=reader)
    def locate_multilayer_point(job_id: str, xy: list[float], reviewed_only: bool = False) -> dict:
        """List every island and net at a reference pixel without assuming they are connected."""
        p = projects.current()
        r = ml.read(p, job_id, reviewed_only)
        return dict(
            hits=view.locate(r, view.rasters(p, r), xy), revision=r["revision"], stale=r["stale"]
        )

    @server.tool(annotations=reader)
    def trace_multilayer_net(
        job_id: str, source: str, target: str, reviewed_only: bool = False
    ) -> dict:
        """Explain a path between component IDs (L2.1, D.1) or scan terminals (T1.G, T1.A, T1.B).
        Each step identifies the contact evidence and its reference position.
        """
        r = ml.read(projects.current(), job_id, reviewed_only)
        return dict(graph.route(r, source, target), stale=r["stale"])

    @server.tool(annotations=writer)
    def review_multilayer_link(
        job_id: str, link_id: str, decision: str, expected_revision: int, note: str = ""
    ) -> dict:
        """Set a supported draft site to accepted, rejected or reset. Recomputes draft nets only.
        Blocked sites require new source evidence. Review history is retained. Reload net IDs afterwards.
        """
        return ml.review(projects.current(), job_id, link_id, decision, expected_revision, note)
