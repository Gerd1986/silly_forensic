"""Small typed stdio calls over shared, project-local analysis checkpoints."""

from mcp.types import ToolAnnotations
import analysis_jobs as jobs
import family_scan as family
import stack_model as stack


def register(server, projects, image_result):
    reader = ToolAnnotations(readOnlyHint=True)
    writer = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False)

    @server.tool(annotations=writer)
    def start_analysis_job(
        kind: str,
        layer: str = "",
        rois: list[list[int]] | None = None,
        bins: int = 256,
        template_id: str = "",
        threshold: float = 0.8,
        search_id: str = "",
        overlay: str = "",
        reference: str = "",
        orientations: list[str] | None = None,
        limit: int = 32,
        pitch: int = 22,
        margin: int = 0,
        contact_level: int = 0,
        refine_px: int = 0,
        min_delta: float = 2.0,
    ) -> dict:
        """Queue histogram, scan or consensus. Poll get_analysis_job(job_id).
        histogram: layer, 1..4096 native rois [[x,y,w,h]], bins (power of two).
        scan: saved template_id, optional single ROI in its reference frame, threshold.
        consensus: layer, finished search_id OR 2..64 same-sized registered rois.
        With explicit windows supply reference (defaults to layer) and R0/MX/MY/R180/R90/R270/D/AD orientations.
        For auto after the first ROI, the scanner rejects ambiguous matches. refine_px=0..16.
        Optional overlay, pitch in pixels, saturation mask margin and native min_delta.
        """
        p = projects.current()
        if kind == "histogram":
            return jobs.submit(p, kind, layer=layer, rois=rois or [], bins=bins)
        if kind == "scan":
            if rois is not None and len(rois) != 1:
                raise ValueError("Provide one search rectangle or omit rois")
            return jobs.submit(
                p, kind, template_id=template_id, roi=rois[0] if rois else None, threshold=threshold
            )
        if kind == "consensus":
            return jobs.submit(
                p,
                kind,
                layer=layer,
                rois=rois,
                reference=reference,
                search_id=search_id,
                overlay=overlay,
                orientations=orientations,
                limit=limit,
                pitch=pitch,
                margin=margin,
                contact_level=contact_level,
                refine_px=refine_px,
                min_delta=min_delta,
            )
        raise ValueError("Use histogram, scan or consensus. Use start_stitch_job for mosaics")

    @server.tool(annotations=writer)
    def scan_cell_families(
        template_ids: list[str], roi: list[int] | None = None, threshold: float = 0.8
    ) -> list[dict]:
        """Run saved templates in sequence, automatically advancing over all tiles.
        Use one reference-grid ROI or omit for the entire reference. Returns job and search IDs.
        """
        if len(set(template_ids)) != len(template_ids):
            raise ValueError("Choose distinct templates")
        return jobs.submit_many(
            projects.current(),
            [("scan", dict(template_id=t, roi=roi, threshold=threshold)) for t in template_ids],
        )

    @server.tool(annotations=writer)
    def build_cell_consensus(
        search_id: str,
        layer: str = "",
        overlay: str = "",
        instance_ids: list[str] | None = None,
        confirmed_only: bool = False,
        limit: int = 32,
        pitch: int = 22,
        margin: int = 0,
        contact_level: int = 0,
        refine_px: int = 0,
        min_delta: float = 2.0,
    ) -> dict:
        """Queue a masked median, mean, MAD and native profile checks from a completed search.
        Template plus best non-rejected hits or explicit instance_ids. Limit 2..64 includes template.
        contact_level masks bright cores in native units, margin adds a halo. refine_px=0..16. No automatic evidence promotion.
        """
        return jobs.submit(
            projects.current(),
            "consensus",
            search_id=search_id,
            layer=layer,
            overlay=overlay,
            instance_ids=instance_ids,
            confirmed_only=confirmed_only,
            limit=limit,
            pitch=pitch,
            margin=margin,
            contact_level=contact_level,
            refine_px=refine_px,
            min_delta=min_delta,
        )

    @server.tool(annotations=reader)
    def get_analysis_job(job_id: str) -> dict:
        """Read a saved job, progress and completed result in the current project."""
        return jobs.get(projects.current(), job_id)

    @server.tool(annotations=reader)
    def list_analysis_jobs(kind: str = "", limit: int = 50, offset: int = 0) -> list[dict]:
        """Reconnect to project jobs. Filter e.g. by assistant, precision, multilayer, histogram, scan, consensus, active or stitch."""
        return jobs.recent(projects.current(), limit, kind, offset)

    @server.tool(annotations=writer)
    def pause_analysis(job_id: str) -> dict:
        """Pause at the last committed checkpoint. Partial mosaic assembly must restart."""
        return jobs.control(projects.current(), job_id, "pause")

    @server.tool(annotations=writer)
    def resume_analysis(job_id: str) -> dict:
        """Resume a paused or failed job, or wake an interrupted project worker after restart."""
        return jobs.control(projects.current(), job_id, "resume")

    @server.tool(annotations=writer)
    def cancel_analysis(job_id: str) -> dict:
        """Stop an analysis without deleting committed measurements or existing layers."""
        return jobs.control(projects.current(), job_id, "cancel")

    @server.tool(annotations=reader)
    def get_analysis_histogram(
        job_id: str, index: int = 0, start_bin: int = 0, limit: int = 1024
    ) -> dict:
        """Read one finished region of a batch, including native statistics and paged bins."""
        return jobs.histogram_page(projects.current(), job_id, index, start_bin, limit)

    @server.tool(annotations=reader)
    def get_analysis_preview(
        job_id: str, index: int = 0, mode: str = "linear", statistic: str = "median"
    ):
        """Six registered views of a consensus member. Maps: median, mean, mad, count, fine, broad.
        Modes: linear, background_3, background_7, local_3, local_7, clahe_1, clahe_2.
        Green crosses are repeatable localized transitions. Inspect original layers before labeling.
        """
        return image_result(*jobs.preview(projects.current(), job_id, index, mode, statistic))

    @server.tool(annotations=reader)
    def get_consensus_values(
        job_id: str, x: int, y: int, width: int = 1, height: int = 1, index: int = 0
    ) -> dict:
        """Read up to 1024 oriented cell pixels. Missing measurements are null.
        Registered arrays use native units with interpolation at non-integral coordinates.
        """
        plan, _, arrays, sample, _ = jobs.family_data(projects.current(), job_id, index)
        h, w = sample["raw"].shape
        if (
            min(x, y) < 0
            or min(width, height) < 1
            or x + width > w
            or y + height > h
            or width * height > 1024
        ):
            raise ValueError("Choose 1..1024 pixels inside the cell")
        values = []
        for v in range(y, y + height):
            row = []
            for u in range(x, x + width):
                stats = {
                    k: float(arrays[k][v, u]) if arrays["valid"][v, u] else None
                    for k in ("mean", "median", "mad", "fine", "broad")
                }
                row.append(
                    dict(
                        stats,
                        count=int(arrays["count"][v, u]),
                        member=float(sample["raw"][v, u]) if sample["valid"][v, u] else None,
                        source_xy=family.source_point(plan, plan["members"][index], u, v),
                    )
                )
            values.append(row)
        return dict(layer=plan["layer"], bits=plan["bits"], values=values)

    @server.tool(annotations=reader)
    def get_analysis_coverage() -> dict:
        """Report job counts, processed search tiles and cell review counts, not functional coverage."""
        with jobs.connection(projects.current()) as db:
            db.execute("BEGIN")
            counts = (
                {
                    s: n
                    for s, n in db.execute(
                        "SELECT status,count(*) FROM analysis_jobs GROUP BY status"
                    )
                }
                if stack.exists(db, "analysis_jobs")
                else {}
            )
            reviews = (
                {
                    s: n
                    for s, n in db.execute(
                        "SELECT json_extract(body,'$.status'),count(*) FROM cell_instances GROUP BY 1"
                    )
                }
                if stack.exists(db, "cell_instances")
                else {}
            )
            tiles = [
                dict(search_id=r["id"], processed=r["next_tile"], total=r["total"], roi=r["roi"])
                for r in stack.records(db, "cell_searches")
            ]
            return dict(
                jobs=counts,
                instances=reviews,
                searches=tiles,
                note="Overlapping search windows are separate. No inferred chip function.",
            )

    @server.tool(annotations=reader)
    def get_open_questions(job_id: str, index: int = 0) -> dict:
        """List image transitions for a family member, prioritizing those passing offset controls."""
        plan, result, _, _, _ = jobs.family_data(projects.current(), job_id, index)
        points = []
        for item in result["transitions"]:
            source = family.source_point(plan, plan["members"][index], item["x"], item["y"])
            points.append(
                dict(
                    source_xy=source,
                    axis_in_cell=item["axis"],
                    delta=item["values"][index],
                    shifted=item["control"][index],
                    support=item["support"],
                    total=item["total"],
                    priority=item["repeatable"] and item["localized"],
                )
            )
        return dict(
            layer=plan["layer"],
            points=sorted(points, key=lambda e: not e["priority"]),
            note="Unverified image features. Check contacts and neighboring layers.",
        )
