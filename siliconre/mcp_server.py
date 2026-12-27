"""Local stdio MCP interface to saved project evidence and bounded image views."""
import sys

if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--analysis-worker":
    from analysis_jobs import run_worker
    run_worker(sys.argv[2])
    sys.exit(0)

import base64
import json
import math
from contextlib import closing, contextmanager
import os
import sqlite3
from pathlib import Path
from mcp.server.fastmcp import FastMCP
from mcp.types import TextContent, ImageContent, ToolAnnotations
from image_regions import render_region, png_bytes, layer_path, region_geometry
from image_preview import image_size
from layer_alignment import load_alignment, alignment_parameters
import numpy as np
from netgraph import list_links, connected_groups
from vias import list_vias
from reconstruction import reconstruct, export_verilog, export_vhdl
from via_matching import suggest_via_pairs
from devices import resolve_devices, spice_netlist
from mos_detection import list_mos_candidates
from debug_ports import analyze_debug_interfaces
from logic_analysis import analyze_sequential
import analysis_store as research
import global_alignment_edit as global_edit

from project_session import ProjectSession

PROJECT = ProjectSession()


class ProjectMCP(FastMCP):
    async def run_stdio_async(self):
        # Reuse the process streams. A second TextIOWrapper around each buffer
        # closes the underlying handle on disposal, before the frozen launcher
        # performs its final stdout flush.
        import anyio
        from mcp.server.stdio import stdio_server

        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")
        async with stdio_server(stdin=anyio.wrap_file(sys.stdin),
                                stdout=anyio.wrap_file(sys.stdout)) as (reader, writer):
            server = self._mcp_server
            await server.run(reader, writer, server.create_initialization_options())

    async def call_tool(self, name, arguments):
        # The path proxy resolves to an immutable ContextVar snapshot for the
        # whole MCP operation, including calls that release a database early.
        with PROJECT.pin():
            return await super().call_tool(name, arguments)


server = ProjectMCP("SiliconRE")

@contextmanager
def connect():
    db = PROJECT / "project.sqlite3"
    if not db.is_file():
        raise FileNotFoundError("Open a project or call create_project first")
    with closing(sqlite3.connect(str(db))) as connection:
        with connection:
            yield connection

@server.tool()
def list_layers() -> list[dict]:
    """List SEM layers and original image paths in the active project."""
    with connect() as db:
        return [{"name": name, "path": path}
                for name, path in db.execute("SELECT name,path FROM layers ORDER BY name")]

@server.tool()
def list_annotations(layer: str) -> list[dict]:
    """Get saved annotation coordinates for a layer."""
    with connect() as db:
        return [{"id": ident, "x": x, "y": y, "label": label}
                for ident, x, y, label in db.execute(
                    "SELECT id,x,y,label FROM markers WHERE layer=?", (layer,))]

@server.tool()
def list_trace_candidates(layer: str, status: str = "") -> list[dict]:
    """List reviewed SEM candidate boxes; status can be candidate, accepted, rejected, or empty for all."""
    if status not in ("", "candidate", "accepted", "rejected"):
        raise ValueError("Invalid status")
    with connect() as db:
        table = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trace_candidates'").fetchone()
        if not table:
            return []
        sql = "SELECT id,layer,x,y,width,height,status FROM trace_candidates WHERE layer=?"
        params = [layer]
        if status:
            sql += " AND status=?"
            params.append(status)
        sql += " ORDER BY id"
        return [dict(zip(("id","layer","x","y","width","height","status"), row))
                for row in db.execute(sql, params)]

@server.tool()
def list_manual_links(layer: str) -> list[dict]:
    """List explicitly user-created visual links (not electrically verified)."""
    with connect() as db:
        return list_links(db, layer)

@server.tool()
def list_manual_net_groups(layer: str) -> list[list[int]]:
    """List connected groups of accepted candidates from manual visual links."""
    with connect() as db:
        return connected_groups(db, layer)

@server.tool()
def list_via_candidates(layer: str, status: str = "") -> list[dict]:
    """List unverified via-like circular feature candidates and human review status."""
    with connect() as db:
        return list_vias(db, layer, status)

@server.tool()
def list_reconstructed_nets() -> list[dict]:
    """Checkpoint stable net IDs and read the cross-layer graph of accepted links."""
    with connect() as db:
        return reconstruct(db)

@server.tool()
def get_structural_hdl(language: str = "verilog") -> str:
    """Return structural wire declarations only; no inferred gates or functional logic."""
    with connect() as db:
        if language == "verilog":
            return export_verilog(db)
        if language == "vhdl":
            return export_vhdl(db)
        raise ValueError("Language must be verilog or vhdl")

@server.tool()
def suggest_cross_layer_vias(base_layer: str, overlay_layer: str, tolerance_px: float = 10.0) -> list[dict]:
    """Read-only geometric via pairing suggestions based on saved layer alignment; unverified."""
    with connect() as db:
        return suggest_via_pairs(db,base_layer,overlay_layer,tolerance_px,PROJECT.current())

@server.tool()
def list_annotated_transistors() -> list[dict]:
    """Read user-annotated MOS transistors and their resolved net terminals."""
    with connect() as db:
        return resolve_devices(db)

@server.tool()
def get_spice_netlist() -> str:
    """Read SPICE netlist of manually annotated MOS devices; models not supplied."""
    with connect() as db:
        return spice_netlist(db)

@server.tool()
def list_mos_crossing_candidates(poly_layer: str = "", status: str = "") -> list[dict]:
    """Read POLY/ACTIVE overlap proposals; they are not confirmed transistors."""
    with connect() as db:
        return list_mos_candidates(db,poly_layer,status)

@server.tool()
def list_debug_port_hypotheses() -> list[dict]:
    """Read evidence-ranked JTAG/SWD/cJTAG/UART/SPI/I2C/SWIM/BDM/Nexus label clues; unverified."""
    with connect() as db:
        return analyze_debug_interfaces(db)

@server.tool()
def analyze_sequential_logic() -> dict:
    """Read manually annotated DFF clock groups, shift chains and unverified TAP clues."""
    with connect() as db:
        return analyze_sequential(db)


@contextmanager
def visual_connect():
    """Image tools never create or migrate project metadata."""
    path = PROJECT / "project.sqlite3"
    if not path.is_file():
        raise FileNotFoundError("Open a project or call create_project first")
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        yield db


def _image_result(metadata, frames):
    content = [TextContent(type="text", text=json.dumps(metadata, allow_nan=False))]
    for label, gray, mask in frames:
        content.append(TextContent(type="text", text=label))
        content.append(ImageContent(type="image", mimeType="image/png",
                       data=base64.b64encode(png_bytes(gray, mask)).decode("ascii")))
    return content


@server.tool()
def get_layer_info(layer: str) -> dict:
    """Get original layer dimensions, pixel coordinate convention and saved alignment availability."""
    with visual_connect() as db:
        path = layer_path(db, PROJECT, layer)
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        pairs = ([{"base": a, "overlay": b} for a,b in db.execute(
            "SELECT base,overlay FROM alignments WHERE base=? OR overlay=?", (layer,layer))]
            if "alignments" in tables else [])
    width, height = image_size(path)
    return {"layer": layer, "width": width, "height": height,
            "coordinate_units": "original image pixels; origin at top-left; X right, Y down",
            "alignment_pairs": pairs, "max_image_output_side": 1536}


@server.tool()
def get_layer_alignment(base_layer: str, overlay_layer: str) -> dict:
    """Read saved overlay -> base translation, clockwise rotation and scale; handles reverse pairs.
    This reads the manual pair for editing. Use get_precision_stack and map_stack_point for the active registration.
    """
    with visual_connect() as db:
        layer_path(db, PROJECT, base_layer)
        layer_path(db, PROJECT, overlay_layer)
        matrix = load_alignment(db, base_layer, overlay_layer)
    dx, dy, angle, scale = alignment_parameters(matrix)
    return {"base_layer": base_layer, "overlay_layer": overlay_layer,
            "dx": dx, "dy": dy, "rotation_deg_clockwise": angle, "scale": scale,
            "source_to_base": matrix.tolist(), "pivot": [0,0], "verified": False}


@server.tool()
def get_layer_overview(layer: str, max_side: int = 1024):
    """View a box-averaged grayscale overview, at most 1536 pixels/side, with original coordinates.
    Use get_layer_region for detail. This does not extract or accept circuit features.
    """
    region_geometry(0, 0, 1, 1, max_side)
    with visual_connect() as db:
        path = layer_path(db, PROJECT, layer)
    width, height = image_size(path)
    gray, mask, meta = render_region(path, (0,0,width,height), max_side)
    meta.update({"layer": layer, "coordinate_frame": layer, "view": "overview"})
    return _image_result(meta, [(layer+" overview", gray, mask)])


@server.tool()
def get_layer_region(layer: str, x: float, y: float, width: float, height: float,
                     max_side: int = 1024):
    """View a bounded source-coordinate crop (top-left x,y and width,height in original pixels).
    Output is downsampled as needed. Transparent areas indicate missing image coverage.
    """
    region_geometry(x,y,width,height,max_side)
    with visual_connect() as db:
        path = layer_path(db, PROJECT, layer)
    gray, mask, meta = render_region(path, (x,y,width,height), max_side)
    meta.update({"layer": layer, "coordinate_frame": layer, "view": "region"})
    return _image_result(meta, [(layer+" source region", gray, mask)])


@server.tool()
def compare_layer_region(base_layer: str, overlay_layer: str,
                         x: float, y: float, width: float, height: float,
                         max_side: int = 1024, opacity: float = .5,
                         alignment_id: str = ""):
    """Return base, aligned overlay and blended PNGs on ONE base-coordinate grid.
    Uses explicit regional alignment, else the active precision stack, else the saved pair.
    Requires saved alignment; never guesses identity for unaligned layers.
    Transparency marks absent coverage. Rough registration is insufficient to prove connectivity.
    """
    region_geometry(x,y,width,height,max_side)
    if not math.isfinite(opacity) or not 0 <= opacity <= 1:
        raise ValueError("opacity must be between 0 and 1")
    with visual_connect() as db:
        base_path = layer_path(db, PROJECT, base_layer)
        overlay_path = layer_path(db, PROJECT, overlay_layer)
        registration = None
        if alignment_id:
            matrix, registration = research.region_matrix(
                db, alignment_id, base_layer, overlay_layer, (x,y,width,height))
        else:
            from precision_geometry import pair
            matrix = pair(db, PROJECT.current(), base_layer, overlay_layer) or load_alignment(db, base_layer, overlay_layer)
    rectangle = (x,y,width,height)
    base, bm, base_meta = render_region(base_path, rectangle, max_side)
    overlay, om, overlay_meta = render_region(overlay_path, rectangle, max_side, matrix)
    blend = base.copy()
    both = bm & om
    blend[both] = np.rint(base[both]*(1-opacity)+overlay[both]*opacity).astype(np.uint8)
    blend[om & ~bm] = overlay[om & ~bm]
    meta = {"coordinate_frame": base_layer, "base_layer": base_layer,
            "overlay_layer": overlay_layer, "base": base_meta, "overlay": overlay_meta,
            "opacity": opacity, "common_covered_fraction": float(both.mean()),
            "verified": False, "note": "Visual comparison using saved registration; no electrical inference"}
    if registration:
        meta['regional_alignment'] = registration
    return _image_result(meta, [(base_layer+" in base coordinates", base, bm),
                               (overlay_layer+" aligned into base coordinates", overlay, om),
                               ("Blended comparison", blend, bm | om)])


@server.tool()
def plan_layer_scan(layer: str, tile_width: int = 4096, tile_height: int = 4096,
                    overlap_px: int = 256, start_index: int = 0, limit: int = 25) -> dict:
    """Page through an overlapping row-major screening grid in source pixels.
    Use each returned rectangle with get_layer_region or compare_layer_region (layer as base).
    This plans views only; it does not claim that any region has been inspected.
    """
    if not 1 <= tile_width <= 16384 or not 1 <= tile_height <= 16384:
        raise ValueError("Tile dimensions must be between 1 and 16384")
    if not 0 <= overlap_px < min(tile_width,tile_height) or start_index < 0 or not 1 <= limit <= 100:
        raise ValueError("Invalid overlap, start index or page limit")
    with visual_connect() as db:
        path = layer_path(db, PROJECT, layer)
    width, height = image_size(path)
    dx, dy = tile_width-overlap_px, tile_height-overlap_px
    columns = max(1, math.ceil(max(0,width-tile_width)/dx)+1)
    rows = max(1, math.ceil(max(0,height-tile_height)/dy)+1)
    total = columns*rows
    tiles = []
    for index in range(start_index,min(start_index+limit,total)):
        x, y = (index%columns)*dx, (index//columns)*dy
        tiles.append({"index": index, "x": x, "y": y,
                      "width": min(tile_width,width-x), "height": min(tile_height,height-y)})
    next_index = start_index+len(tiles)
    return {"coordinate_frame": layer, "source_size": [width,height], "total_tiles": total,
            "tiles": tiles, "next_index": next_index if next_index < total else None}


def _check_source_points(db, layer, points):
    width, height = image_size(layer_path(db, PROJECT, layer))
    for point in points:
        if len(point) != 2 or not all(math.isfinite(float(v)) for v in point):
            raise ValueError("Expected finite source X/Y coordinates")
        if not 0 <= float(point[0]) < width or not 0 <= float(point[1]) < height:
            raise ValueError(f"Point outside original {layer} image")


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def list_analysis_records(record_type: str = "", layer: str = "", status: str = "") -> list[dict]:
    """Read regional registrations and source-coordinate evidence without migrating the project.
    record_type: alignment/evidence; status: candidate/confirmed/rejected. No electrical inference.
    """
    with visual_connect() as db:
        return research.list_records(db, record_type, layer, status)


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False))
def save_regional_alignment(base_layer: str, overlay_layer: str, roi: list[float], name: str,
                            reference_points: list[dict] | None = None,
                            matrix: list[list[float]] | None = None, fit_mode: str = "similarity",
                            status: str = "candidate", note: str = "", record_id: str | None = None,
                            expected_revision: int | None = None) -> dict:
    """WRITE a reversible local overlay->base registration, never the global alignment.
    ROI=[x,y,width,height] in base pixels. Reference pairs: {source:[x,y],target:[x,y],check:false}.
    Fits similarity/affine from training pairs unless an explicit 3x3 matrix is supplied.
    check:true pairs are held out of fitting; returns their measured residuals, not confidence.
    Confirmed requires a review note and independent check pair; it never proves electrical contact.
    Updating requires record_id and its current expected_revision. Images are never rewritten.
    """
    with connect() as db:
        if len(roi) != 4:
            raise ValueError("ROI must have four values")
        w,h = image_size(layer_path(db, PROJECT, base_layer))
        layer_path(db, PROJECT, overlay_layer)
        if roi[0]+roi[2] > w or roi[1]+roi[3] > h:
            raise ValueError("ROI exceeds base image")
        for p in reference_points or []:
            _check_source_points(db, overlay_layer, [p['source']])
            _check_source_points(db, base_layer, [p['target']])
        return research.save_region(db, base_layer, overlay_layer, roi, name, reference_points,
                                    matrix, fit_mode, status, note, record_id, expected_revision)


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False))
def save_analysis_evidence(kind: str, geometry: list[dict], label: str = "",
                           status: str = "candidate", note: str = "", references: list[str] | None = None,
                           record_id: str | None = None, expected_revision: int | None = None,
                           provenance: dict | None = None) -> dict:
    """WRITE reversible point/trace/contact/region/note evidence in original layer pixels.
    Geometry=[{layer:'M1',points:[[x,y],...]}]. A contact has one point on EACH of two layers.
    Confirmed/rejected require a review note. references contains existing research record IDs.
    A confirmed contact is a documented review claim, never an automatic electrical graph edge.
    Updates require current expected_revision. Candidate is the default.
    """
    with connect() as db:
        for g in geometry:
            _check_source_points(db, g['layer'], g['points'])
        return research.save_evidence(db, kind, geometry, label, status, note,
                                      references, record_id, expected_revision, provenance=provenance)


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def preview_trace_paths(layer: str, x: int, y: int, width: int, height: int,
                        threshold: int = 0, min_area: int = 20, invert: bool = False) -> dict:
    """Read-only native-pixel conductor centerlines, not boxes or bounding-box links.
    Threshold in native 8/16-bit units (0 = Otsu) + thinning; no gap bridging. Splits at branches and retains loops.
    Returns ordered pixel-center vertices, junctions and ROI-clipping warnings.
    At most 2 million ROI pixels / 20,000 output vertices; use smaller crops for dense wiring.
    Image paths are unverified: neither physical contacts nor electrical nets are inferred.
    """
    from trace_paths import extract_paths
    with visual_connect() as db:
        path=layer_path(db,PROJECT,layer)
    return dict(layer=layer,**extract_paths(path,[x,y,width,height],threshold,min_area,invert))


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def get_contact_review(contact_id: str, alignment_id: str = '', context_alignment_id: str = '',
                        crop_size: int = 256):
    """View two native source-coordinate contact crops and optional third-layer context.
    A regional alignment is explicitly selected, never inferred. Reports reference/check residuals,
    source crop hashes and registration revisions. Third-layer points are predictions, not contacts.
    Keep image hashes and registration revisions from this response for review_contact.
    This is read-only and never confirms an electrical connection.
    """
    from contact_review import prepare_review
    with visual_connect() as db:
        plan,frames=prepare_review(db,PROJECT,contact_id,alignment_id,context_alignment_id,crop_size)
    content=[TextContent(type='text',text=json.dumps(plan,allow_nan=False))]
    for view,raw in zip(plan['views'],frames):
        content.append(TextContent(type='text',text=view['layer']+' — '+view['role']))
        content.append(ImageContent(type='image',mimeType='image/png',data=base64.b64encode(raw).decode('ascii')))
    return content


@server.tool(annotations=ToolAnnotations(readOnlyHint=False,destructiveHint=False,idempotentHint=False))
def review_contact(contact_id: str, expected_revision: int, status: str, note: str,
                   expected_image_hashes: dict[str,str], expected_registration_revisions: dict[str,int],
                   alignment_id: str = '', context_alignment_id: str = '', crop_size: int = 256) -> dict:
    """WRITE an undoable contact-review decision using the crops returned by get_contact_review.
    Pass layer->image_sha256 and registration-id->revision dictionaries from that view.
    Refuses changed images, contact revisions or regional registrations; reload on conflict.
    Stores exact source crop metadata and registration context with the review, not electrical edges.
    Confirmed/rejected requires a review note. The original contact points are retained.
    """
    from contact_review import save_review
    with connect() as db:
        return save_review(db,PROJECT,contact_id,expected_revision,status,note,alignment_id,
            context_alignment_id,crop_size,expected_image_hashes,expected_registration_revisions)


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def preview_reference_fit(reference_points: list[dict], fit_mode: str = 'similarity') -> dict:
    """Compute an unsaved overlay-source -> base-target fit; check:true pairs are held out.
    Returns measured per-point residuals and summaries, never a confidence score or contact verdict.
    Use save_regional_alignment to persist after inspecting the corresponding source images.
    """
    from contact_review import residual_summary
    if len(reference_points)>1000:raise ValueError('At most 1000 reference pairs')
    matrix=research.fit_references(reference_points,fit_mode)
    residuals=[dict(check=bool(p.get('check',False)),error_px=float(np.linalg.norm(
        (matrix@[*research._point(p['source']),1])[:2]-research._point(p['target'])))) for p in reference_points]
    return dict(matrix=matrix.tolist(),residuals=residuals,residual_summary=residual_summary(dict(residuals=residuals)),saved=False)


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False))
def extract_trace_paths(layer: str, x: int, y: int, width: int, height: int,
                        threshold: int = 0, min_area: int = 20, invert: bool = False) -> dict:
    """WRITE native-pixel centerline polylines as candidate research traces in one atomic batch.
    Same extraction as preview_trace_paths; no rectangle-center shortcuts, gap bridging or
    automatic electrical acceptance. Stores parameters, source ROI and endpoint/branch metadata.
    Use list_analysis_records to inspect/edit saved paths and research undo to reverse saves.
    """
    from trace_paths import extract_paths,save_paths
    with visual_connect() as db:
        path=layer_path(db,PROJECT,layer)
    result=extract_paths(path,[x,y,width,height],threshold,min_area,invert)
    with connect() as db:
        records=save_paths(db,layer,result)
    return dict(layer=layer,roi=result['roi'],threshold=result['threshold'],records=records,
                status='candidate',junctions=result['junctions'],electrically_verified=False)


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False))
def delete_analysis_record(record_id: str, expected_revision: int) -> dict:
    """WRITE a reversible deletion of one research record; refuses stale or referenced records.
    Does not delete original images, legacy annotations or reconstructed electrical nets.
    """
    with connect() as db:
        return research.delete_record(db, record_id, expected_revision)


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def list_analysis_history(limit: int = 50) -> list[dict]:
    """Read persistent undo/redo history for research edits only, including GUI and MCP edits."""
    with visual_connect() as db:
        return research.history(db, limit)


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False))
def undo_analysis_change(expected_seq: int) -> dict:
    """WRITE: undo the latest active research edit. Supply its seq from list_analysis_history.
    Refuses when history has changed. Legacy editing actions have a separate lifecycle.
    """
    with connect() as db:
        return research.undo_redo(db, expected_seq=expected_seq)


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False))
def redo_analysis_change(expected_seq: int) -> dict:
    """WRITE: redo the earliest undone active research edit with a history sequence guard."""
    with connect() as db:
        return research.undo_redo(db, redo=True, expected_seq=expected_seq)


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False))
def set_global_alignment(base_layer: str, overlay_layer: str, dx: float, dy: float,
                         rotation_deg: float = 0, scale: float = 1,
                         expected_matrix: list[list[float]] | None = None,
                         note: str = "") -> dict:
    """WRITE the global overlay->base similarity (clockwise degrees, original pixels).
    First read get_layer_alignment and pass source_to_base as expected_matrix.
    Omit expected_matrix only when no alignment exists. Refuses stale writes.
    Creates a full SQLite backup and a separate undo history. Local registrations remain
    independent and are never overwritten. Verify several distant crops after saving.
    """
    with visual_connect() as db:
        layer_path(db,PROJECT,base_layer)
        layer_path(db,PROJECT,overlay_layer)
    return global_edit.write(PROJECT,base_layer,overlay_layer,dx,dy,rotation_deg,scale,
                             expected_matrix,note)


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False))
def fit_global_alignment(base_layer: str, overlay_layer: str, reference_points: list[dict],
                         expected_matrix: list[list[float]] | None = None,
                         note: str = "") -> dict:
    """WRITE a global similarity fitted from original-pixel reference pairs.
    Pairs are {source:[overlay_x,overlay_y],target:[base_x,base_y],check:false}.
    check:true pairs are held out and reported separately. At least two distinct
    training pairs; spread them across the image. No affine warp of the global GUI view.
    Pass expected_matrix from get_layer_alignment, or None when not yet aligned.
    Stores reference pairs and residuals with a backed-up, undoable global edit.
    """
    if len(reference_points)>1000:
        raise ValueError('At most 1000 reference pairs')
    if any(not isinstance(p.get('check',False),bool) for p in reference_points):
        raise ValueError('Reference check flags must be booleans')
    with visual_connect() as db:
        for p in reference_points:
            _check_source_points(db,overlay_layer,[p['source']])
            _check_source_points(db,base_layer,[p['target']])
    fit=preview_reference_fit(reference_points,'similarity')
    dx,dy,angle,scale=alignment_parameters(np.array(fit['matrix']))
    edit=global_edit.write(PROJECT,base_layer,overlay_layer,dx,dy,angle,scale,
                           expected_matrix,note,reference_points)
    return {**fit,'saved':True,'edit':edit}


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def list_global_alignment_history(limit: int = 50) -> list[dict]:
    """Read global edits, references, backups and undo state; separate from local research history."""
    with visual_connect() as db:
        return global_edit.history(db,limit)


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False))
def undo_global_alignment(expected_seq: int) -> dict:
    """WRITE: undo the latest global alignment edit, with backup and stale-state checks.
    Pass seq from list_global_alignment_history. Refuses a transform changed in the GUI.
    Research evidence and local registrations are retained. Global redo is not provided;
    a previous matrix can be explicitly saved again using set_global_alignment.
    """
    return global_edit.undo(PROJECT,expected_seq)


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def propose_global_translation(base_layer: str, overlay_layer: str) -> dict:
    """Estimate global translation from bounded previews without saving.
    Requires similar orientation/scale; cross-material SEM contrast may give false peaks.
    Inspect multiple locations before writing the proposed transform.
    """
    from registration import estimate_translation
    with visual_connect() as db:
        a,b=[layer_path(db,PROJECT,l) for l in (base_layer,overlay_layer)]
    dx,dy,response=estimate_translation(str(a),str(b))
    return dict(dx=dx,dy=dy,rotation_deg=0,scale=1,response=response,saved=False,verified=False)


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def propose_local_translation(base_layer: str, overlay_layer: str, roi: list[float],
                              alignment_id: str = "", max_side: int = 1024) -> dict:
    """Estimate residual translation in a global or explicitly chosen regional alignment.
    Returns a corrected matrix WITHOUT saving. Do not apply a local fit globally without
    checking distant crops. Use save_regional_alignment for regional corrections.
    Requires a textured fully covered crop. response is a heuristic, not probability.
    """
    import cv2
    if len(roi)!=4:
        raise ValueError('ROI is [x,y,width,height]')
    x,y,w,h=roi
    region_geometry(x,y,w,h,max_side)
    with visual_connect() as db:
        a,b=[layer_path(db,PROJECT,l) for l in (base_layer,overlay_layer)]
        matrix=(research.region_matrix(db,alignment_id,base_layer,overlay_layer,roi)[0]
                if alignment_id else load_alignment(db,base_layer,overlay_layer))
    base,bm,_=render_region(a,roi,max_side,native=True)
    overlay,om,_=render_region(b,roi,max_side,matrix,native=True)
    if not (bm & om).all() or min(*base.shape)<32 or min(float(base.std()),float(overlay.std()))<1e-6:
        raise ValueError('Choose a fully covered textured crop of at least 32 output pixels per side')
    window=cv2.createHanningWindow((base.shape[1],base.shape[0]),cv2.CV_32F)
    shift,response=cv2.phaseCorrelate(base.astype(np.float32),overlay.astype(np.float32),window)
    delta=[-shift[0]*w/base.shape[1],-shift[1]*h/base.shape[0]]
    if not np.isfinite([*delta,response]).all():
        raise ValueError('No finite translation estimate')
    proposed=matrix.copy()
    proposed[:2,2]+=delta
    return dict(matrix=proposed.tolist(),residual_translation_px=delta,response=float(response),
                alignment_id=alignment_id,roi=roi,saved=False,verified=False)


from stack_tools import register as register_stack_tools
from stitch_tools import register as register_stitch_tools
from intensity_tools import register as register_intensity_tools
from project_tools import register as register_project_tools
from stitch_jobs import register as register_stitch_jobs
from analysis_job_tools import register as register_analysis_jobs
from active_tools import register as register_active_tools
from net_tools import register as register_net_tools
register_stack_tools(server, PROJECT, visual_connect, connect, _image_result)
register_stitch_tools(server, PROJECT, visual_connect, connect, _image_result)
register_intensity_tools(server, PROJECT, visual_connect, connect, _image_result)
register_project_tools(server, PROJECT)
register_stitch_jobs(server, PROJECT)
register_analysis_jobs(server, PROJECT, _image_result)
register_active_tools(server, PROJECT, _image_result)
register_net_tools(server, PROJECT, _image_result)
from precision_tools import register as register_precision_tools
register_precision_tools(server, PROJECT, _image_result)
from multilayer_tools import register as register_multilayer_tools
register_multilayer_tools(server, PROJECT, _image_result)
from circuit_tools import register as register_circuit_tools
register_circuit_tools(server, PROJECT, _image_result)
from assistant_tools import register as register_assistant_tools
register_assistant_tools(server, PROJECT)


if __name__ == "__main__":
    from analysis_jobs import recover, watch
    if sys.argv[1:2] == ["--watch-project"]:
        folder = sys.argv[2] if len(sys.argv)>2 else input("Project folder (blank for last project): ").strip().strip('"')
        watch(Path(folder) if folder else PROJECT.current())
    else:
        if PROJECT.describe()["active"]:
            recover(PROJECT.current())
        server.run(transport="stdio")

