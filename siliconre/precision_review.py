"""Common inspection surfaces for desktop and MCP."""

import numpy as np
from image_regions import render_region
from precision_match import normalized
import precision_jobs as ps
import analysis_jobs as jobs


def errors(points, roi, shape, stage, threshold, density):
    """Worst measured check in each occupied bin. No spatial interpolation."""
    h, w = shape
    x, y, rw, rh = roi
    nx = max(1, round(density * rw / max(rw, rh)))
    ny = max(1, round(density * rh / max(rw, rh)))
    cells = np.full((ny, nx), -1.0, dtype=float)
    for p in points:
        if p["role"] != "check":
            continue
        a, b = p["at"]
        if x <= a < x + rw and y <= b < y + rh:
            i, j = int((a - x) * nx / rw), int((b - y) * ny / rh)
            cells[j, i] = max(cells[j, i], p[stage])
    t = np.clip(cells / threshold, 0, 1)
    color = np.stack(
        [
            np.interp(t, [0, 0.5, 1], curve)
            for curve in ([25, 247, 218], [180, 186, 47], [150, 57, 65])
        ],
        axis=2,
    ).astype(np.uint8)
    color[cells < 0] = [42, 50, 62]
    return color[(np.arange(h) * ny // h)[:, None], (np.arange(w) * nx // w)[None, :]]


def preview(project, key, layer, roi=None, max_side=768):
    with jobs.connection(project) as db:
        report, opts = ps.load(db, key)
        paths = ps.validate(db, project, opts)
    base = opts["reference"]
    if layer not in paths or layer == base:
        raise ValueError("Select an overlay from this run")
    roi = roi or [0, 0, *opts["size"]]
    if len(roi) != 4:
        raise ValueError("Use x, y, width and height in reference coordinates")
    ref, rm, _ = render_region(paths[base], roi, max_side, native=True)
    red = np.uint8(normalized(ref, rm) * 255)
    views = []
    maps = []
    points = [p for p in report["points"] if layer in p["pair"]]
    m = report["models"][layer]
    for stage, frame in [
        ("before", opts["initial"][layer]),
        ("after", dict(matrix=m["matrix"], precision=dict(source=m, target=None))),
    ]:
        raw, valid, _ = render_region(paths[layer], roi, max_side, frame, native=True)
        cyan = np.uint8(normalized(raw, valid) * 255)
        views.append((stage + " overlay", np.dstack([red, cyan, cyan]), rm & valid))
        maps.append(
            (
                stage + " check errors",
                errors(points, roi, ref.shape, stage, opts["tolerance"], opts["density"]),
                None,
            )
        )
    meta = dict(
        job_id=key,
        layer=layer,
        reference=base,
        roi=roi,
        summary=report["summary"],
        overlay="Red reference, cyan overlay. Transparent outside common coverage.",
        errors="Worst check per bin across pairs involving this overlay. Slate = no sample.",
        legend_px=dict(teal=0, amber=opts["tolerance"] / 2, red_at_or_above=opts["tolerance"]),
    )
    return meta, views + maps
