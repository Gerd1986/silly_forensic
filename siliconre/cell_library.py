"""Persisted, masked multi-layer cell templates and resumable tiled searches."""

import base64
import math

import cv2
import numpy as np
from image_preview import image_size
from intensity import metadata, window
from image_regions import layer_path, png_bytes, render_region
from logic_analysis import PINS, add_logic_cell
import stack_model as stack

TILE = 512
ORIENTATIONS = ("R0", "MX", "MY", "R180")


def rectangle(roi, bounds):
    if len(roi) != 4 or any(type(v) is not int for v in roi):
        raise ValueError("ROI must be four integer reference pixel edges [x,y,width,height]")
    x, y, w, h = roi
    if min(x, y) < 0 or min(w, h) < 1 or x + w > bounds[0] or y + h > bounds[1]:
        raise ValueError("ROI outside image")
    return x, y, w, h


def oriented(array, orientation):
    if orientation in ("MY", "R180"):
        array = array[::-1]
    if orientation in ("MX", "R180"):
        array = array[:, ::-1]
    return np.ascontiguousarray(array)


def pixels(template, layer):
    data = base64.b64decode(template["samples"][layer])
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)


def public(template):
    return {k: v for k, v in template.items() if k != "samples"}


def save_template(
    db,
    project,
    name,
    reference,
    layers,
    roi,
    pins,
    excludes=None,
    kind="",
    evidence="",
    key=None,
    expected=None,
    expected_stack_revision=None,
):
    if not name.strip() or len(name) > 200 or len(pins) > 100:
        raise ValueError("Provide a short template name and at most 100 named pins")
    if kind and (kind not in PINS or set(pins) != set(PINS[kind]) or not evidence.strip()):
        raise ValueError(
            "Typed templates require their named pins and independent function evidence"
        )
    bounds = image_size(layer_path(db, project, reference))
    x, y, w, h = rectangle(roi, bounds)
    if min(w, h) < 4 or max(w, h) > 1024 or len(layers) > 8:
        raise ValueError("Use a 4..1024 px footprint and up to eight layers")
    if reference not in layers:
        raise ValueError("Include the reference layer")
    for label, pin in pins.items():
        px, py = pin["xy"]
        if not label.strip() or pin["layer"] not in layers or not (0 <= px <= w and 0 <= py <= h):
            raise ValueError("Pins need names, selected layers, and template-relative coordinates")
    excludes = excludes or {}
    if set(excludes) - set(layers):
        raise ValueError("Mask references an unselected layer")
    stack.lock(db)
    paths, frames, revision, _ = stack.resolve(db, project, reference, layers)
    meta = dict(stack_revision=revision)
    bits = {name: metadata(paths[name])["bits"] for name in layers}
    if expected_stack_revision is not None and meta["stack_revision"] != expected_stack_revision:
        raise ValueError("Stack changed since preview; inspect the registered layers again")
    samples = {}
    for layer in layers:
        raw, covered, _ = render_region(
            paths[layer], roi, max(64, w, h), frames[layer], native=True
        )
        gray = np.rint(raw).astype(np.dtype(f"uint{bits[layer]}"))
        if not covered.all():
            raise ValueError(f"{layer}: template falls outside coverage")
        mask = np.ones((h, w), bool)
        for rect in excludes.get(layer, []):
            l, t, rw, rh = rectangle(rect, (w, h))
            mask[t : t + rh, l : l + rw] = False
        if mask.sum() < 8 or gray[mask].std() == 0:
            raise ValueError(f"{layer}: insufficient unmasked texture")
        samples[layer] = base64.b64encode(png_bytes(gray)).decode()
    data = dict(
        name=name,
        reference=reference,
        layers=layers,
        roi=roi,
        pins=pins,
        excludes=excludes,
        kind=kind,
        evidence=evidence,
        samples=samples,
        sample_bits=bits,
        stack_revision=meta["stack_revision"],
    )
    return public(stack.put(db, "cell_templates", data, key, expected))


def start_search(db, project, template_id, roi=None, threshold=0.8):
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("Threshold must be in (0,1]")
    stack.lock(db)
    t = stack.get(db, "cell_templates", template_id)
    bounds = image_size(layer_path(db, project, t["reference"]))
    roi = list(roi if roi is not None else (0, 0, *bounds))
    _, _, w, h = rectangle(roi, bounds)
    tw, th = t["roi"][2:]
    if w < tw or h < th:
        raise ValueError("Search area smaller than template")
    _, _, revision, _ = stack.resolve(db, project, t["reference"], t["layers"])
    if "sample_bits" not in t and any(
        metadata(layer_path(db, project, name))["bits"] == 16 for name in t["layers"]
    ):
        raise ValueError("Re-save this legacy template to capture native 16-bit samples")
    if revision != t["stack_revision"]:
        raise ValueError("Stack or source changed; recheck and save the template")
    cols = math.ceil((w - tw + 1) / TILE)
    rows = math.ceil((h - th + 1) / TILE)
    return stack.put(
        db,
        "cell_searches",
        dict(
            template_id=template_id,
            template_revision=t["revision"],
            roi=roi,
            threshold=threshold,
            stack_revision=revision,
            columns=cols,
            total=cols * rows,
            next_tile=0,
            status="running",
        ),
    )


def masked_scores(gray, valid, template, mask):
    # Three correlations compute zero-mean NCC over the enabled pixels only.
    mask = mask.astype(np.float32)
    count = mask.sum()
    centered = (template.astype(np.float32) - float(template[mask > 0].mean())) * mask
    energy = float(np.sum(centered**2))
    # Subtract the DC component first. At 32000 DN an uncentered float32
    # square sum can lose all the variance of a weak 16-bit feature.
    image = gray.astype(np.float32)
    image -= float(np.median(image[valid])) if valid.any() else 0.0

    def correlate(a, b):
        return cv2.matchTemplate(a, b, cv2.TM_CCORR)

    numerator = correlate(image, centered)
    sums = correlate(image, mask)
    variance = np.maximum(0, correlate(image**2, mask) - sums**2 / count)
    denom = np.sqrt(variance * energy)
    ok = (denom > 0.01) & (correlate(valid.astype(np.float32), mask) > count - 0.5)
    return np.clip(np.divide(numerator, denom, out=np.zeros_like(numerator), where=ok), -1, 1), ok


def search_window(path, roi, matrix):
    """Render a search halo in native strips without exceeding the public preview cap."""
    x, y, w, h = roi
    if max(w, h) <= 1536:
        raw, valid, _ = render_region(path, roi, max(64, w, h), matrix, native=True)
        return raw, valid
    raw = np.empty((h, w), np.float32)
    valid = np.empty((h, w), bool)
    for v in range(0, h, 1024):
        for u in range(0, w, 1024):
            part = [x + u, y + v, min(w - u, 1024), min(h - v, 1024)]
            sample, mask, _ = render_region(path, part, 1024, matrix, native=True)
            sl = np.s_[v : v + part[3], u : u + part[2]]
            raw[sl], valid[sl] = sample, mask
    return raw, valid


def tile_matches(paths, frames, t, job):
    x, y, w, h = job["roi"]
    tx, ty, tw, th = t["roi"]
    col = job["next_tile"] % job["columns"]
    row = job["next_tile"] // job["columns"]
    left, top = x + col * TILE, y + row * TILE
    right, bottom = min(left + TILE, x + w - tw + 1), min(top + TILE, y + h - th + 1)
    # Halo lets each tile see competing peaks across its edges. Only centers
    # owned by this tile are emitted. Coordinates here denote footprint origins.
    rx, ry = max(1, tw // 4), max(1, th // 4)
    x0, y0 = max(x, left - rx), max(y, top - ry)
    x1, y1 = min(x + w - tw + 1, right + rx), min(y + h - th + 1, bottom + ry)
    roi = [x0, y0, x1 - x0 + tw - 1, y1 - y0 + th - 1]
    scores = [[] for _ in ORIENTATIONS]
    coverage = [None for _ in ORIENTATIONS]
    for layer in t["layers"]:
        gray, valid = search_window(paths[layer], roi, frames[layer])
        sample = pixels(t, layer)
        mask = np.ones_like(sample)
        for l, top_mask, mw, mh in t["excludes"].get(layer, []):
            mask[top_mask : top_mask + mh, l : l + mw] = 0
        for i, orient in enumerate(ORIENTATIONS):
            score, ok = masked_scores(gray, valid, oriented(sample, orient), oriented(mask, orient))
            scores[i].append(score)
            coverage[i] = ok if coverage[i] is None else coverage[i] & ok
    means = np.stack(
        [np.where(ok, np.mean(per_layer, axis=0), -2.0) for ok, per_layer in zip(coverage, scores)]
    )
    best = means.max(axis=0).astype(np.float32)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    best[(abs(xx - tx) < tw) & (abs(yy - ty) < th)] = -2
    # Break ties by row then column. Ordering is identical in adjacent halos,
    # including a flat peak spanning several tile boundaries.
    rank = np.rint(best.astype(np.float64) * 1e6) * (best.size + 1)
    rank -= np.arange(best.size).reshape(best.shape)
    maxima = cv2.dilate(rank, np.ones((2 * ry + 1, 2 * rx + 1), np.uint8))
    for cy, cx in np.argwhere((best >= job["threshold"] - 1e-6) & (rank == maxima)):
        u, v = int(cx), int(cy)
        px, py = x0 + u, y0 + v
        if not (left <= px < right and top <= py < bottom):
            continue
        idx = int(np.argmax(means[:, v, u]))
        orient = ORIENTATIONS[idx]
        pins = {}
        for label, pin in t["pins"].items():
            dx, dy = pin["xy"]
            point = [
                px + (tw - dx if orient in ("MX", "R180") else dx),
                py + (th - dy if orient in ("MY", "R180") else dy),
            ]
            from precision_geometry import point as source_point
            native = source_point(frames[pin["layer"]], point)
            pins[label] = dict(layer=pin["layer"], reference_xy=point, source_xy=native.tolist())
        yield dict(
            template_id=t["id"],
            template_revision=t["revision"],
            reference=t["reference"],
            kind=t["kind"],
            roi=[px, py, tw, th],
            orientation=orient,
            pins=pins,
            score=float(best[v, u]),
            layer_scores={l: float(s[v, u]) for l, s in zip(t["layers"], scores[idx])},
            stack_revision=job["stack_revision"],
            status="candidate",
            note="",
            logic_cell=None,
        )


def advance(db, project, job_id, expected_revision, action="next", owner=None):
    """One bounded tile/transaction. Cursor and hits commit or roll back together."""
    stack.lock(db)
    job = stack.get(db, "cell_searches", job_id)
    if stack.exists(db, "analysis_jobs"):
        saved = db.execute(
            """SELECT job_id FROM analysis_jobs WHERE kind='scan'
            AND json_extract(options,'$.search_id')=? AND status!='completed'""",
            (job_id,),
        ).fetchone()
        if saved and saved[0] != owner:
            raise ValueError(f"Use the background queue to control this search (job {saved[0]})")
    if job["revision"] != expected_revision:
        raise ValueError("Search revision changed; reload progress")
    data = {k: v for k, v in job.items() if k not in ("id", "revision")}
    if action in ("pause", "resume") and job["status"] != "complete":
        data["status"] = "paused" if action == "pause" else "running"
    elif action == "next" and job["status"] == "running":
        t = stack.get(db, "cell_templates", job["template_id"])
        paths, frames, rev, _ = stack.resolve(db, project, t["reference"], t["layers"])
        if "sample_bits" not in t and any(
            metadata(paths[name])["bits"] == 16 for name in t["layers"]
        ):
            raise ValueError("Re-save this legacy template to capture native 16-bit samples")
        if t["revision"] != job["template_revision"] or rev != job["stack_revision"]:
            raise ValueError("Template, stack or images changed; start a new search")
        db.execute(
            "CREATE TABLE IF NOT EXISTS cell_search_hits(job TEXT,id TEXT,score REAL,PRIMARY KEY(job,id))"
        )
        db.execute(
            "CREATE INDEX IF NOT EXISTS cell_search_rank ON cell_search_hits(job,score DESC,id)"
        )
        for hit in tile_matches(paths, frames, t, job):
            key = stack.fingerprint([t["id"], t["revision"], rev, hit["roi"], hit["orientation"]])[
                :32
            ]
            if (
                not stack.exists(db, "cell_instances")
                or not db.execute("SELECT 1 FROM cell_instances WHERE id=?", (key,)).fetchone()
            ):
                stack.put(db, "cell_instances", hit, key)
            db.execute(
                "INSERT OR IGNORE INTO cell_search_hits VALUES(?,?,?)", (job_id, key, hit["score"])
            )
        data["next_tile"] += 1
        if data["next_tile"] == data["total"]:
            data["status"] = "complete"
    else:
        raise ValueError("Invalid action for current search status")
    return stack.put(db, "cell_searches", data, job_id, expected_revision)


def hits(db, job_id, limit=50, offset=0):
    stack.get(db, "cell_searches", job_id)
    if not 1 <= limit <= 200 or offset < 0:
        raise ValueError("Use a positive page size up to 200 and a nonnegative offset")
    if not stack.exists(db, "cell_search_hits"):
        return []
    ids = db.execute(
        "SELECT id FROM cell_search_hits WHERE job=? ORDER BY score DESC,id LIMIT ? OFFSET ?",
        (job_id, limit, offset),
    )
    return [stack.get(db, "cell_instances", key) for (key,) in ids]


def current_instance(db, project, key):
    hit = stack.get(db, "cell_instances", key)
    t = stack.get(db, "cell_templates", hit["template_id"])
    paths, frames, rev, _ = stack.resolve(db, project, t["reference"], t["layers"])
    if rev != hit["stack_revision"] or t["revision"] != hit["template_revision"]:
        raise ValueError("Instance evidence is stale; repeat the search")
    return hit, t, paths, frames


def compare(db, project, key):
    hit, t, paths, frames = current_instance(db, project, key)
    images = []
    for layer in t["layers"]:
        ref = oriented(pixels(t, layer), hit["orientation"])

        img, mask, _ = render_region(
            paths[layer], hit["roi"], max(64, *hit["roi"][2:]), frames[layer], native=True
        )
        if ref.dtype == np.uint8 and metadata(paths[layer])["bits"] == 16:
            img = np.clip(np.rint(img / 256.0), 0, 255)
        img = np.rint(img).astype(ref.dtype)
        if ref.dtype == np.uint16:
            lo, hi = int(ref.min()), int(ref.max())
            ref = window(ref, lo, max(hi, lo + 1))[0]
            img = window(img, lo, max(hi, lo + 1))[0]
        images.append((layer + " template", ref, np.ones_like(ref, bool)))
        images.append((layer + " match", img, mask))
    return hit, images


def review(db, project, key, expected, status, note, trace_ids=None):
    stack.lock(db)
    hit, t, _, _ = current_instance(db, project, key)
    if hit["revision"] != expected or status not in ("confirmed", "rejected", "candidate"):
        raise ValueError("Stale revision or invalid review status")
    if status != "candidate" and not note.strip():
        raise ValueError("A review note is required")
    if hit["logic_cell"] and (status != "confirmed" or trace_ids):
        raise ValueError("This instance is already linked to a confirmed logic cell")
    if trace_ids:
        if status != "confirmed" or not t["kind"]:
            raise ValueError("Link accepted traces only for a confirmed, typed instance")
        for pin, trace in trace_ids.items():
            row = db.execute("SELECT layer FROM trace_candidates WHERE id=?", (trace,)).fetchone()
            if pin not in t["pins"] or not row or row[0] != t["pins"][pin]["layer"]:
                raise ValueError("Pin and accepted trace must belong to the same layer")
        name = "cell_" + key
        add_logic_cell(db, name, t["kind"], t["reference"], trace_ids, note)
        hit["logic_cell"] = name
    data = {k: v for k, v in hit.items() if k not in ("id", "revision")}
    data.update(status=status, note=note)
    return stack.put(db, "cell_instances", data, key, expected)
