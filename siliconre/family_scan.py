"""Family measurements on the reference grid. No material labels or net edits."""

import math
import warnings

import cv2
import numpy as np

import cell_library as cells
from image_preview import image_size
from image_regions import render_region
from intensity import metadata
import stack_model as stack

MODES = ("linear", "background_3", "background_7", "local_3", "local_7", "clahe_1", "clahe_2")
MAX_SAMPLES = 12_000_000


def prepare(
    db,
    project,
    layer,
    search_id="",
    rois=None,
    reference="",
    overlay="",
    instance_ids=None,
    confirmed_only=False,
    limit=32,
    pitch=22,
    margin=0,
    contact_level=0,
    refine_px=0,
    min_delta=2.0,
    orientations=None,
):
    """Freeze the membership, geometry, masks and registration for reproducible resumption."""
    if bool(search_id) == bool(rois):
        raise ValueError("Supply either a finished search ID or explicit reference ROIs")
    if not (
        2 <= limit <= 64
        and 4 <= pitch <= 128
        and 0 <= margin <= 20
        and math.isfinite(min_delta)
        and 0 < min_delta <= 65535
    ):
        raise ValueError("Choose 2..64 cells, pitch 4..128, margin 0..20 and positive contrast")
    if not 0 <= refine_px <= 16:
        raise ValueError("Choose 0..16 pixels of local refinement")
    excludes = []
    members = []
    if search_id:
        if orientations:
            raise ValueError("Search hits already have orientations")
        job = stack.get(db, "cell_searches", search_id)
        if job["status"] != "complete":
            raise ValueError("Wait for the search to finish before building a family")
        t = stack.get(db, "cell_templates", job["template_id"])
        if t["revision"] != job["template_revision"]:
            raise ValueError("Template changed. Repeat the search")
        reference = t["reference"]
        layer = layer or reference
        excludes = t["excludes"].get(layer, [])
        members.append(dict(roi=t["roi"], orientation="R0", id=t["id"], status="template"))
        if instance_ids is not None:
            if len(set(instance_ids)) != len(instance_ids) or not 1 <= len(instance_ids) < limit:
                raise ValueError("Select distinct hits within the family size limit")
            for key in instance_ids:
                if not db.execute(
                    "SELECT 1 FROM cell_search_hits WHERE job=? AND id=?", (search_id, key)
                ).fetchone():
                    raise ValueError("Instance outside this search")
            matches = [stack.get(db, "cell_instances", key) for key in instance_ids]
        else:
            matches = (
                stack.get(db, "cell_instances", row[0])
                for row in db.execute(
                    "SELECT id FROM cell_search_hits WHERE job=? ORDER BY score DESC,id",
                    (search_id,),
                )
            )
        for hit in matches:
            if hit["status"] == "rejected" or (confirmed_only and hit["status"] != "confirmed"):
                if instance_ids:
                    raise ValueError("Selected instance fails review filter")
                continue
            members.append({k: hit[k] for k in ("id", "roi", "orientation", "revision", "status")})
            if len(members) == limit:
                break
        if stack.resolve(db, project, reference, t["layers"])[2] != job["stack_revision"]:
            raise ValueError("Search images or registration changed. Repeat the search")
    else:
        if instance_ids or confirmed_only:
            raise ValueError("Hit filters require a search")
        reference = reference or layer
        orientations = orientations or ["R0"] * len(rois)
        if len(orientations) != len(rois) or len(rois) > limit:
            raise ValueError("Supply one orientation per ROI within the family size limit")
        for i, (roi, orient) in enumerate(zip(rois, orientations)):
            if orient not in ORIENTATIONS and (orient != "auto" or i == 0):
                raise ValueError(
                    "Set the first orientation explicitly and select known orientations or auto"
                )
            members.append(dict(id=str(i), roi=roi, orientation=orient, status="manual"))
    if len(members) < 2:
        raise ValueError("Need at least two eligible cells including the template")
    names = list(dict.fromkeys([reference, layer] + ([overlay] if overlay else [])))
    paths, frames, rev, _ = stack.resolve(db, project, reference, names)
    bounds = image_size(paths[reference])
    bits = metadata(paths[layer])["bits"]
    if not 0 <= contact_level < 1 << bits:
        raise ValueError("Contact mask limit must be in native units")
    sizes = set()
    for m in members:
        size = cells.rectangle(m["roi"], bounds)[2:]
        if m["orientation"] in TRANSPOSED or (m["orientation"] == "auto" and size[::-1] in sizes):
            size = size[::-1]
        sizes.add(size)
    w, h = next(iter(sizes))
    if refine_px and min(w, h) <= 2 * refine_px + 4:
        raise ValueError("Refinement must leave at least five central pixels")
    if (
        len(sizes) != 1
        or min(w, h) < 4
        or max(w, h) > 1536
        or w * h * len(members) > MAX_SAMPLES
        or len({tuple(m["roi"]) for m in members}) != len(members)
    ):
        raise ValueError(
            "Use distinct, equal-size 4..1536 px cells, at most 12M sample pixels total"
        )
    return dict(
        layer=layer,
        reference=reference,
        overlay=overlay,
        members=members,
        excludes=excludes,
        pitch=pitch,
        margin=margin,
        min_delta=min_delta,
        stack_revision=rev,
        layers=names,
        bits=bits,
        contact_level=contact_level,
        refine_px=refine_px,
        precision=frames[layer].get("precision"),
        source_to_reference=frames[layer]["matrix"].tolist(),
        search_id=search_id,
    )


def validate(db, project, plan):
    paths, frames, revision, _ = stack.resolve(db, project, plan["reference"], plan["layers"])
    if revision != plan["stack_revision"]:
        raise ValueError("Stack or source changed. Start a new family")
    if plan["search_id"]:
        job = stack.get(db, "cell_searches", plan["search_id"])
        t = stack.get(db, "cell_templates", job["template_id"])
        if (
            job["template_revision"] != t["revision"]
            or job["stack_revision"] != stack.resolve(db, project, t["reference"], t["layers"])[2]
        ):
            raise ValueError("Cell template or search registration changed")
        for m in plan["members"][1:]:
            if stack.get(db, "cell_instances", m["id"])["revision"] != m["revision"]:
                raise ValueError("Cell review changed. Start a new family")
    return paths, frames


TRANSPOSED = ("R90", "R270", "D", "AD")
ORIENTATIONS = (*cells.ORIENTATIONS, *TRANSPOSED)


def orient(a, direction):
    if direction in TRANSPOSED:
        # x and y exchange roles before the two optional flips.
        a = a.T
        direction = {"R90": "MY", "R270": "MX", "D": "R0", "AD": "R180"}[direction]
    return cells.oriented(a, direction)


def translated(a, dx, dy):
    # The output at x,y reads the input at x+dx,y+dy. Never wrap missing edges.
    if not (dx or dy):
        return a.copy()
    out = np.zeros_like(a)
    h, w = a.shape
    x, y = max(0, -dx), max(0, -dy)
    ww, hh = w - abs(dx), h - abs(dy)
    out[y : y + hh, x : x + ww] = a[y + dy : y + dy + hh, x + dx : x + dx + ww]
    return out


def registration(raw, cover, anchor, direction, radius):
    if anchor is None or (not radius and direction != "auto"):
        return direction, 0, 0, None
    h, w = anchor["raw"].shape
    center = np.s_[radius : h - radius, radius : w - radius]
    target = anchor["raw"][center]
    mask = anchor["cover"][center].astype(np.uint8)
    if mask.sum() < 8 or target[mask > 0].std() == 0:
        raise ValueError("Insufficient contrast for family registration")
    hypotheses = []
    for name in ORIENTATIONS if direction == "auto" else [direction]:
        img = orient(raw, name)
        if img.shape != (h, w):
            continue
        scores, ok = cells.masked_scores(img, orient(cover, name), target, mask)
        if ok.any():
            y, x = np.unravel_index(np.argmax(np.where(ok, scores, -2.0)), scores.shape)
            hypotheses.append((float(scores[y, x]), name, int(x) - radius, int(y) - radius))
    hypotheses.sort(reverse=True)
    if not hypotheses or hypotheses[0][0] < 0.30:
        raise ValueError("No matching orientation. Check the family or supply aligned ROIs")
    if len(hypotheses) > 1 and hypotheses[0][0] - hypotheses[1][0] < 0.04:
        raise ValueError("Ambiguous cell orientation. Specify it explicitly")
    score, name, dx, dy = hypotheses[0]
    return name, dx, dy, score


def sample(db, project, plan, index, anchor=None):
    paths, frames = validate(db, project, plan)
    m = plan["members"][index]
    roi = m["roi"]

    def read(name):
        a, valid, info = render_region(
            paths[name], roi, max(64, *roi[2:]), frames[name], native=True
        )
        if info.get("source_sampling_step") != 1 or not valid.any():
            raise ValueError("Insufficient native coverage for cell " + m["id"])
        return a, valid

    raw, covered = read(plan["layer"])
    name, dx, dy, score = registration(raw, covered, anchor, m["orientation"], plan["refine_px"])

    def transform(a):
        return translated(orient(a, name), dx, dy)

    a, cover = transform(raw), transform(covered)
    valid = cover.copy()
    for x, y, w, h in plan["excludes"]:
        valid[y : y + h, x : x + w] = False
    if plan["margin"] or plan["contact_level"]:
        level = plan["contact_level"] or (1 << plan["bits"]) - 1
        bright = (a >= level) & cover
        k = plan["margin"] * 2 + 1
        valid &= cv2.dilate(bright.astype(np.uint8), np.ones((k, k), np.uint8)) == 0
    if valid.sum() < 8:
        raise ValueError("Fewer than 8 valid pixels in cell " + m["id"])
    data = dict(
        raw=a,
        valid=valid,
        cover=cover,
        orientation=name,
        offset=[dx, dy],
        fit=score if score is not None else -1.0,
    )
    if plan["overlay"]:
        data["overlay"], data["overlay_valid"] = map(transform, read(plan["overlay"]))
    return data


def masked_average(a, valid, width):
    size = (width, width)
    weight = cv2.blur(valid.astype(np.float32), size, borderType=cv2.BORDER_CONSTANT)
    total = cv2.blur(np.where(valid, a, 0).astype(np.float32), size, borderType=cv2.BORDER_CONSTANT)
    return total / np.maximum(weight, 1e-8), weight


def limits(a, valid):
    if not valid.any():
        return 0.0, 1.0
    low, high = map(float, np.percentile(a[valid], [1, 99]))
    if high <= low:
        low, high = float(a[valid].min()), float(a[valid].max())
    return low, max(high, low + 1.0e-6)


def byte(a, valid, bounds=None):
    low, high = bounds or limits(a, valid)
    return np.rint(255 * np.clip((a - low) / np.maximum(1.0e-8, high - low), 0, 1)).astype(np.uint8)


def contrast(a, valid, mode, pitch):
    """Seven inspection mappings. None of these feed the quantitative measurements."""
    if mode not in MODES:
        raise ValueError("Unknown display mapping")
    if mode.startswith("background"):
        base, _ = masked_average(a, valid, int(mode[-1]) * pitch | 1)
        return byte(a - base, valid)
    low, high = limits(a, valid)
    if mode.startswith("local"):
        side = pitch * int(mode[-1])
        h, w = a.shape
        rows, cols = max(1, round(h / side)), max(1, round(w / side))
        grid = np.empty((rows, cols, 2), np.float32)
        for i in range(rows):
            for j in range(cols):
                sl = np.s_[i * h // rows : (i + 1) * h // rows, j * w // cols : (j + 1) * w // cols]
                mask = valid[sl]
                grid[i, j] = limits(a[sl], mask) if mask.sum() >= 16 else (low, high)
        lo, hi = cv2.resize(grid, (w, h)).transpose(2, 0, 1)
        return byte(a, valid, (lo, lo + np.maximum(hi - lo, max(1.0, 0.35 * (high - low)))))
    if mode.startswith("clahe"):
        normalized = np.where(valid, np.clip((a - low) / (high - low), 0, 1), 0.5)
        image = np.rint(65535 * normalized).astype(np.uint16)
        n = max(1, min(8, min(a.shape) // pitch))
        return (cv2.createCLAHE(float(mode[-1]), (n, n)).apply(image) >> 8).astype(np.uint8)
    return byte(a, valid, (low, high))


def source_point(plan, member, x, y):
    left, top, w, h = member["roi"]
    dx, dy = member.get("offset", [0, 0])
    x, y = x + dx, y + dy
    u, v = {
        "R0": (x, y),
        "MX": (w - 1 - x, y),
        "MY": (x, h - 1 - y),
        "R180": (w - 1 - x, h - 1 - y),
        "R90": (w - 1 - y, x),
        "R270": (y, h - 1 - x),
        "D": (y, x),
        "AD": (w - 1 - y, h - 1 - x),
    }[member["orientation"]]
    from precision_geometry import point
    frame = dict(matrix=plan["source_to_reference"], precision=plan.get("precision"))
    xy = point(frame, [left + u + 0.5, top + v + 0.5])
    return [float(xy[0] - 0.5), float(xy[1] - 0.5)]


def transitions(plan, median, valid, samples):
    """Five parallel profiles and a displaced control. Scores denote repetition only."""
    pitch = plan["pitch"]
    d, rad = max(2, round(pitch * 0.55)), max(1, round(pitch * 0.18))
    offset, step = round(pitch * 1.45), max(1, pitch // 6)
    h, w = median.shape
    pad = 2 * d + rad
    if min(h, w) <= 2 * pad:
        return []
    avg, support = masked_average(median, valid, 2 * rad + 1)
    yy, xx = np.mgrid[pad : h - pad : step, pad : w - pad : step]
    proposals = []
    threshold = plan["min_delta"]
    for axis in ("x", "y"):
        dx, dy = (d, 0) if axis == "x" else (0, d)
        diffs = []
        for i in range(-2, 3):
            x, y = xx + i * dy, yy + i * dx
            a, b = (y + dy, x + dx), (y - dy, x - dx)
            ok = (support[a] >= 0.9) & (support[b] >= 0.9) & valid[y, x]
            diffs.append(np.where(ok, avg[a] - avg[b], 0))
        values = np.stack(diffs)
        signal = np.median(values, axis=0)
        agree = (values * np.sign(signal) >= threshold * 0.75).sum(axis=0)
        mask = (agree >= 4) & (np.abs(signal) >= threshold)
        # Favor coherent weak transitions without suppressing all stronger features.
        score = np.where(mask, agree + np.minimum(np.abs(signal) / threshold, 4) * 0.1, 0)
        top = np.argsort(score.ravel(), kind="stable")[-256:][::-1]
        for j in top:
            r, c = np.unravel_index(j, signal.shape)
            if score[r, c] > 0:
                proposals.append(
                    (float(score[r, c]), int(xx[r, c]), int(yy[r, c]), axis, float(signal[r, c]))
                )

    def check(frame, x, y, axis):
        values = []
        dx, dy = (d, 0) if axis == "x" else (0, d)
        for shift in range(-2, 3):
            means = []
            for side in (-1, 1):
                u, v = x + side * dx + shift * dy, y + side * dy + shift * dx
                if u < rad or v < rad or u + rad >= w or v + rad >= h:
                    break
                sl = np.s_[v - rad : v + rad + 1, u - rad : u + rad + 1]
                mask = frame["valid"][sl]
                if mask.mean() < 0.9:
                    break
                means.append(float(np.median(frame["raw"][sl][mask])))
            if len(means) == 2:
                values.append(means[1] - means[0])
        return float(np.median(values)) if len(values) >= 4 else None

    out = []
    for _, x, y, axis, delta in sorted(proposals, reverse=True):
        if any((x - e["x"]) ** 2 + (y - e["y"]) ** 2 < (2 * pitch) ** 2 for e in out):
            continue
        cx = x + (offset if x < w / 2 else -offset) if axis == "x" else x
        cy = y + (offset if y < h / 2 else -offset) if axis == "y" else y
        raw = [check(s, x, y, axis) for s in samples]
        control = [check(s, cx, cy, axis) for s in samples]
        required = math.ceil(0.75 * len(samples))
        count = sum(v is not None and v * np.sign(delta) >= threshold for v in raw)
        localized = (
            sum(v is not None for v in control) >= required
            and sum(v is not None and abs(v) >= threshold for v in control) < required
        )
        out.append(
            dict(
                x=x,
                y=y,
                axis=axis,
                delta=delta,
                support=int(count),
                total=len(raw),
                repeatable=bool(count >= required),
                localized=bool(localized),
                values=raw,
                control=control,
            )
        )
        if len(out) == 16:
            break
    return out


def reduce_family(plan, samples):
    frames = np.stack([np.where(s["valid"], s["raw"], np.nan) for s in samples])
    count = np.isfinite(frames).sum(axis=0).astype(np.uint8)
    valid = count > len(frames) // 2
    if not valid.any():
        raise ValueError("No pixel covered by a strict majority of cells")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nan_to_num(np.nanmedian(frames, axis=0))
        mean = np.nan_to_num(np.nanmean(frames, axis=0, dtype=np.float64)).astype(np.float32)
        mad = np.nan_to_num(np.nanmedian(np.abs(frames - median), axis=0))
    small, mid, large = [
        masked_average(median, valid, max(3, round(plan["pitch"] * f) | 1))[0]
        for f in (0.41, 2.23, 5.5)
    ]
    edges = transitions(plan, median, valid, samples)
    rows = []
    for m, s in zip(plan["members"], samples):
        both = valid & s["valid"]
        a, b = s["raw"][both].astype(float), median[both].astype(float)
        corr = (
            float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and a.std() > 0 and b.std() > 0 else None
        )
        rows.append(
            dict(
                id=m["id"],
                roi=m["roi"],
                orientation=str(s["orientation"]),
                offset=s["offset"].tolist(),
                fit=float(s["fit"]) if float(s["fit"]) >= 0 else None,
                status=m["status"],
                count=int(both.sum()),
                correlation=corr,
                median_abs_delta=float(np.median(abs(a - b))) if len(a) else None,
            )
        )
    result = dict(
        layer=plan["layer"],
        reference=plan["reference"],
        overlay=plan["overlay"],
        bits=plan["bits"],
        cells=rows,
        coverage=float(valid.mean()),
        precision=plan.get("precision"),
        source_to_reference=plan["source_to_reference"],
        stack_revision=plan["stack_revision"],
        transitions=edges,
        review_count=sum(e["repeatable"] and e["localized"] for e in edges),
        note="Registered native units. Correlations include the member. Image transitions only.",
    )
    return result, dict(
        median=median,
        mean=mean,
        mad=mad,
        count=count,
        valid=valid,
        fine=small - mid,
        broad=mid - large,
    )


def preview(plan, result, summary, s, index, mode="linear", statistic="median"):
    if statistic not in ("median", "mean", "mad", "fine", "broad", "count"):
        raise ValueError("Unknown family map")
    raw, valid = s["raw"], s["valid"]
    shared = valid & summary["valid"]
    gray = contrast(raw, valid, mode, plan["pitch"])
    base = byte(summary["median"], summary["valid"])
    marks = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB)
    probes = []
    for e in result["transitions"]:
        xy = (e["x"], e["y"])
        chosen = e["repeatable"] and e["localized"]
        cv2.drawMarker(
            marks, xy, (40, 235, 180) if chosen else (255, 172, 46), cv2.MARKER_CROSS, 9, 1
        )
        probes.append(
            dict(
                xy=xy, source_xy=source_point(plan, plan["members"][index], *xy), prioritized=chosen
            )
        )
    if "overlay" in s:
        other = byte(s["overlay"], s["overlay_valid"])
        fused = np.dstack((gray, other, other))
        label, mask = plan["layer"] + " / " + plan["overlay"], s["cover"] & s["overlay_valid"]
    else:
        fused = byte(summary["mad"], summary["valid"])
        label, mask = "Median absolute deviation", summary["valid"]
    frames = [
        ("Source", byte(raw, s["cover"], (0, (1 << plan["bits"]) - 1)), s["cover"]),
        ("Window / " + mode, gray, valid),
        ("Family / " + statistic, byte(summary[statistic], summary["valid"]), summary["valid"]),
        ("Absolute difference from median", byte(abs(raw - summary["median"]), shared), shared),
        ("Transitions for review", marks, summary["valid"]),
        (label, fused, mask),
    ]
    return dict(
        member=result["cells"][index],
        layer=plan["layer"],
        probes=probes,
        coordinates="Oriented cell pixel indices. source_xy uses layer pixel indices.",
        modes=MODES,
        statistic=statistic,
        mode=mode,
    ), frames
