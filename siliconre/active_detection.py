"""Non-destructive OD / Poly image hypotheses, in native grayscale units.

Two supported diffusion banks are required. Adaptive scans can follow a
drifting centerline along either dominant axis.
The sign of a contrast does not determine doping or source/drain assignment.
"""

import cv2
import numpy as np

import active_geometry as geometry
from family_scan import byte

VERSION = "od-2.2"
COLORS = dict(
    active=(27, 210, 151),
    poly=(82, 169, 255),
    contacts=(255, 200, 74),
    wells=(184, 139, 255),
    transistors=(255, 87, 105),
    rejected=(246, 147, 54),
    merged=(231, 110, 231),
)
LIMIT = 2000


def morph(mask, op, w, h):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(1, w) | 1, max(1, h) | 1))
    return cv2.morphologyEx(mask.astype(np.uint8), op, kernel).astype(bool)


def components(mask):
    return cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)


def split(a, valid, polarity="auto", level=None):
    """Otsu on a local native range. Use exact sample boundaries even for a 1 DN step."""
    v = a[valid]
    if not v.size:
        return np.zeros_like(valid), dict(polarity=polarity, level=None, contrast=0.0)
    lo, hi = float(v.min()), float(v.max())
    if level is None:
        if hi <= lo:
            return np.zeros_like(valid), dict(polarity=polarity, level=None, contrast=0.0)
        hist, edges = np.histogram(v.astype(np.float64), bins=2048, range=(lo, hi))
        count = hist.cumsum(dtype=float)
        moment = (hist * np.arange(len(hist))).cumsum()
        between = (moment * count[-1] - count * moment[-1]) ** 2 / np.maximum(
            1, count * (count[-1] - count)
        )
        cut = edges[1 + int(between.argmax())]
        lower, upper = v[v < cut], v[v >= cut]
        level = (
            0.5 * (float(lower.max()) + float(upper.min()))
            if lower.size and upper.size
            else 0.5 * (lo + hi)
        )
    positive = a >= level
    if polarity == "auto":
        polarity = "dark" if positive[valid].mean() > 0.5 else "bright"
    selected = positive if polarity == "bright" else a <= level
    one, two = v[selected[valid]], v[~selected[valid]]
    contrast = (
        abs(float(np.mean(one, dtype=float)) - float(np.mean(two, dtype=float)))
        if one.size and two.size
        else 0.0
    )
    return selected & valid, dict(
        polarity=polarity, level=round(float(level), 5), contrast=round(contrast, 4)
    )


def fill(a, good, size):
    # Normalized filtering avoids introducing a zero-valued halo around masked contacts.
    size = max(3, round(size) | 1)

    def blur(x):
        return cv2.boxFilter(x, cv2.CV_32F, (size, size), borderType=cv2.BORDER_REPLICATE)

    support = blur(good.astype(np.float32))
    result = blur(np.where(good, a, 0.0)) / np.maximum(support, 1e-6)
    result[support < 0.01] = float(np.median(a[good])) if good.any() else 0.0
    return result, support


def compact(mask, pitch):
    count, labels, stats, _ = components(mask)
    select = np.zeros(count, bool)
    if count > 1:
        w, h, area = stats[1:, 2:].T
        select[1:] = (
            (np.minimum(w, h) >= max(2, pitch // 6))
            & (np.maximum(w, h) <= 2 * pitch)
            & (np.maximum(w, h) <= np.minimum(w, h) * 1.95)
            & (area >= 0.35 * w * h)
        )
    return select[labels]


def spots(raw, pitch):
    q1, m, q3 = np.percentile(raw, [25, 50, 75])
    gap = max(4.0, float(q3 - q1) * 2.5)
    # Isolated, extreme spots are only *possible* contacts.
    return compact((raw > m + gap) | (raw < m - gap), pitch)


def ridge(a, pitch, sign):
    """Axial lines supported by contrast against *both* flanks, without wraparound."""
    d = pitch
    out = np.zeros_like(a)
    if a.shape[1] > 2 * d:
        v = sign * a
        out[:, d:-d] = v[:, d:-d] - np.maximum(v[:, : -2 * d], v[:, 2 * d :])
    return out


def lines(raw, skip, pitch, polarity, level, delta, adaptive=False):
    clean = raw.copy()
    if skip.any():
        b, _ = fill(raw, ~skip, 2 * pitch + 1)
        clean[skip] = b[skip]
    # Native binary masks need no smoothing or illumination estimate.
    binary = bool(np.all((clean == clean.min()) | (clean == clean.max())))
    if level is not None or binary:
        mask, info = split(clean, ~skip, polarity, level)
        return [mask, mask], dict(info, method="level"), clean
    s = max(0.65, pitch * 0.105)
    sm = cv2.GaussianBlur(clean, (0, 0), s)
    noise = float(np.median(np.abs(clean - sm))) * 1.4826
    if polarity == "auto":
        q1, med, q2 = np.percentile(sm, [0.5, 50, 99.5])
        polarity = "dark" if med - q1 > q2 - med else "bright"
    sign = 1 if polarity == "bright" else -1
    contrasts = [ridge(sm, pitch, sign), ridge(sm.T, pitch, sign).T]
    peak = max(float(np.percentile(v, 99.7)) for v in contrasts)
    floor = max(delta, 0.35 * peak, noise / max(1, s))
    masks = []
    ranges = []
    for axis, v in enumerate(contrasts):
        threshold = floor
        if adaptive:
            threshold = geometry.local_floor(v, pitch, floor, delta, noise / max(1, s))
            ranges.append([round(float(threshold.min()), 4), round(float(threshold.max()), 4)])
        m = v >= threshold
        if axis:
            m = m.T
        m = morph(m, cv2.MORPH_CLOSE, max(1, pitch // 5), max(1, pitch // 2))
        m = morph(m, cv2.MORPH_OPEN, 1, max(3, round(1.2 * pitch)))
        masks.append(m.T.copy() if axis else m)
    return (
        masks,
        dict(
            method="local paired flanks" if adaptive else "paired flanks",
            polarity=polarity,
            contrast_floor=round(floor, 4),
            noise=round(noise, 4),
            **({"local_ranges": ranges} if adaptive else {}),
        ),
        clean,
    )


def infer_od(clean, excluded, pitch, polarity, level, delta, poly_sign, adaptive=False):
    # Ignore line and spot amplitudes, then reconstruct the broader field across gaps.
    good = ~morph(excluded, cv2.MORPH_DILATE, pitch // 3, pitch // 3)
    broad, support = fill(clean, good, 2 * pitch + 1)
    fine, weight = fill(clean, good, round(0.7 * pitch))
    field = np.where(weight > 0.35, fine, broad)
    field = cv2.GaussianBlur(field, (0, 0), max(0.7, pitch * 0.14))
    valid = support > 0.05
    # A missing OD layer often has weak contrast over a large part of a cell.
    # Choose the minority mode by default; the operator can explicitly invert it.
    local = adaptive and level is None
    if local:
        mask, info = geometry.adaptive_od(field, valid, pitch, polarity, delta, poly_sign, split)
    else:
        mask, info = split(field, valid, polarity, level)
    if not local and polarity == "auto" and mask.sum() > 0.35 * valid.sum():
        # Nearly equal modes flip under small changes of crop or sample count.
        # Use the Poly sign only as a deterministic, explicitly labelled tie-breaker.
        mask, info = split(field, valid, poly_sign, level)
        info["ambiguous"] = True
    if info["contrast"] < delta:
        mask[:] = False
    k = max(3, round(0.5 * pitch))
    mask = morph(morph(mask, cv2.MORPH_CLOSE, k, k), cv2.MORPH_OPEN, k, k) & valid
    return mask, info, field, valid


def bounds(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def regions(mask, roi, kind, minimum, span, audit=None):
    x0, y0, width, height = roi
    n, labels, stats, centers = components(mask)
    keep = np.zeros(n, np.int32)
    objects = []
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        if area < minimum or min(w, h) < span:
            if audit is not None:
                reason = "area_too_small" if area < minimum else "span_too_short"
                audit.reject(kind, "", labels, i, (x, y, w, h), reason, area_px=area,
                             minimum_px=minimum, span_px=min(w, h), required_span_px=span)
            continue
        if len(objects) >= LIMIT:
            raise ValueError("Too many regions. Increase minimum area or choose a smaller ROI.")
        j = len(objects) + 1
        keep[i] = j
        contour = cv2.findContours(
            (labels[y : y + h, x : x + w] == i).astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )[0]
        c = max(contour, key=cv2.contourArea)
        poly = cv2.approxPolyDP(c, max(0.8, 0.002 * cv2.arcLength(c, True)), True).reshape(-1, 2)
        while len(poly) > 180:
            poly = poly[::2]
        ax, ay = x0 + x, y0 + y
        points = (poly + [ax + 0.5, ay + 0.5]).tolist() if len(poly) >= 3 else bounds(ax, ay, w, h)
        objects.append(
            dict(
                id=kind[0].upper() + str(j),
                kind=kind,
                status="candidate",
                box=[ax, ay, w, h],
                center=(centers[i] + [x0 + 0.5, y0 + 0.5]).tolist(),
                area_px=area,
                outline=points,
                clipped=(x == 0 or y == 0 or x + w == width or y + h == height),
            )
        )
    return keep[labels], objects


def crossings(od, lines, contacts, wells, roi, pitch, coverage, raw, field,
              audit=None, adaptive=False):
    """Evaluate overlap as gate, A / B as unnamed bank samples, never as pins."""
    x0, y0 = roi[:2]
    candidates = []
    gate_pixels = np.zeros(od.shape, bool)
    for axis, line in enumerate(lines):
        active, track, spots, well, paint = [
            a.T if axis else a for a in (od, line, contacts, wells, gate_pixels)
        ]
        height, width = active.shape
        known = coverage.T if axis else coverage
        image = raw.T if axis else raw
        od_field = field.T if axis else field

        def xy(u, v):
            x, y = (v, u) if axis else (u, v)
            return [x0 + float(x), y0 + float(y)]

        n, labels, stats, _ = components((active > 0) & track)
        # A contact counts only when it lies in the same connected bank, within the search radius.
        _, islands, _, _ = components((active > 0) & ~track)
        for i in range(1, n):
            x, y, w, h, area = map(int, stats[i])
            # Binary and fixed-level Poly feed the identical mask twice. Assign
            # each overlap to its dominant direction once, including tilted runs.
            if lines[0] is lines[1] and (h < w or (h == w and axis)):
                continue

            def reject(reason, **metrics):
                if audit is not None:
                    audit.reject("transistor", "horizontal" if axis else "vertical",
                                 labels, i, (x, y, w, h), reason, area_px=area, **metrics)

            if h < max(4, pitch // 2):
                reject("gate_too_short", minimum_px=max(4, pitch // 2))
                continue
            piece = labels[y : y + h, x : x + w] == i
            rows = np.flatnonzero(piece.any(axis=1))
            left = x + piece[rows].argmax(axis=1)
            right = x + w - 1 - piece[rows, ::-1].argmax(axis=1)
            rows = rows + y
            centers = (left + right) / 2.0
            # A sloping arm's box width includes drift. Test its occupied rows instead.
            span = float(np.median(right - left + 1)) if adaptive else w
            density = area / (float(np.sum(right-left+1)) if adaptive else w*h)
            if (adaptive and h < w) or h < 1.25 * span or span > 2 * pitch or density < .38:
                reject("gate_shape", length_px=h, width_px=span, max_width_px=2*pitch,
                       min_aspect=1.25, occupancy=round(density, 4), min_occupancy=.38)
                continue
            contact_fraction = float(spots[y : y + h, x : x + w][piece].mean())
            if contact_fraction > 0.35:
                reject("contact_overlap", fraction=round(contact_fraction, 4), maximum=.35)
                continue
            ys, xs = np.where(piece)
            mid = int(np.median(xs)) + x
            region = int(active[y + ys[0], x + xs[0]])
            thick = max(1, int(round(area / h)))
            pad = max(1, thick // 3)
            extra = max(2, pitch // 5)
            if y < extra or y + h + extra > height:
                reject("extension_clipped", required_px=extra, available_px=min(y, height-y-h))
                continue
            if adaptive:
                end_support = geometry.continuation(track, known, rows, centers, extra, pad)
            elif known[y-extra:y, mid].all() and known[y+h:y+h+extra, mid].all():
                strip = track[:, max(0, mid - pad) : mid + pad + 1]
                end_support = min(
                    float(strip[y - extra : y].any(axis=1).mean()),
                    float(strip[y + h : y + h + extra].any(axis=1).mean()),
                )
            else:
                end_support = None
            if end_support is None:
                reject("extension_unknown", required_px=extra)
                continue
            if end_support < 0.6:
                reject("missing_extension", support=round(end_support, 4), minimum=.6)
                continue
            # On every occupied row measure both margins from the actual line edges.
            depth = max(2, min(pitch // 2, round(thick * 0.55)))
            if np.min(left) < depth or np.max(right) + depth >= width:
                reject("bank_clipped", required_px=depth,
                       available_px=int(min(left.min(), width-1-right.max())))
                continue
            sides = []
            for edge, direction in ((left, -1), (right, 1)):
                us = edge[:, None] + direction * np.arange(1, depth + 1)
                vs = rows[:, None]
                valid = (active[vs, us] == region) & ~track[vs, us]
                support = float(valid.mean())
                if support < 0.65:
                    reject("bank_support", bank="a" if direction < 0 else "b",
                           support=round(support, 4), minimum=.65)
                    break
                index = np.flatnonzero(valid[:, -1])
                if not index.size:
                    reject("bank_depth", bank="a" if direction < 0 else "b", required_px=depth)
                    break
                k = int(index[len(index) // 2])
                u, v = int(us[k, -1]), int(rows[k])
                island = int(islands[v, u])
                # Keep contact evidence local even on long diffusion runs.
                x1, x2 = max(0, u - 3 * pitch), min(width, u + 3 * pitch + 1)
                y1, y2 = max(0, y - pitch), min(height, y + h + pitch)
                a = np.s_[y1:y2, x1:x2]
                vv, uu = np.where((islands[a] == island) & spots[a])
                uu += x1
                vv += y1
                side = (uu - (np.interp(vv, rows, centers) if adaptive else mid)) * direction > 0
                point = None
                if side.any():
                    uu, vv = uu[side], vv[side]
                    k = int(np.argmin((uu - u) ** 2 + (vv - v) ** 2))
                    point = xy(uu[k] + 0.5, vv[k] + 0.5)
                usable = valid & ~spots[vs, us]
                sample = image[vs, us][usable]
                sides.append(
                    dict(
                        poly_median=round(float(np.median(sample)), 3) if sample.size else None,
                        field_median=round(float(np.median(od_field[vs, us][valid])), 3),
                        point=xy(u + 0.5, v + 0.5),
                        support=round(support, 3),
                        contact=point,
                        island=island,
                    )
                )
            if len(sides) != 2:
                continue
            bank = sides[0].pop("island")
            if bank == sides[1].pop("island"):
                reject("banks_joined", island=bank)
                continue
            if len(candidates) >= LIMIT:
                raise ValueError("Too many gates. Choose a smaller ROI.")
            xx, yy = map(int, xy(x, y))
            bw, bh = (h, w) if axis else (w, h)
            center = xy(x + float(xs.mean()) + 0.5, y + float(ys.mean()) + 0.5)
            nearby = sum(int(s["contact"] is not None) for s in sides)
            hits = well[y : y + h, x : x + w][piece]
            well_ids = ["W" + str(int(j)) for j in np.unique(hits) if j > 0]
            candidates.append(
                dict(
                    id="T" + str(len(candidates) + 1),
                    kind="transistor",
                    status="candidate",
                    active_id="A" + str(region),
                    well_ids=well_ids,
                    center=center,
                    box=[xx, yy, bw, bh],
                    outline=bounds(xx, yy, bw, bh),
                    axis="horizontal" if axis else "vertical",
                    centerline=[
                        xy(centers[j] + .5, rows[j] + .5)
                        for j in np.linspace(0, len(rows)-1, min(64, len(rows)), dtype=int)
                    ],
                    gate_median=round(float(np.median(image[y + ys, x + xs])), 3),
                    gate_width_px=h,
                    gate_length_px=thick,
                    area_px=area,
                    extension_support=round(end_support, 3),
                    bank_a=sides[0],
                    bank_b=sides[1],
                    contact_sides=nearby,
                    device_type="unknown",
                )
            )
            paint[y : y + h, x : x + w] |= piece
    return candidates, gate_pixels


def analyze(
    raw,
    roi,
    *,
    pitch=22,
    min_area=0,
    min_delta=2.0,
    poly_polarity="auto",
    active_polarity="auto",
    contact_polarity="bright",
    well_polarity="bright",
    poly_level=None,
    active_level=None,
    aux=None,
    adaptive=False,
):
    """Return a JSON report plus independent, full resolution display planes."""
    raw = raw.astype(np.float32)
    aux = aux or {}
    audit = geometry.Audit(raw.shape, roi, LIMIT)
    possible = (
        spots(raw, pitch)
        if not np.all((raw == raw.min()) | (raw == raw.max()))
        else np.zeros(raw.shape, bool)
    )
    tracks, poly_info, clean = lines(
        raw, possible, pitch, poly_polarity, poly_level, min_delta, adaptive
    )
    poly = tracks[0] | tracks[1]
    warnings = []
    coverage = {key: round(float(v.mean()), 4) for key, (_, v) in aux.items()}
    for key, cov in coverage.items():
        if cov < 1:
            warnings.append(f"Partial {key} coverage. Uncovered pixels are unknown.")
    if "active" in aux:
        field, valid = aux["active"]
        mask, od_info = split(field, valid, active_polarity, active_level)
        method = "registered Active"
    else:
        mask, od_info, field, valid = infer_od(
            clean,
            poly | possible,
            pitch,
            active_polarity,
            active_level,
            min_delta,
            poly_info["polarity"],
            adaptive,
        )
        method = "inferred from Poly"
        if od_info.get("ambiguous"):
            warnings.append(
                "Two similar-sized modes. Used Poly polarity for OD. Compare the opposite sign."
            )
        warnings.append(
            "Gray levels can also reflect wells, illumination or preparation. OD is inferred."
        )
    od, areas = regions(mask, roi, "active", min_area or max(16, pitch * pitch),
                        max(3, pitch // 2), audit)
    merges, merged = geometry.narrow_bridges(od, areas, pitch)
    if merges:
        warnings.append("Narrow OD connections flagged. Shared areas are preserved, not split.")
    wells = np.zeros_like(od)
    well_rows = []
    well_method = "not supplied"
    if "wells" in aux:
        well_mask, _ = split(*aux["wells"], well_polarity)
        wells, well_rows = regions(well_mask, roi, "well", min_area or pitch * pitch, 3, audit)
        well_method = "registered mask"
    elif adaptive:
        # A registered OD mask carries no well information. Measure the separate
        # background in the native Poly acquisition, never on a binary OD mask.
        background, support = fill(clean, ~(poly | possible), 2 * pitch + 1)
        well_mask = geometry.broad_hints(
            background, support > .15, od, pitch, well_polarity, min_delta, split
        )
        wells, well_rows = regions(
            well_mask, roi, "well", max(min_area, 12 * pitch * pitch), 3 * pitch, audit
        )
        well_method = "broad Poly background (unconfirmed)"
        for item in well_rows:
            item["inferred"] = True
        if well_rows:
            warnings.append("Well hints reflect broad background only. Doping is unknown.")
    contacts = possible
    if "contacts" in aux:
        contacts, _ = split(*aux["contacts"], contact_polarity)
    devices, gates = crossings(
        od,
        tracks,
        contacts,
        wells,
        roi,
        pitch,
        valid if "active" in aux or adaptive else np.ones_like(valid),
        raw,
        field,
        audit=audit,
        adaptive=adaptive,
    )
    if not areas:
        warnings.append("No OD region passed the filters.")
    if not devices:
        warnings.append("No two-bank through-crossing passed the filters.")
    if any(a["clipped"] for a in areas):
        warnings.append("Some OD outlines meet the crop edge. Recheck with a wider field.")
    if audit.total > len(audit.rows):
        warnings.append(f"Only the first {LIMIT} rejected objects are listed. Counts and mask include all.")
    report = dict(
        algorithm=VERSION,
        roi=roi,
        active_method=method,
        adaptive=adaptive,
        well_method=well_method,
        merged_regions=merges,
        rejections=audit.rows,
        rejection_counts=dict(audit.counts),
        rejection_total=audit.total,
        rejections_truncated=audit.total > len(audit.rows),
        active_threshold=od_info,
        poly_detection=poly_info,
        coverage=coverage,
        contact_source="registered mask" if "contacts" in aux else "possible compact spots",
        counts=dict(active=len(areas), transistors=len(devices), wells=len(well_rows)),
        warnings=warnings,
        candidates=devices + areas + well_rows,
    )
    gray = byte(raw, ~possible) if (~possible).any() else np.zeros(raw.shape, np.uint8)
    data = dict(
        gray=gray,
        field=byte(field, valid),
        field_native=field.astype(np.float32),
        valid=valid,
        active=od > 0,
        poly=poly,
        transistors=gates,
        contacts=contacts,
        wells=wells > 0,
        merged=merged,
        rejected=audit.mask,
    )
    return report, data


def overlay(data, visible=None, base="gray"):
    rgb = np.repeat(data[base][:, :, None], 3, axis=2)
    for name in ("wells", "active", "poly", "contacts", "transistors", "merged", "rejected"):
        if name not in data or (visible is None and name in ("merged", "rejected")):
            continue
        if visible is not None and name not in visible:
            continue
        m = data[name]
        if not m.any():
            continue
        color = np.array(COLORS[name])
        alpha = 0.22 if name == "wells" else 0.4 if name == "active" else 0.64
        rgb[m] = rgb[m] * (1 - alpha) + color * alpha
        edges = m & ~morph(m, cv2.MORPH_ERODE, 3, 3)
        rgb[edges if name != "transistors" else m] = color
    return rgb
