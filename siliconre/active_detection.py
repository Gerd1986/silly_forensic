"""Non-destructive OD / Poly image hypotheses, in native grayscale units.

Only axis-aligned crossings with two supported diffusion banks are proposed.
The sign of a contrast does not determine doping or source/drain assignment.
"""

import cv2
import numpy as np

from family_scan import byte

VERSION = "od-1.18"
COLORS = dict(
    active=(27, 210, 151),
    poly=(82, 169, 255),
    contacts=(255, 200, 74),
    wells=(184, 139, 255),
    transistors=(255, 87, 105),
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


def lines(raw, skip, pitch, polarity, level, delta):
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
    for axis, v in enumerate(contrasts):
        m = v >= floor
        if axis:
            m = m.T
        m = morph(m, cv2.MORPH_CLOSE, max(1, pitch // 5), max(1, pitch // 2))
        m = morph(m, cv2.MORPH_OPEN, 1, max(3, round(1.2 * pitch)))
        masks.append(m.T.copy() if axis else m)
    return (
        masks,
        dict(
            method="paired flanks",
            polarity=polarity,
            contrast_floor=round(floor, 4),
            noise=round(noise, 4),
        ),
        clean,
    )


def infer_od(clean, excluded, pitch, polarity, level, delta, poly_sign):
    # Ignore line and spot amplitudes, then reconstruct the broader field across gaps.
    good = ~morph(excluded, cv2.MORPH_DILATE, pitch // 3, pitch // 3)
    broad, support = fill(clean, good, 2 * pitch + 1)
    fine, weight = fill(clean, good, round(0.7 * pitch))
    field = np.where(weight > 0.35, fine, broad)
    field = cv2.GaussianBlur(field, (0, 0), max(0.7, pitch * 0.14))
    valid = support > 0.05
    # A missing OD layer often has weak contrast over a large part of a cell.
    # Choose the minority mode by default; the operator can explicitly invert it.
    mask, info = split(field, valid, polarity, level)
    if polarity == "auto" and mask.sum() > 0.35 * valid.sum():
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


def regions(mask, roi, kind, minimum, span):
    x0, y0, width, height = roi
    n, labels, stats, centers = components(mask)
    keep = np.zeros(n, np.int32)
    objects = []
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        if area < minimum or min(w, h) < span:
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


def crossings(od, lines, contacts, wells, roi, pitch, coverage, raw, field):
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
            if h < max(4, pitch // 2, 1.25 * w) or w > 2 * pitch or area < max(4, w * h * 0.38):
                continue
            piece = labels[y : y + h, x : x + w] == i
            if spots[y : y + h, x : x + w][piece].mean() > 0.35:
                continue
            ys, xs = np.where(piece)
            mid = int(np.median(xs)) + x
            region = int(active[y + ys[0], x + xs[0]])
            thick = max(1, int(round(area / h)))
            pad = max(1, thick // 3)
            extra = max(2, pitch // 5)
            if y < extra or y + h + extra > height:
                continue
            if not (known[y - extra : y, mid].all() and known[y + h : y + h + extra, mid].all()):
                continue
            strip = track[:, max(0, mid - pad) : mid + pad + 1]
            end_support = min(
                float(strip[y - extra : y].any(axis=1).mean()),
                float(strip[y + h : y + h + extra].any(axis=1).mean()),
            )
            if end_support < 0.6:
                continue
            # On every occupied row measure both margins from the actual line edges.
            rows = np.flatnonzero(piece.any(axis=1))
            left = x + piece[rows].argmax(axis=1)
            right = x + w - 1 - piece[rows, ::-1].argmax(axis=1)
            rows = rows + y
            depth = max(2, min(pitch // 2, round(thick * 0.55)))
            if np.min(left) < depth or np.max(right) + depth >= width:
                continue
            sides = []
            for edge, direction in ((left, -1), (right, 1)):
                us = edge[:, None] + direction * np.arange(1, depth + 1)
                vs = rows[:, None]
                valid = (active[vs, us] == region) & ~track[vs, us]
                support = float(valid.mean())
                if support < 0.65:
                    break
                index = np.flatnonzero(valid[:, -1])
                if not index.size:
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
                side = (uu - mid) * direction > 0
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
            separated = sides[0].pop("island") != sides[1].pop("island")
            if not separated:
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
):
    """Return a JSON report plus independent, full resolution display planes."""
    raw = raw.astype(np.float32)
    aux = aux or {}
    possible = (
        spots(raw, pitch)
        if not np.all((raw == raw.min()) | (raw == raw.max()))
        else np.zeros(raw.shape, bool)
    )
    tracks, poly_info, clean = lines(raw, possible, pitch, poly_polarity, poly_level, min_delta)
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
        )
        method = "inferred from Poly"
        if od_info.get("ambiguous"):
            warnings.append(
                "Two similar-sized modes. Used Poly polarity for OD. Compare the opposite sign."
            )
        warnings.append(
            "Gray levels can also reflect wells, illumination or preparation. OD is inferred."
        )
    od, areas = regions(mask, roi, "active", min_area or max(16, pitch * pitch), max(3, pitch // 2))
    wells = np.zeros_like(od)
    well_rows = []
    if "wells" in aux:
        well_mask, _ = split(*aux["wells"], well_polarity)
        wells, well_rows = regions(well_mask, roi, "well", min_area or pitch * pitch, 3)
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
        valid if "active" in aux else np.ones_like(valid),
        raw,
        field,
    )
    if not areas:
        warnings.append("No OD region passed the filters.")
    if not devices:
        warnings.append("No two-bank through-crossing passed the filters.")
    if any(a["clipped"] for a in areas):
        warnings.append("Some OD outlines meet the crop edge. Recheck with a wider field.")
    report = dict(
        algorithm=VERSION,
        roi=roi,
        active_method=method,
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
    )
    return report, data


def overlay(data, visible=None, base="gray"):
    rgb = np.repeat(data[base][:, :, None], 3, axis=2)
    for name in ("wells", "active", "poly", "contacts", "transistors"):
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
