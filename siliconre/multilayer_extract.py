"""Native conductor islands and registered contact evidence for one bounded region."""

from collections import defaultdict
import math
import cv2
import numpy as np
from active_detection import split
from image_preview import image_size
from intensity import read_native_roi
from precision_geometry import point, sample
from precision_match import normalized, spots


def transform(frame, x, y, reverse=False):
    """Row bands bound the temporary working set of the non-linear inverse."""
    u = np.empty((len(y), len(x)))
    v = np.empty_like(u)
    for i in range(0, len(y), 64):
        rows = slice(i, i + 64)
        u[rows], v[rows] = sample(frame, x[None, :], y[rows, None], reverse)
    return u, v


def native_window(path, frame, roi):
    """Segment original pixels first. Only the resulting integer labels are resampled."""
    x, y, w, h = roi
    sw, sh = image_size(path)
    sx, sy = transform(frame, x + np.arange(w) + 0.5, y + np.arange(h) + 0.5)
    valid = (sx >= 0) & (sx < sw) & (sy >= 0) & (sy < sh)
    if not valid.any():
        raise ValueError(f"No common coverage in {path.name}")
    left = max(0, math.floor(sx.min()) - 2)
    top = max(0, math.floor(sy.min()) - 2)
    right = min(sw, math.ceil(sx.max()) + 2)
    bottom = min(sh, math.ceil(sy.max()) + 2)
    rect = [left, top, right - left, bottom - top]
    if rect[2] * rect[3] > 4_194_304:
        raise ValueError("Source window exceeds 4 MP. Reduce the reference crop.")
    a, info = read_native_roi(path, rect, max_pixels=4194304)
    rx, ry = transform(frame, left + np.arange(rect[2]) + 0.5, top + np.arange(rect[3]) + 0.5, True)
    inside = (rx >= x) & (rx < x + w) & (ry >= y) & (ry < y + h)
    if not inside.any():
        raise ValueError(f"No native pixels in the projected area of {path.name}")
    rows = np.clip(np.floor(sy - top).astype(np.int32), 0, rect[3] - 1)
    cols = np.clip(np.floor(sx - left).astype(np.int32), 0, rect[2] - 1)
    valid &= inside[rows, cols]

    def project(values):
        return np.where(valid, values[rows, cols], 0)

    return a, inside, rect, project, valid, info["bits"]


def islands(mask, inside, rect, frame, name, prefix, material, min_area):
    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        np.uint8(mask & inside), connectivity=4
    )
    keep = np.flatnonzero(stats[1:, 4] >= min_area) + 1
    if len(keep) > 8192:
        raise ValueError(
            f"Too many components in {name}. Increase minimum area or reduce the region."
        )
    lut = np.zeros(count, np.uint16)
    lut[keep] = np.arange(1, len(keep) + 1)
    labels = lut[labels]
    interior = cv2.erode(
        np.uint8(inside), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    clipped = set(np.unique(labels[interior == 0]))
    # Use an actual pixel, even for hollow or L-shaped traces.
    flat = labels.ravel()
    ids, first = np.unique(flat, return_index=True)
    offsets = dict(zip(ids, first))
    nodes = {}
    for n, idx in enumerate(keep, 1):
        cx, cy = np.rint(centers[idx]).astype(int)
        if labels[cy, cx] != n:
            cy, cx = divmod(int(offsets[n]), labels.shape[1])
        left, top, w, h, area = map(int, stats[idx])
        native = [float(rect[0] + cx + 0.5), float(rect[1] + cy + 0.5)]
        nodes[f"{prefix}.{n}"] = dict(
            layer=name,
            kind=material,
            label=n,
            source_box=[left + rect[0], top + rect[1], w, h],
            area_px=area,
            source_xy=native,
            xy=point(frame, native, True).tolist(),
            border=n in clipped,
        )
    return labels, nodes


def image_spots(raw, inside, rect, frame, polarity, labels):
    """Look for compact peaks inside a track, including larger contact studs."""
    # Preserve small peaks even if they occupy far less than one percentile.
    lo, hi = raw[inside].min(), raw[inside].max()
    a = (raw.astype(np.float32) - lo) / max(1.0, float(hi) - float(lo))
    a = a if polarity == "bright" else 1 - a
    a[~inside] = 0
    if a[inside].std() < 0.002:
        return []
    found = {}
    for factor in (1, 2):
        size = (a.shape[1] // factor, a.shape[0] // factor)
        if min(size) < 24:
            continue
        data = a if factor == 1 else cv2.resize(a, size, interpolation=cv2.INTER_AREA)
        mask = (
            inside
            if factor == 1
            else cv2.resize(np.uint8(inside), size, interpolation=cv2.INTER_NEAREST) > 0
        )
        for y in range(0, len(data), 224):
            for x in range(0, data.shape[1], 224):
                left, top = max(0, x - 16), max(0, y - 16)
                sl = np.s_[top : y + 240, left : x + 240]
                for u, v, _, peak, sign in spots(data[sl], mask[sl]):
                    if sign < 0:
                        continue
                    u, v = u + left, v + top
                    if not (x <= u < x + 224 and y <= v < y + 224):
                        continue
                    # A uniform-width crossing with no brighter inner spot is
                    # weak support. Do not equate any intersection to a via.
                    ox, oy = u * a.shape[1] / size[0], v * a.shape[0] / size[1]
                    cx, cy = int(ox), int(oy)
                    idx = labels[cy, cx]
                    if not idx:
                        continue
                    rad = factor * 13
                    sl = np.s_[max(0, cy - rad) : cy + rad + 1, max(0, cx - rad) : cx + rad + 1]
                    wire = a[sl][labels[sl] == idx]
                    if len(wire) < 12 or peak - float(np.percentile(wire, 25)) < 0.10:
                        continue
                    native = [float(ox + rect[0]), float(oy + rect[1])]
                    xy = point(frame, native, True).tolist()
                    key = tuple(int(c // 5) for c in xy)
                    found.setdefault(
                        key, dict(xy=xy, source_xy=native, kind="spot", peak=float(peak))
                    )
    return list(found.values())


def mask_centers(mask, inside, rect, frame, kind):
    count, _, stats, centers = cv2.connectedComponentsWithStats(
        np.uint8(mask & inside), connectivity=4
    )
    out = []
    for j in range(1, count):
        x, y, w, h, area = map(int, stats[j])
        if max(w, h) > 96 or max(w, h) > 3 * min(w, h) or area < 0.30 * w * h:
            continue
        u, v = (centers[j] + 0.5).tolist()
        native = [u + rect[0], v + rect[1]]
        clipped = (
            x == 0
            or y == 0
            or x + w == mask.shape[1]
            or y + h == mask.shape[0]
            or not inside[y : y + h, x : x + w].all()
        )
        xy = point(frame, native, True)
        # A mask can be sampled at a different resolution than the reference.
        radius = max(
            math.dist(xy, point(frame, [native[0] + dx, native[1] + dy], True))
            for dx, dy in ((w / 2, 0), (0, h / 2))
        )
        out.append(
            dict(
                kind=kind,
                xy=xy.tolist(),
                source_xy=native,
                clipped=bool(clipped),
                radius=radius,
            )
        )
        if len(out) > 4096:
            raise ValueError("Too many via mask components. Use a smaller region.")
    return out


def measure(path, frame, opts, i, active=None):
    layer = opts["layers"][i]
    a, inside, rect, project, valid, bits = native_window(path, frame, opts["roi"])
    prefix = f"L{i + 1}"
    if active is not None:
        report, maps, reviews = active
        # The Active job uses the native reference raster, excluding rejected devices.
        rect = opts["roi"]
        a = project(a)
        inside = valid
        project = lambda values: values
        mask = maps["poly"].astype(bool)
        threshold = dict(polarity="active scan", level=None)
    else:
        level = opts["levels"][i]
        if level is not None and level > 2**bits - 1:
            raise ValueError(f"{layer} threshold exceeds native {bits}-bit range")
        mask, threshold = split(a, inside, opts["polarities"][i], level)
    labels, nodes = islands(
        mask,
        inside,
        rect,
        frame,
        layer,
        prefix,
        "poly" if active else "conductor",
        opts["min_area"],
    )
    raster = dict(
        labels=project(labels), gray=np.uint8(project(normalized(a, inside)) * 255), valid=valid
    )
    features = []
    devices = []
    warnings = []
    if active is not None:
        excluded = {k for k, r in reviews.items() if r["status"] == "rejected"}
        active_mask = maps["active"].copy()
        if excluded:
            _, ids, stats, _ = cv2.connectedComponentsWithStats(
                np.uint8(active_mask), connectivity=8
            )
            for c in report["candidates"]:
                if c["kind"] == "active" and c["id"] in excluded:
                    x, y, w, h = c["box"]
                    row = [x - rect[0], y - rect[1], w, h, c["area_px"]]
                    for idx in np.flatnonzero((stats == row).all(axis=1)):
                        active_mask[ids == idx] = False
        od = active_mask & ~maps["poly"]
        diffusion, extra = islands(
            od, inside, rect, frame, layer, "D", "diffusion", opts["min_area"]
        )
        nodes.update(extra)
        raster["diffusion"] = diffusion
        registered = report["contact_source"] == "registered mask"
        if registered or opts["auto_spots"]:
            features = mask_centers(
                maps["contacts"],
                inside,
                rect,
                frame,
                "contact_mask" if registered else "active_contact",
            )
        for c in report["candidates"]:
            if c["kind"] != "transistor" or c["id"] in excluded or c["active_id"] in excluded:
                continue
            x, y, w, h = c["box"]
            x -= rect[0]
            y -= rect[1]
            yy, xx = np.where(
                maps["transistors"][y : y + h, x : x + w] & mask[y : y + h, x : x + w]
            )
            gate = c["center"]
            if len(xx):
                k = np.argmin(
                    (xx + x + rect[0] + 0.5 - gate[0]) ** 2
                    + (yy + y + rect[1] + 0.5 - gate[1]) ** 2
                )
                gate = [float(rect[0] + x + xx[k] + 0.5), float(rect[1] + y + yy[k] + 0.5)]
            pins = dict(G=gate, A=c["bank_a"]["point"], B=c["bank_b"]["point"])
            terminals = {}
            for pin, xy in pins.items():
                col, row = int(xy[0] - rect[0]), int(xy[1] - rect[1])
                arr = labels if pin == "G" else diffusion
                index = (
                    int(arr[row, col]) if 0 <= col < arr.shape[1] and 0 <= row < arr.shape[0] else 0
                )
                terminals[pin] = dict(
                    xy=xy, component=f"{prefix if pin == 'G' else 'D'}.{index}" if index else None
                )
            devices.append(
                dict(
                    id=c["id"],
                    active_id=c["active_id"],
                    box=c["box"],
                    terminals=terminals,
                    type="unknown",
                    review=reviews.get(c["id"]),
                )
            )
        warnings += report["warnings"]
    elif opts["auto_spots"]:
        features = image_spots(a, inside, rect, frame, threshold["polarity"], labels)
    if not nodes:
        warnings.append("No conducting material found on " + layer)
    if valid.mean() < 0.999:
        warnings.append(f"{layer} covers {valid.mean():.1%} of the reference crop")
    if len(nodes) > 8192:
        raise ValueError("Too many islands. Reduce the region.")
    return dict(
        layer=layer,
        bits=bits,
        threshold=threshold,
        coverage=float(valid.mean()),
        components=len(nodes),
        nodes=nodes,
        features=features,
        devices=devices,
        warnings=warnings,
    ), raster


def via_mask(path, frame, roi):
    raw, inside, rect, _, _, _ = native_window(path, frame, roi)
    mask, _ = split(raw, inside, "bright")
    return mask_centers(mask, inside, rect, frame, "via_mask")


def contains(roi, p):
    x, y, w, h = roi
    return x <= p[0] < x + w and y <= p[1] < y + h


class Neighbors:
    def __init__(self, items, step):
        self.items = items
        self.step = step
        self.bins = defaultdict(list)
        for index, p in enumerate(items):
            self.bins[self.cell(p["xy"])].append(index)

    def cell(self, xy):
        return tuple(math.floor(v / self.step) for v in xy)

    def near(self, xy):
        i, j = self.cell(xy)
        return sorted(
            (d, k)
            for a in range(i - 1, i + 2)
            for b in range(j - 1, j + 2)
            for k in self.bins.get((a, b), ())
            if (d := math.dist(self.items[k]["xy"], xy)) <= self.step
        )


def evidence(opts, index, frames, left, right, mask, records):
    """Match only adjacent layers. A visual overlap alone never creates an edge."""
    layers = opts["layers"][index : index + 2]
    tol = opts["tolerance"]
    roi = opts["roi"]
    rejected = []
    measured = []
    seen_vias = {}

    def mapped(name, xy):
        return point(frames[name], xy, True).tolist()

    for rec in records["contacts"]:
        ends = {g["layer"]: g["points"][0] for g in rec["geometry"]}
        if set(ends) != set(layers):
            continue
        a, b = [mapped(n, ends[n]) for n in layers]
        if not (contains(roi, a) or contains(roi, b)):
            continue
        if rec["status"] == "rejected":
            rejected.extend([dict(xy=a), dict(xy=b)])
        else:
            measured.append(
                dict(
                    kind="contact_record",
                    a=a,
                    b=b,
                    source_id=rec["id"],
                    strong=rec["status"] == "confirmed",
                )
            )
    sides = [[], []]
    for ident, n, x, y, r, status in records["vias"]:
        if n not in layers:
            continue
        xy = mapped(n, [x, y])
        if not contains(roi, xy):
            continue
        if status == "rejected":
            rejected.append(dict(xy=xy))
        else:
            pt = dict(xy=xy, kind="via", via=ident, accepted=status == "accepted", radius=r)
            sides[layers.index(n)].append(pt)
            seen_vias[ident] = (n, pt)
    for a, b in records["links"]:
        if a not in seen_vias or b not in seen_vias:
            continue
        n, u = seen_vias[a]
        m, v = seen_vias[b]
        if n == m or not (u["accepted"] and v["accepted"]):
            continue
        if n != layers[0]:
            u, v = v, u
        measured.append(
            dict(
                kind="accepted_pair",
                a=u["xy"],
                b=v["xy"],
                strong=True,
                via_ids=[u["via"], v["via"]],
            )
        )
    if mask is not None:
        for record in mask:
            measured.append(
                dict(
                    kind="via_mask",
                    a=record["xy"],
                    b=record["xy"],
                    strong=True,
                    clipped=record["clipped"],
                    radius=record["radius"],
                    mask_xy=record["source_xy"],
                )
            )
    else:
        for side, source in zip(sides, [left, right]):
            known = Neighbors(side, tol)
            for feature in source["features"]:
                if feature["kind"] == "contact_mask" or not known.near(feature["xy"]):
                    side.append(feature)
        maps = [Neighbors(side, tol) for side in sides]
        matches = [[maps[1 - k].near(p["xy"]) for p in sides[k]] for k in (0, 1)]
        used = set()
        for i, u in enumerate(sides[0]):
            if u["kind"] == "contact_mask":
                measured.append(
                    dict(
                        kind=u["kind"],
                        a=u["xy"],
                        b=u["xy"],
                        strong=True,
                        radius=u["radius"],
                        clipped=u["clipped"],
                    )
                )
                continue
            near = matches[0][i]
            if near and matches[1][near[0][1]][0][1] == i:
                _, j = near[0]
                v = sides[1][j]
                unique = len(near) == len(matches[1][j]) == 1
                used.add(j)
                strong = unique and all(p.get("accepted", True) for p in (u, v))
                measured.append(
                    dict(
                        kind="paired_peaks" if "via" not in (u["kind"], v["kind"]) else "via_pair",
                        a=u["xy"],
                        b=v["xy"],
                        strong=strong,
                        competing=not unique,
                        clipped=u.get("clipped", False),
                        via_ids=[p["via"] for p in (u, v) if "via" in p],
                    )
                )
            elif u["kind"] in ("active_contact", "via"):
                measured.append(
                    dict(
                        kind="single",
                        a=u["xy"],
                        b=u["xy"],
                        strong=False,
                        via_ids=[u["via"]] if "via" in u else [],
                    )
                )
        for j, v in enumerate(sides[1]):
            if j not in used and v["kind"] == "via":
                measured.append(
                    dict(kind="single", a=v["xy"], b=v["xy"], strong=False, via_ids=[v["via"]])
                )
    # Prefer independently located masks and confirmed records over inferred peaks.
    # Sort stably so that site IDs remain reproducible for identical inputs.
    priority = {
        "accepted_pair": 0,
        "via_mask": 1,
        "contact_mask": 1,
        "contact_record": 2,
        "single": 4,
    }
    measured.sort(
        key=lambda e: (
            0 if e["kind"] == "contact_record" and e["strong"] else priority.get(e["kind"], 3)
        )
    )
    return measured, Neighbors(rejected, tol)


def support(data, index, xy, roi, radius):
    x, y, w, h = roi
    if not contains(roi, xy):
        return None, "outside"
    col, row = int(xy[0] - x), int(xy[1] - y)
    if not data["valid"][row, col]:
        return None, "missing coverage"
    r = min(12, max(1, math.ceil(radius)))
    cut = np.s_[max(0, row - r) : row + r + 1, max(0, col - r) : col + r + 1]
    near = set()
    centers = []
    for field, prefix in (("labels", f"L{index + 1}"), ("diffusion", "D")):
        if field not in data:
            continue
        arr = data[field]
        if arr[row, col]:
            centers.append(f"{prefix}.{arr[row, col]}")
        near.update(f"{prefix}.{k}" for k in np.unique(arr[cut]) if k)
    if len(centers) != 1:
        return None, "no unique landing"
    if len(near) > 1:
        return centers[0], "multiple conductors"
    if not data["valid"][cut].all() or min(col, row, w - col - 1, h - row - 1) < r:
        return centers[0], "clipped"
    return centers[0], ""


def links(opts, index, frames, left, right, mask, records):
    li, la = left
    ri, ra = right
    layers = opts["layers"][index : index + 2]
    roi = opts["roi"]
    tol = opts["tolerance"]
    measured, blocked = evidence(opts, index, frames, li, ri, mask, records)
    results = []
    taken = defaultdict(list)
    for obs in measured:
        a, b = obs["a"], obs["b"]
        center = [(u + v) / 2 for u, v in zip(a, b)]
        if not contains(roi, center):
            continue
        i, j = [math.floor(v / tol) for v in center]
        if any(
            # Matching tolerance is not the minimum spacing between two real vias.
            math.dist(q, center) <= (min(0.5, tol) if kind == obs["kind"] else tol)
            for x in range(i - 1, i + 2)
            for y in range(j - 1, j + 2)
            for q, kind in taken[x, y]
        ):
            continue
        taken[i, j].append((center, obs["kind"]))
        radius = obs.get("radius", min(3.0, tol))
        u, wa = support(la, index, a, roi, radius)
        v, wb = support(ra, index + 1, b, roi, radius)
        d = math.dist(a, b)
        reasons = sorted(set(w for w in (wa, wb) if w))
        if obs.get("clipped"):
            reasons.append("clipped mask")
        if obs.get("competing"):
            reasons.append("competing matches")
        if d > tol:
            reasons.append("outside tolerance")
        if not obs["strong"]:
            reasons.append("unconfirmed contact")
        veto = bool(blocked.near(a) or blocked.near(b))
        if veto:
            reasons.append("rejected in project")
        state = (
            "blocked" if veto or not u or not v or d > tol else "open" if reasons else "proposed"
        )
        native = [point(frames[n], p).tolist() for n, p in zip(layers, (a, b))]
        results.append(
            dict(
                id=f"V{index + 1}.{len(results) + 1}",
                pair=layers,
                ends=[u, v],
                xy=center,
                source_xy=native,
                separation_px=d,
                issues=reasons,
                evidence=obs,
                initial=state,
            )
        )
        if len(results) > 4096:
            raise ValueError("Too many contacts. Reduce ROI or use a via mask.")
    return results
