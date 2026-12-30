"""Optical diagnostics and local contrast helpers for registered image windows.

All coordinates use pixel edges on the reference layer. Shape hints do not
establish material type, doping or electrical continuity.
"""
from collections import Counter

import cv2
import numpy as np


class Audit:
    """Bound JSON size for granular noise but count and paint every rejection."""

    def __init__(self, shape, roi, limit):
        self.offset = roi[:2]
        self.limit = limit
        self.counts = Counter()
        self.rows = []
        self.mask = np.zeros(shape, bool)
        self.total = 0

    def reject(self, kind, axis, labels, index, box, reason, **metrics):
        x, y, w, h = box
        target = self.mask.T if axis == "horizontal" else self.mask
        target[y:y+h, x:x+w] |= labels[y:y+h, x:x+w] == index
        self.counts[reason] += 1
        self.total += 1
        if len(self.rows) >= self.limit:
            return
        if axis == "horizontal":
            x, y, w, h = y, x, h, w
        self.rows.append(dict(
            id=f"R{self.total}", kind=kind, axis=axis, reason=reason,
            box=[x + self.offset[0], y + self.offset[1], w, h], metrics=metrics,
        ))


def local_floor(contrast, pitch, floor, delta, noise):
    """Estimate a local ridge cutoff without letting isolated peaks dominate."""
    # The pitch-scale dilation extends a sparse positive quantile across its
    # neighbourhood. It influences a threshold only, never the measured pixels.
    k = (2 * pitch + 1,) * 2
    peak = cv2.dilate(contrast, cv2.getStructuringElement(cv2.MORPH_RECT, k))
    local = cv2.blur(peak, k)
    return np.clip(local * 0.35, max(delta, noise), max(floor, delta, noise))


def detrend(field, valid):
    """Remove a constant illumination slope; leave edge steps out of the median."""
    result = field.astype(np.float32, copy=True)
    slopes = []
    for axis in (0, 1):
        a = field.T if axis else field
        v = valid.T if axis else valid
        d = np.diff(a, axis=1)[v[:, :-1] & v[:, 1:]]
        slope = float(np.median(d)) if d.size else 0.0
        ramp = np.arange(a.shape[1], dtype=np.float32) - (a.shape[1] - 1) / 2
        out = result.T if axis else result
        out -= slope * ramp
        slopes.append(round(slope, 6))
    return result, slopes


def adaptive_od(field, valid, pitch, polarity, delta, poly_sign, split):
    """Interpolate local robust mid-levels of a native, slope-corrected field."""
    a, slopes = detrend(field, valid)
    default, info = split(a, valid, polarity)
    if polarity == "auto" and default.sum() > .35 * valid.sum():
        default, info = split(a, valid, poly_sign)
        info["ambiguous"] = True
    info.update(method="local OD", slope_xy=slopes)
    if info["level"] is None or info["contrast"] < delta:
        return np.zeros_like(valid), info
    step = max(16, 2 * pitch)
    height, width = field.shape
    rows = (height + step - 1) // step
    cols = (width + step - 1) // step
    levels = np.full((rows, cols), info["level"], dtype=np.float32)
    # A homogeneous patch has no local threshold. Keep the global level there.
    for i, j in np.ndindex(levels.shape):
        x, y = round((j + .5) * width / cols), round((i + .5) * height / rows)
        span = np.s_[max(0, y-2*step):y+2*step, max(0, x-2*step):x+2*step]
        values = a[span][valid[span]]
        if values.size < 16:
            continue
        low, high = np.percentile(values, [7, 93])
        if high - low >= max(delta, .4 * info["contrast"]):
            levels[i, j] = (low + high) / 2
    cutoff = cv2.resize(levels, (width, height), interpolation=cv2.INTER_LINEAR)
    info.update(local_range=[round(float(levels.min()), 4), round(float(levels.max()), 4)],
                grid=[cols, rows])
    pick = a >= cutoff if info["polarity"] == "bright" else a <= cutoff
    return pick & valid, info


def broad_hints(field, valid, od, pitch, polarity, delta, split):
    """Look for a separate, broad contrast on the background outside OD."""
    usable = valid & (od == 0)
    if usable.sum() < max(12 * pitch * pitch, 0.20 * usable.size):
        return np.zeros_like(valid)
    a, _ = detrend(field, usable)
    k = (4 * pitch + 1,) * 2
    support = cv2.blur(usable.astype(np.float32), k)
    base = cv2.blur(np.where(usable, a, 0.0), k) / np.maximum(support, 1.e-6)
    mask, info = split(base, (support >= .40) & valid, polarity)
    if info["contrast"] < 2 * delta or mask.sum() > .80 * mask.size:
        return np.zeros_like(valid)
    # Discard thin halos and avoid claiming continuity through missing pixels.
    size = 3 * pitch | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel).astype(bool) & valid


def narrow_bridges(od, areas, pitch):
    """Test erosion for two large cores. Original mask stays unmodified."""
    flagged = np.zeros(len(areas) + 1, bool)
    if not areas:
        return [], flagged[od]
    size = 2 * max(1, pitch // 3) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    cores = cv2.erode((od > 0).astype(np.uint8), kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cores, connectivity=8)
    # A connected eroded component belongs to exactly one original ID.
    parent = np.zeros(n, np.int32)
    np.maximum.at(parent, labels.ravel(), od.ravel())
    parent[0] = 0
    large = stats[:, cv2.CC_STAT_AREA] >= max(6, pitch * pitch // 2)
    counts = np.bincount(parent[large], minlength=len(flagged))
    flagged[1:] = counts[1:] >= 2
    hints = []
    for i in np.flatnonzero(flagged):
        area = areas[i-1]
        area["possible_merge"] = True
        hints.append(dict(id=area["id"], box=area["box"], reason="narrow_bridge",
                          parts=int(counts[i]), erosion_px=size//2))
    return hints, flagged[od]


def continuation(track, known, rows, centers, extra, pad):
    """Check both tips using the local tangent of the measured centerline."""
    values = []
    height, width = track.shape
    n = min(len(rows)-1, max(extra, 3))
    for j, sign in ((0, -1), (-1, 1)):
        slope = (centers[j] - centers[j - sign*n]) / n
        y = rows[j] + sign * np.arange(1, extra+1)
        x = np.rint(centers[j] + slope * np.arange(1, extra+1)).astype(int)
        if x.min() < 0 or x.max() >= width or y.min() < 0 or y.max() >= height:
            return None
        if not known[y, x].all():
            return None
        u = np.clip(x[:, None] + np.arange(-pad, pad+1), 0, width-1)
        values.append(float(track[y[:, None], u].any(axis=1).mean()))
    return min(values)

