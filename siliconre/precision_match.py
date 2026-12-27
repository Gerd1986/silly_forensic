"""Bounded multiscale registration and candidate control points."""

from itertools import combinations
import cv2
import numpy as np
from image_regions import render_region
from precision_geometry import affine


def normalized(raw, valid):
    if not valid.any():
        return np.zeros_like(raw)
    lo, hi = np.percentile(raw[valid], (0.25, 99.75))
    if hi <= lo:
        lo, hi = raw[valid].min(), raw[valid].max()
    c = np.clip((raw - lo) / max(float(hi - lo), 1e-6), 0, 1).astype(np.float32)
    c[~valid] = np.median(c[valid])
    return c


def band(a):
    return cv2.GaussianBlur(a, (0, 0), 1.2) - cv2.GaussianBlur(a, (0, 0), 5.0)


def overview(path, size, matrix):
    a, valid, _ = render_region(path, [0, 0, *size], 1024, matrix, native=True)
    b = band(normalized(a, valid))
    image = np.uint8(np.clip(b * 340 + 128, 0, 255))
    k, d = cv2.SIFT_create(nfeatures=2000).detectAndCompute(image, np.uint8(valid))
    return b, valid, k, d


def correlation(a, b, mask):
    if mask.sum() < 100:
        return 0.0
    x, y = a[mask], b[mask]
    x = x - x.mean()
    y = y - y.mean()
    return float(abs((x * y).sum()) / max(float(np.sqrt((x * x).sum() * (y * y).sum())), 1.0e-9))


def coarse_pair(left, right):
    a, va, ka, da = left
    b, vb, kb, db = right
    h, w = a.shape
    best, score = np.eye(3), 0.0
    if min(h, w) < 24 or min(a.std(), b.std()) < 1.0e-5:
        return best, score
    candidates = [best]
    window = cv2.createHanningWindow((w, h), cv2.CV_32F)
    for x, y in [(a, b), (abs(a), abs(b)), (a, -b)]:
        (dx, dy), response = cv2.phaseCorrelate(y.copy(), x.copy(), window)
        if response > 0.015 and abs(dx) < 0.45 * w and abs(dy) < 0.45 * h:
            candidates.append(np.array([[1.0, 0, dx], [0, 1.0, dy], [0, 0, 1.0]]))
    if da is not None and db is not None and min(len(da), len(db)) >= 8:
        good = [
            p for p, q in cv2.BFMatcher().knnMatch(db, da, k=2) if p.distance < 0.76 * q.distance
        ]
        if len(good) >= 7:
            src = np.float32([kb[p.queryIdx].pt for p in good])
            dst = np.float32([ka[p.trainIdx].pt for p in good])
            t, mask = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=2.5)
            if (
                t is not None
                and mask.sum() >= max(6, len(good) * 0.4)
                and 0.65 < np.linalg.det(t[:, :2]) < 1.6
            ):
                # OpenCV keypoints are pixel centres in index coordinates.
                t[:, 2] += 0.5 - t[:, :2] @ np.array([0.5, 0.5])
                candidates.append(np.vstack([t, [0, 0, 1]]))
    for m in candidates:
        t = m.copy()
        t[:2, 2] += t[:2, :2] @ np.array([0.5, 0.5]) - 0.5
        valid = va & (cv2.warpAffine(np.uint8(vb), t[:2], (w, h), flags=cv2.INTER_NEAREST) > 0)
        if valid.mean() < 0.24:
            continue
        moved = cv2.warpAffine(b, t[:2], (w, h))
        s = (
            max(correlation(a, moved, valid), correlation(abs(a), abs(moved), valid))
            * float(valid.mean()) ** 0.25
        )
        if s > score + (0.025 if score else 0):
            best, score = m, s
    return (best, score) if score >= 0.135 else (np.eye(3), 0.0)


def repeating(band):
    # Reject exact repeated patterns even if the second peak is outside the
    # fine search radius. A manual landmark can disambiguate a repeated array.
    h, w = band.shape
    if min(h, w) < 64:
        return False
    i, j = h // 4, w // 4
    center = band[i : h - i, j : w - j]
    if center.std() < 0.005:
        return False
    scores = cv2.matchTemplate(band, center, cv2.TM_CCOEFF_NORMED)
    scores[i - 5 : i + 6, j - 5 : j + 6] = 0
    return bool(scores.max() > 0.99)


def coarse(paths, opts):
    names = opts["layers"]
    size = opts["size"]
    initial = {n: np.asarray(opts["initial"][n]) for n in names}
    thumbs = {n: overview(paths[n], size, initial[n]) for n in names}
    h, w = thumbs[names[0]][0].shape
    scale = np.diag([size[0] / w, size[1] / h, 1.0])
    edges = []
    for i, j in combinations(names, 2):
        m, s = coarse_pair(thumbs[i], thumbs[j])
        edges.append((i, j, scale @ m @ np.linalg.inv(scale), s))
    # Maximum support tree only initializes the search windows. The final
    # adjustment uses every measured pair, including all cycle constraints.
    poses = {names[0]: np.eye(3)}
    while len(poses) < len(names):
        i, j, m, s = max(
            (e for e in edges if (e[0] in poses) != (e[1] in poses)), key=lambda e: e[3]
        )
        if j in poses:
            i, j, m = j, i, np.linalg.inv(m)
        poses[j] = poses[i] @ m if s else np.eye(3)
    return dict(
        repeated=[n for n in names if repeating(thumbs[n][0])],
        seed={n: (poses[n] @ initial[n]).tolist() for n in names},
        pairs=[dict(pair=[i, j], score=s) for i, j, m, s in edges],
    )


def spots(image, valid):
    """Subpixel centres of isolated bright or dark peaks, ignoring line ridges."""
    found = []
    smooth = cv2.GaussianBlur(image, (0, 0), 2.25)
    for sign in (1, -1):
        a = smooth if sign == 1 else 1.0 - smooth
        if a.max() < 0.55:
            continue
        maxima = (a == cv2.dilate(a, np.ones((11, 11), np.uint8))) & (a > 0.54) & valid
        # Reject the entire plateau of a uniform wire before limiting the
        # number of candidates. Its ends otherwise look like isolated spots.
        _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(maxima))
        compact = stats[:, 2:4].max(axis=1) <= 6
        peaks = np.argwhere(maxima & compact[labels])
        if not len(peaks):
            continue
        peaks = peaks[np.argsort(-a[tuple(peaks.T)])[:120]]
        for y, x in peaks:
            if min(x, y, a.shape[1] - 1 - x, a.shape[0] - 1 - y) < 10:
                continue
            region = np.s_[y - 10 : y + 11, x - 10 : x + 11]
            if not valid[region].all():
                continue
            block = a[region]
            # Require prominence in several directions to reject edges, lines
            # and noise. The first matching scale bounds centroid support.
            for r in (5, 10):
                rim = block[10 + np.rint(r * DY).astype(int), 10 + np.rint(r * DX).astype(int)]
                if (a[y, x] - rim > 0.105).sum() >= 12 and max((rim[:8] + rim[8:]) * 0.5) < a[
                    y, x
                ] - 0.065:
                    break
            else:
                continue
            v = block[10 - r : 11 + r, 10 - r : 11 + r]
            weights = np.maximum(v - max(float(np.median(rim)), float(a[y, x]) - 0.27), 0)
            m = cv2.moments(weights)
            if m["m00"] <= 0:
                continue
            u, v = m["m10"] / m["m00"], m["m01"] / m["m00"]
            if np.hypot(u - r, v - r) > r * 0.45:
                continue
            if any(
                (x + u - r + 0.5 - p[0]) ** 2 + (y + v - r + 0.5 - p[1]) ** 2 < 16 for p in found
            ):
                continue
            found.append((x + u - r + 0.5, y + v - r + 0.5, m["m00"], float(a[y, x]), sign))
    return np.array(sorted(found, key=lambda r: -r[3])[:100]).reshape(-1, 5)


DX = np.cos(np.arange(16) * np.pi / 8)
DY = np.sin(np.arange(16) * np.pi / 8)


def peak(template, search, r):
    if template.std() < 0.009:
        return None
    scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    scores = np.abs(scores)
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    if best < 0.64 or min(x, y, 2 * r - x, 2 * r - y) < 1:
        return None

    def vertex(l, h):
        return float(np.clip(0.5 * (h - l) / max(1.0e-8, 2 * best - l - h), -0.5, 0.5))

    dx = vertex(scores[y, x - 1], scores[y, x + 1])
    dy = vertex(scores[y - 1, x], scores[y + 1, x])
    scores[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4] = 0
    if scores.max() > best - 0.055:
        return None
    return np.array([x - r + dx, y - r + dy]), best


def displacement(a, b, r):
    pad = 0
    if not a[1].all() or not b[1].all():
        # Keep padding outside the measured template at layer boundaries.
        for pad in range(4, len(a[1]) // 2 - r - 12, 4):
            if a[1][pad:-pad, pad:-pad].all() and b[1][pad:-pad, pad:-pad].all():
                break
        else:
            return None
    best = None
    for x, y in ((a[0], b[0]), (a[2], b[2])):
        if pad:
            x, y = x[pad:-pad, pad:-pad], y[pad:-pad, pad:-pad]
        ans = peak(x[r:-r, r:-r], y, r)
        if ans is None:
            continue
        delta, score = ans
        reverse = peak(y[r:-r, r:-r], x, r)
        if reverse is None or np.linalg.norm(delta + reverse[0]) > 1.45:
            continue
        quality = min(score, reverse[1])
        if best is None or quality > best[1]:
            best = ((delta - reverse[0]) / 2, quality)
    return best


def contacts(a, b, r, estimate):
    if not len(a) or not len(b):
        return []
    delta = b[None, :, :2] - a[:, None, :2]
    area = a[:, None, 2] / b[None, :, 2]
    valid = (
        (np.max(abs(delta), axis=2) < r)
        & (area > 0.125)
        & (area < 8.0)
        & (a[:, None, 4] == b[None, :, 4])
    )
    if not valid.any():
        return []
    if estimate is None:
        # Find support for a common displacement. One isolated match is ambiguous.
        values = delta[valid]
        hist, _, _ = np.histogram2d(*values.T, bins=2 * r + 1, range=[[-r - 0.5, r + 0.5]] * 2)
        votes = cv2.GaussianBlur(hist, (0, 0), 1.4, borderType=cv2.BORDER_CONSTANT)
        shift = np.array(np.unravel_index(votes.argmax(), votes.shape)) - r
        nearby = np.linalg.norm(values - shift, axis=1) < 3.0
        if nearby.sum() < 2:
            return []
        votes[
            np.maximum(0, shift[0] + r - 4) : shift[0] + r + 5,
            np.maximum(0, shift[1] + r - 4) : shift[1] + r + 5,
        ] = 0
        if votes.max() > 0.052 * nearby.sum():
            return []
        shift = np.median(values[nearby], axis=0)
    else:
        shift = estimate[0]
    dist = np.where(valid, np.linalg.norm(delta - shift, axis=2), np.inf)
    matches = []
    for i, j in enumerate(dist.argmin(axis=1)):
        d = dist[i, j]
        if d > 2.65 or dist[:, j].argmin() != i:
            continue
        if (dist[i] < d + 2).sum() > 1 or (dist[:, j] < d + 2).sum() > 1:
            continue
        matches.append((a[i, :2], b[j, :2], float(1 - d / 6), "spot"))
    if estimate is None and len(matches) < 2:
        return []
    return matches[:10]


def row_points(paths, opts, seed, row):
    r = opts["radius"]
    names = opts["layers"]
    inverse = {n: np.linalg.inv(seed[n]) for n in names}
    results = []
    for col, (x, y, w, h) in enumerate(opts["rows"][row]):
        crops = {}
        for name in names:
            raw, mask, _ = render_region(
                paths[name], [x, y, w, h], max(64, w, h), seed[name], native=True
            )
            a = normalized(raw, mask)
            b = band(a)
            crops[name] = [b, mask, a, None]
        for pair, (i, j) in enumerate(combinations(names, 2)):
            left, right = crops[i], crops[j]
            estimate = displacement(left, right, r)
            pairs = []
            if estimate is None or estimate[1] <= 0.84:
                for t in (left, right):
                    if t[3] is None:
                        t[3] = spots(t[2], t[1])
                pairs = contacts(left[3], right[3], r, estimate)
            # For strongly similar images the full patch generally provides
            # a more precise estimate than a thresholded spot.
            if estimate is not None and (not pairs or estimate[1] > 0.84):
                center = np.array([w / 2, h / 2])
                pairs = [(center, center + estimate[0], estimate[1], "patch")]
            for k, (a, b, score, method) in enumerate(pairs):
                xy = a + [x, y]
                uv = b + [x, y]
                results.append(
                    dict(
                        id=f"{row}.{col}.{pair}.{k}",
                        pair=[i, j],
                        method=method,
                        a=list(affine(inverse[i], *xy)),
                        b=list(affine(inverse[j], *uv)),
                        at=xy.tolist(),
                        score=score,
                    )
                )
    return results
