"""Independent overlap windows for a second, translation-only SEM stitching pass."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def read_pair(first, second):
    try:
        from .grid_registration import _registration_gray
    except ImportError:
        from grid_registration import _registration_gray
    images = [_registration_gray(path) for path in (first,second)]
    if images[0].shape != images[1].shape:
        raise ValueError("Seam tiles must have equal dimensions")
    return images


def sample(image, xy, size):
    return cv2.getRectSubPix(
        image, (size, size), (float(xy[0]) + (size - 1) / 2, float(xy[1]) + (size - 1) / 2)
    )


def compare_windows(a, b, windows, shift):
    scores, edges = [], []
    for w in windows:
        x, y = w["xy"]
        size = w["size"]
        if not covered(b.shape, w, shift):
            continue
        left = a[y : y + size, x : x + size]
        right = sample(b, np.array([x, y]) - shift, size)
        l, r = left.astype(float), right.astype(float)
        l -= l.mean()
        r -= r.mean()
        norm = np.linalg.norm(l) * np.linalg.norm(r)
        scores.append(float(np.sum(l * r) / norm) if norm else 0.0)
        # Symmetric contour agreement within one pixel on held-out patches.
        p10, p90 = np.percentile(cv2.GaussianBlur(left, (0, 0), 2.5), [10, 90])

        def contours(im):
            blurred = cv2.GaussianBlur(im, (0, 0), 2.5).astype(float)
            scaled = np.clip((blurred - p10) * (170 / max(1 if a.dtype==np.float32 else 12, p90 - p10)) + 30, 0, 255).astype(
                np.uint8
            )
            return cv2.Canny(scaled, 30, 85, L2gradient=True)

        le, re = contours(left), contours(right)
        count = np.count_nonzero(le) + np.count_nonzero(re)
        if count:
            kernel = np.ones((3, 3), np.uint8)
            matches = np.count_nonzero(le & cv2.dilate(re, kernel)) + np.count_nonzero(
                re & cv2.dilate(le, kernel)
            )
            edges.append(matches / count)
    return dict(
        covered=len(scores),
        ncc=float(np.median(scores)) if scores else None,
        contour_agreement=float(np.median(edges)) if edges else None,
    )


def covered(shape, window, shift):
    p = np.asarray(window["xy"]) - shift
    return bool(np.all(p >= 0) and np.all(p + window["size"] <= shape[::-1]))


def comparison_metrics(a, b, windows, before, after):
    shared = [w for w in windows if covered(b.shape, w, before) and covered(b.shape, w, after)]
    return (
        compare_windows(a, b, shared, before),
        compare_windows(a, b, shared, after),
        compare_windows(a, b, windows, after),
    )


def gain_ok(before, after, full, threshold):
    if before["covered"] >= 2:
        return after["ncc"] - before["ncc"] >= threshold
    return before["covered"] == 0 and full["covered"] >= 2 and full["ncc"] >= 0.5


def measure_window(a, b, point, size, radius, initial, role):
    x, y = map(int, point)
    dx, dy = initial
    sx, sy = x - dx - radius, y - dy - radius
    crop = a[y : y + size, x : x + size]
    search = b[sy : sy + size + 2 * radius, sx : sx + size + 2 * radius]

    def detail(im):
        smooth = cv2.GaussianBlur(im.astype(np.float32), (0, 0), 1.8)
        return smooth - cv2.GaussianBlur(smooth, (0, 0), 12)

    surface = cv2.matchTemplate(detail(search), detail(crop), cv2.TM_CCOEFF_NORMED)
    _, peak, _, (u, v) = cv2.minMaxLoc(surface)
    h, w = surface.shape
    result = dict(xy=[x, y], size=size, role=role, peak=round(peak, 5), usable=False)
    if min(u, v, w - 1 - u, h - 1 - v) <= 0:
        return result
    rivals = surface.copy()
    rivals[max(0, v - 8) : v + 9, max(0, u - 8) : u + 9] = -1
    gap = peak - float(rivals.max())

    def offset(lo, mid, hi):
        curvature = float(lo) - 2 * float(mid) + float(hi)
        return (
            float(np.clip(0.5 * (float(lo) - float(hi)) / curvature, -0.5, 0.5))
            if curvature < -1e-6
            else 0.0
        )

    du = offset(surface[v, u - 1], peak, surface[v, u + 1])
    dv = offset(surface[v - 1, u], peak, surface[v + 1, u])
    result.update(
        displacement=[float(x - sx - u - du), float(y - sy - v - dv)],
        margin=round(gap, 5),
        usable=bool(peak >= 0.55 and gap >= 0.035 and crop.std() >= 4),
    )
    return result


def _fit_seed(a, b, seed):
    h, w = a.shape
    initial = np.rint(seed).astype(int)
    lower = np.maximum(0, initial)
    upper = np.minimum([w, h], initial + [w, h])
    overlap = upper - lower
    along = int(np.argmax(overlap))
    across = 1 - along
    # Nine separate bands; their full search windows are disjoint along the seam.
    size = min(144, int(overlap[across] // 3), int(overlap[along] // 18))
    radius = min(
        96, int((overlap[across] - size - 4) // 2), int((overlap[along] // 9 - size - 4) // 2)
    )
    result = dict(
        seed=list(map(float, seed)), windows=[], proposal=None, status="unresolved", fit_support=0
    )
    if size < 12 or radius < 3:
        return dict(result, reason="overlap too narrow for independent windows")
    for band in range(9):
        origin = lower.copy()
        origin[along] = int((band + 0.5) * [w, h][along] / 9 - size / 2)
        if not lower[along] + radius <= origin[along] <= upper[along] - radius - size:
            continue
        lo = lower[across] + radius + 1
        hi = upper[across] - radius - size - 1
        choices = []
        for t in np.linspace(lo, hi, 4):
            origin[across] = round(t)
            x, y = origin
            patch = a[y : y + size, x : x + size]
            # Both gradient directions must be represented to constrain X and Y.
            smooth = cv2.GaussianBlur(patch, (0, 0), 2)
            gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
            gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
            structure = [[np.mean(gx * gx), np.mean(gx * gy)], [np.mean(gx * gy), np.mean(gy * gy)]]
            choices.append((float(np.linalg.eigvalsh(structure)[0]), origin.copy()))
        best_texture, point = max(choices, key=lambda p: p[0])
        role = "check" if band % 3 == 1 else "fit"
        obs = measure_window(a, b, point, size, radius, initial, role)
        if best_texture < 5:
            obs["usable"] = False
        result["windows"].append(obs)
    fit = [v["displacement"] for v in result["windows"] if v["role"] == "fit" and v["usable"]]
    if len(fit) < 3:
        return dict(result, reason="fewer than three distinctive fit windows")
    fit = np.asarray(fit)
    distances = np.linalg.norm(fit[:, None] - fit[None, :], axis=2)
    cluster = distances[np.argmax((distances <= 2.5).sum(axis=1))] <= 2.5
    if sum(cluster) < max(3, len(fit) * 0.6):
        return dict(result, reason="fit windows disagree")
    return dict(
        result, fit_shift=np.median(fit[cluster], axis=0).tolist(), fit_support=int(sum(cluster))
    )


def refine_pair(a, b, before, hint=None):
    candidates = [_fit_seed(a, b, before)]
    if hint is not None and np.max(np.abs(np.asarray(hint) - before)) > 32:
        candidates.append(_fit_seed(a, b, hint))
    result = max(
        candidates,
        key=lambda v: (
            v["fit_support"],
            sum(w["usable"] for w in v["windows"] if w["role"] == "fit"),
            len(v["windows"]),
        ),
    )
    result["before"] = list(map(float, before))
    checks = [v for v in result["windows"] if v["role"] == "check"]
    result["before_metrics"] = compare_windows(a, b, checks, np.asarray(before))
    if not result["fit_support"]:
        return result
    proposal = np.array(result["fit_shift"])
    if any(
        v["fit_support"] >= 3 and np.linalg.norm(np.asarray(v["fit_shift"]) - proposal) > 3
        for v in candidates
    ):
        return dict(result, reason="different starting positions yield conflicting fits")
    held = [v["displacement"] for v in checks if v["usable"]]
    if len(held) < 2 or max(np.linalg.norm(held - proposal, axis=1)) > 2.5:
        return dict(result, reason="independent check windows do not establish this displacement")
    old, new, metrics = comparison_metrics(a, b, checks, before, proposal)
    previous_error = float(np.median(np.linalg.norm(held - np.asarray(before), axis=1)))
    result.update(
        proposal=proposal.tolist(), proposed_metrics=metrics, baseline_error_px=previous_error
    )
    if previous_error <= 1.5 and gain_ok(old, new, metrics, -0.015):
        return dict(
            result, status="baseline_supported", reason="held-out windows support current placement"
        )
    if not gain_ok(old, new, metrics, 0.02):
        return dict(result, status="unresolved", reason="insufficient held-out correlation gain")
    return dict(result, status="proposed", reason="fit consensus and independent check windows")


def reconcile(sources, edges, measurements):
    """Fit tile corrections while bounding changes to previously trusted seams."""
    keys = [(s["row"], s["column"]) for s in sources]
    lookup = {key: i for i, key in enumerate(keys)}
    original = np.array([s["position"] for s in sources], float)
    incidence = np.zeros((len(edges), len(keys)))
    for i, e in enumerate(edges):
        incidence[i, lookup[tuple(e["first"])]] = -1
        incidence[i, lookup[tuple(e["second"])]] = 1
    baseline = incidence @ original
    desired = np.zeros_like(baseline)
    trusted = np.array([not e.get("review_required", False) for e in edges], bool)
    weights = np.where(trusted, 1.0, 0.04)
    for i, m in measurements.items():
        if m["status"] == "proposed":
            desired[i] = m["proposal"] - baseline[i]
            weights[i] = 2.0
        elif m["status"] == "baseline_supported":
            weights[i] = 1.0
            trusted[i] = True
    # Reweight violated trusted-edge constraints. Any remaining violation gets
    # a common backoff, retaining a consistent set of tile positions.
    for _ in range(6):
        lhs = incidence.T @ (weights[:, None] * incidence) + np.eye(len(keys)) * 0.02
        correction = np.linalg.solve(lhs, incidence.T @ (weights[:, None] * desired))
        drift = np.linalg.norm(incidence @ correction, axis=1)
        violations = trusted & (drift > 2.0)
        if not violations.any():
            break
        weights[violations] *= 4
    if trusted.any():
        correction *= min(1.0, 2.0 / max(2.0, float(drift[trusted].max())))
    positions = original + correction
    positions -= positions.min(axis=0)
    return positions, incidence @ positions
