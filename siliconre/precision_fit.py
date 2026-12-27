"""Simultaneous robust affine and smooth displacement fits across a layer graph."""

from collections import defaultdict
import cv2
import numpy as np
from precision_geometry import basis, to_common


def stats(values):
    if not values:
        return dict(count=0, median=None, p95=None, rms=None)
    return dict(
        count=len(values),
        median=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
        rms=float(np.mean(np.square(values)) ** 0.5),
    )


def distribute(raw, opts):
    # A physical spot seen in overlapping windows contributes once per pair.
    groups = defaultdict(list)
    excluded = set(opts.get("excluded", []))
    if opts.get("refit_of"):
        # Positions shown in the review are in the *adjusted* frame. Sorting
        # them again would silently promote some held-out points to fit points.
        for p in raw:
            p["role"] = "excluded" if p["id"] in excluded else p["partition"]
        return raw
    for p in raw:
        groups[tuple(p["pair"])].append(p)
    out = []
    for group in groups.values():
        cells = defaultdict(list)
        count = 0
        for anchor in group:
            if anchor["method"] == "manual":
                u, v = anchor["at"]
                cells[int(u // 8), int(v // 8)].append((u, v))
        for p in sorted(group, key=lambda q: (q["at"][1], q["at"][0], q["id"])):
            if p["method"] == "manual":
                out.append(p)
                continue
            x, y = p["at"]
            i, j = int(x // 8), int(y // 8)
            if any(
                (u - x) ** 2 + (v - y) ** 2 < 64
                for a in range(i - 1, i + 2)
                for b in range(j - 1, j + 2)
                for u, v in cells[a, b]
            ):
                continue
            cells[i, j].append((x, y))
            p["role"] = "check" if count % 4 == 1 else "fit"
            if p["id"] in excluded and p["role"] == "fit":
                p["role"] = "excluded"
            count += 1
            out.append(p)
    for p in out:
        p["partition"] = p["role"]
    return out


def positions(points, models):
    xy = np.array([[p["a"], p["b"]] for p in points], dtype=float).reshape(-1, 2, 2)
    for n, model in models.items():
        if not model:
            continue
        for side in (0, 1):
            idx = [i for i, p in enumerate(points) if p["pair"][side] == n]
            if idx:
                xy[idx, side] = np.column_stack(to_common(model, *xy[idx, side].T))
    return xy


def solve(design, delta, weight, reg):
    lhs = design.T * weight
    return np.linalg.solve(lhs @ design + reg, lhs @ delta)


def design_matrix(points, names, features):
    k = features.shape[-1]
    result = np.zeros((len(points), len(names) - 1, k))
    for row, p in enumerate(points):
        for side, n in enumerate(p["pair"]):
            if n != names[0]:
                result[row, names.index(n) - 1, :] = (1 - 2 * side) * features[row, side]
    return result.reshape(len(points), -1)


def affine_fit(points, seed, names, size):
    loc = positions(points, seed)
    delta = loc[:, 1] - loc[:, 0]
    f = np.concatenate([loc / size - 0.5, np.ones((*loc.shape[:2], 1))], axis=2)
    a = design_matrix(points, names, f)
    if np.linalg.matrix_rank(a) < a.shape[1]:
        raise ValueError("Insufficient independent fit points")
    base = np.array([5.0 if p["method"] == "manual" else p["score"] ** 2 for p in points])
    weights = base.copy()
    reg = np.eye(a.shape[1]) * 1.0e-6
    for _ in range(7):
        x = solve(a, delta, weights, reg)
        errors = np.linalg.norm(a @ x - delta, axis=1)
        cutoff = max(0.7, float(np.median(errors)) * 2.25)
        weights = base * np.minimum(1, cutoff / np.maximum(errors, 1.0e-8))
    norm = np.array([[1 / size[0], 0, -0.5], [0, 1 / size[1], -0.5], [0, 0, 1]])
    models = {names[0]: None}
    for i, name in enumerate(names[1:]):
        adjustment = np.eye(3)
        adjustment[:2] += x[3 * i : 3 * i + 3].T @ norm
        models[name] = dict(matrix=(adjustment @ seed[name]["matrix"]).tolist())
    return models, weights


def local_fit(points, models, names, size, weights, n, limit):
    loc = positions(points, models)
    mid = loc.mean(axis=1)
    count = len(points)
    f = np.zeros((count, n * n))
    for index, w in basis(*mid.T, size, n):
        f[np.arange(count), index] = w
    a = design_matrix(points, names, np.stack([f, f], axis=1))
    row = np.eye(n * n).reshape(n, n, -1)
    # First differences suppress oscillation in sparse regions. The ridge
    # pulls unsupported nodes toward zero (the affine solution).
    d = np.vstack([np.diff(row, axis=k).reshape(-1, n * n) for k in (0, 1)])
    reg = np.kron(np.eye(len(names) - 1), 0.18 * d.T @ d + 0.045 * np.eye(n * n))
    delta = loc[:, 0] - loc[:, 1]
    w = weights
    for _ in range(4):
        x = solve(a, delta, w, reg)
        errors = np.linalg.norm(a @ x - delta, axis=1)
        w = weights * np.minimum(1.0, 0.65 / np.maximum(errors, 1.0e-8))
    out = {names[0]: None}
    for key, grid in zip(names[1:], x.reshape(-1, n, n, 2)):
        slope = (
            sum(
                (np.linalg.norm(np.diff(grid, axis=1 - k), axis=2).max() * (n - 1) / size[k]) ** 2
                for k in range(2)
            )
            ** 0.5
        )
        grid *= min(
            1.0, limit / max(np.linalg.norm(grid, axis=2).max(), 1.0e-9), 0.32 / max(slope, 1.0e-9)
        )
        out[key] = dict(models[key], grid=grid.tolist(), size=size)
    return out


def edge_quality(summary, points):
    """Check each used edge separately. Strong neighbours cannot mask a bad pair."""
    if "pair_checks" in summary:
        return
    summary["pair_checks"] = []
    for pair in summary["supported_pairs"]:
        check = [p for p in points if p["pair"] == pair and p["role"] == "check"]
        before = stats([p["before"] for p in check])
        after = stats([p["after"] for p in check])
        problem = ""
        t = summary["tolerance"]
        if after["count"] < 3:
            problem = "Too few checks"
        elif after["p95"] > t or after["median"] > t * 0.6:
            problem = "Pair exceeds tolerance"
        elif after["rms"] > before["rms"] + 0.08 or after["p95"] > before["p95"] + 0.2:
            problem = "Pair deteriorated"
        summary["pair_checks"].append(dict(pair=pair, before=before, after=after, issue=problem))
        if problem:
            summary["issues"].insert(0, problem + " · " + " / ".join(pair))
            summary["ready"] = False


def reject_inconsistent_edges(fitpoints, accepted, start, names, size, limit):
    # For redundant paths, compare each edge with the robust joint solution
    # using only training points. Reject an inconsistent shortcut only if a
    # stronger path remains. Never trim validation residuals to pass QC.
    if len(accepted) < len(names):
        return []
    try:
        provisional, _ = affine_fit(fitpoints, start, names, size)
    except (ValueError, np.linalg.LinAlgError):
        return []
    projected = positions(fitpoints, provisional)
    by_pair = defaultdict(list)
    for p, d in zip(fitpoints, np.linalg.norm(projected[:, 0] - projected[:, 1], axis=1)):
        by_pair[tuple(p["pair"])].append(d)
    discarded = []
    for edge, values in sorted(by_pair.items(), key=lambda it: -float(np.median(it[1]))):
        if np.median(values) <= max(2.5, limit):
            continue
        if any(tuple(p["pair"]) == edge and p["method"] == "manual" for p in fitpoints):
            continue
        reached = {edge[0]}
        for _ in names:
            for i, j in accepted - {edge}:
                if len(by_pair[i, j]) > len(values) and (i in reached or j in reached):
                    reached.update((i, j))
        if edge[1] in reached:
            accepted.remove(edge)
            discarded.append(list(edge))
    return discarded


def fit(opts, seed, raw):
    names = opts["layers"]
    size = np.asarray(opts["size"], dtype=float)
    points = distribute(raw, opts)
    before = {n: dict(matrix=opts["initial"][n]) for n in names}
    start = {n: dict(matrix=seed[n]) for n in names}
    training = defaultdict(list)
    for p in points:
        if p["role"] == "fit":
            training[tuple(p["pair"])].append(p)
    accepted = set()
    fitpoints = []
    for pair, group in training.items():
        if len(group) < 6:
            continue
        x = positions(group, start)
        trans, inliers = cv2.estimateAffine2D(
            x[:, 0].copy(),
            x[:, 1].copy(),
            ransacReprojThreshold=max(2.5, opts["limit"] * 1.6),
            confidence=0.995,
        )
        if trans is None or inliers.sum() < max(6, 0.52 * len(group)):
            continue
        subset = x[inliers.ravel() != 0, 0] / size
        if (
            np.ptp(subset, axis=0).min() < 0.22
            or cv2.contourArea(cv2.convexHull(subset.astype(np.float32))) < 0.045
        ):
            continue
        accepted.add(pair)
        for p, good in zip(group, inliers.ravel()):
            if good or p["method"] == "manual":
                fitpoints.append(p)
            else:
                p["role"] = "outlier"
    discarded = reject_inconsistent_edges(fitpoints, accepted, start, names, size, opts["limit"])
    if discarded:
        fitpoints = [p for p in fitpoints if tuple(p["pair"]) in accepted]
    for p in points:
        if tuple(p["pair"]) not in accepted and p["method"] != "manual" and p["role"] != "excluded":
            p["role"] = "unsupported"
    issues = []
    for name in opts.get("repeated", []):
        if not any(
            p["method"] == "manual" and p["role"] == "fit" and name in p["pair"] for p in points
        ):
            issues.append("Periodic texture, add a manual fit landmark for " + name)
    global_models = local_models = before
    reachable = {names[0]}
    for _ in names:
        for i, j in accepted:
            if i in reachable or j in reachable:
                reachable.update((i, j))
    if len(reachable) != len(names):
        issues.append(
            "Insufficient distributed matches for " + ", ".join(sorted(set(names) - reachable))
        )
    else:
        try:
            global_models, weights = affine_fit(fitpoints, start, names, size)
            local_models = global_models
            for name in names[1:]:
                adjustment = np.asarray(global_models[name]["matrix"]) @ np.linalg.inv(seed[name])
                if (
                    np.linalg.det(adjustment) < 0
                    or np.max(abs(np.linalg.svd(adjustment[:2, :2], compute_uv=False) - 1)) > 0.10
                ):
                    issues.append("Excessive affine change for " + name)
            if opts["limit"] and len(fitpoints) >= 12 * (len(names) - 1):
                local_models = local_fit(
                    fitpoints,
                    global_models,
                    names,
                    opts["size"],
                    weights,
                    opts["nodes"],
                    opts["limit"],
                )
        except (ValueError, np.linalg.LinAlgError):
            issues.append("Underdetermined layer geometry")
    checks = [p for p in points if p["role"] == "check"]
    for key, models in (("before", before), ("global", global_models), ("local", local_models)):
        xy = positions(points, models)
        for p, ends in zip(points, xy):
            p[key] = float(np.linalg.norm(ends[0] - ends[1]))
            if key == "global":
                p["at"] = ends.mean(axis=0).tolist()

    def metrics(pts):
        return {stage: stats([p[stage] for p in pts]) for stage in ("before", "global", "local")}

    quality = metrics(checks)
    layers = {n: metrics([p for p in checks if n in p["pair"]]) for n in names}
    pairs = [metrics([p for p in checks if tuple(p["pair"]) == edge]) for edge in accepted]
    # Select a single consistent set of transforms, including every layer.
    use_local = (
        local_models is not global_models
        and len(checks) >= 5
        and quality["local"]["rms"] < quality["global"]["rms"] * 0.985
        and all(
            q["local"]["count"] >= 3 and q["local"]["p95"] <= q["global"]["p95"] + 0.10
            for q in [*layers.values(), *pairs]
        )
    )
    mode = "local" if use_local else "global"
    for n, q in layers.items():
        after = q[mode]
        if after["count"] < 3:
            issues.append("Fewer than three check points for " + n)
        elif after["p95"] > opts["tolerance"] or after["median"] > opts["tolerance"] * 0.6:
            issues.append("Check errors exceed tolerance for " + n)
        elif after["rms"] > q["before"]["rms"] + 0.08 or after["p95"] > q["before"]["p95"] + 0.2:
            issues.append("Checks deteriorated for " + n)
    for p in points:
        p["after"] = p[mode]
        if (
            p["method"] == "manual"
            and p["role"] in ("check", "fit")
            and p["after"] > opts["tolerance"]
        ):
            issues.append("Manual landmark disagrees: " + p["id"])
    for q in [quality, *layers.values()]:
        q["after"] = q[mode]
    summary = dict(
        ready=not issues,
        mode=mode,
        issues=issues,
        quality=quality,
        per_layer=layers,
        reference=names[0],
        layers=names,
        fit_points=len(fitpoints),
        check_points=len(checks),
        spots=sum(p["method"] == "spot" and p["role"] in ("fit", "check") for p in points),
        supported_pairs=sorted(map(list, accepted)),
        discarded_pairs=discarded,
        size=opts["size"],
        tolerance=opts["tolerance"],
    )
    edge_quality(summary, points)
    return dict(summary=summary, models=local_models if use_local else global_models, points=points)
