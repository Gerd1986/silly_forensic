"""Local optical matching and provisional, group-tested image classification.

The JSON model contains numerical coefficients, never code, paths or source images.
All features use image values as supplied by the measurement pipeline.
"""

import math

import numpy as np


VERSION = "optical-ridge-1"
ORIENTATIONS = ("R0", "MX", "MY", "R180")
GRID = 9
PIXELS = GRID**2
FEATURES = PIXELS + 2
DIM = 4 * ((GRID + 1) // 2) ** 2 + 2
MAX_SAMPLES = 10000
GUIDANCE = (
    "Uncalibrated visual support for the positive label. Review the image independently. "
    "Group tests reflect only the supplied labels and groups. No electrical inference."
)


def _rect(box):
    if not isinstance(box, (list, tuple)) or len(box) != 4 or any(
        type(i) is not int or i < 0 for i in box
    ) or not min(box[2:]):
        raise ValueError("Expected integer [x, y, width, height] with positive size")
    return box


def _area(length):
    # Fractional overlap of each input pixel with each output bin. Handles
    # very narrow objects as well as downsampling and commutes with flips.
    edges = np.linspace(0, length, GRID + 1)[:, None]
    cdf = np.clip(edges - np.arange(length), 0, 1)
    return np.diff(cdf, axis=0) * (GRID / length)


def features(raw, box, roi, axis=""):
    """Return a normalized 9x9 patch and two log-size features, all in [-1, 1].

    Boxes use global pixel edges. Transposition puts horizontal fingers in the
    same local frame as vertical ones. The patch includes both flanks and ends.
    """
    x0, y0, width, height = _rect(roi)
    x, y, w, h = _rect(box)
    x -= x0
    y -= y0
    if x < 0 or y < 0 or x + w > width or y + h > height:
        raise ValueError("Feature box must lie inside its source region")
    if axis not in ("vertical", "horizontal", ""):
        raise ValueError("Use vertical, horizontal or an empty axis")
    a = np.asarray(raw)
    if a.shape != (height, width) or a.dtype.kind not in "uif":
        raise ValueError("Expected a grayscale array matching the source region")
    if axis == "horizontal":
        a = a.T
        x, y, w, h = y, x, h, w
    dx, dy = max(2, w // 2), max(2, h // 6)
    patch = a[max(0, y-dy):y+h+dy, max(0, x-dx):x+w+dx].astype(float)
    if not np.isfinite(patch).all() or patch.min() < 0 or patch.max() > 65535:
        raise ValueError("Expected finite native image intensities in 0..65535")
    sample = _area(len(patch)) @ patch @ _area(patch.shape[1]).T
    sample -= sample.mean()
    scale = np.sqrt(np.mean(sample**2))
    sample = np.clip(sample / (2 * scale), -1, 1) if scale > 1e-8 else np.zeros_like(sample)
    shape = [math.log2(h / w) / 8, math.log2(w * h) / 24]
    return np.clip(np.r_[sample.ravel(), shape], -1, 1).round(7).tolist()


def _numbers(values, count, bound):
    if not isinstance(values, (list, tuple)) or len(values) != count or any(
        type(v) not in (int, float) or not -bound <= v <= bound for v in values
    ):
        raise ValueError(f"Expected {count} finite coefficients in ±{bound}")
    return values


def _matrix(vectors):
    return np.asarray([_numbers(x, FEATURES, 1) for x in vectors], dtype=float).reshape(-1, FEATURES)


def _normalized(matrix):
    x = matrix[:, :PIXELS]
    x = x - x.mean(axis=1, keepdims=True)
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(lengths, 1e-9), lengths[:, 0] > 1e-9


def match_many(vectors, templates, exclude_ids=None):
    """Best shape-weighted positive correlation under four reflections.

    exclude_ids supplies one optional template id per query for self-exclusion.
    Empty/flat comparisons yield None. Flips are in the canonical image frame.
    """
    if len(templates) > MAX_SAMPLES or len(vectors) > MAX_SAMPLES:
        raise ValueError("Too many optical comparisons in one batch")
    if exclude_ids is not None and len(exclude_ids) != len(vectors):
        raise ValueError("Provide one excluded id per query")
    if any(not isinstance(t, dict) or type(t.get("id")) not in (str, int) for t in templates):
        raise ValueError("Each template needs a string or integer id")
    queries = _matrix(vectors)
    targets = _matrix(t.get("features") for t in templates)
    if not len(targets):
        return [None] * len(queries)
    ids = np.asarray([t["id"] for t in templates], dtype=object)
    normalized, visible = _normalized(targets)
    q, present = _normalized(queries)
    p = q.reshape(-1, GRID, GRID)
    out = []
    # Bounded batches avoid allocating the entire N x 4 x M score table.
    for j in range(0, len(p), 32):
        chunk = p[j : j+32]
        batch = np.stack((chunk, chunk[:, :, ::-1], chunk[:, ::-1], chunk[:, ::-1, ::-1]), axis=1)
        similarity = (batch.reshape(-1, PIXELS) @ normalized.T).reshape(len(chunk), 4, -1)
        shape_diff = np.abs(queries[j : j+32, None, -2:] - targets[None, :, -2:])
        similarity *= np.exp(-shape_diff.sum(axis=2))[:, None, :]
        for i, scores in enumerate(similarity, j):
            scores[:, ~visible] = -np.inf
            if exclude_ids is not None:
                scores[:, ids == exclude_ids[i]] = -np.inf
            orient, best = np.unravel_index(scores.argmax(), scores.shape)
            value = float(scores[orient, best])
            if not present[i] or not math.isfinite(value):
                out.append(None)
            else:
                out.append(dict(id=ids[best], score=round(max(0, min(value, 1.0)), 6),
                                orientation=ORIENTATIONS[orient]))
    return out


def match(vector, templates):
    return match_many([vector], templates)[0]


def _invariant(matrix):
    """Keep local structure and gradient magnitude under horizontal/vertical flips."""
    p = matrix[:, :PIXELS].reshape(-1, GRID, GRID)
    # Even and odd symmetry components. Flipping changes only the sign of
    # odd components, which are kept as magnitudes rather than discarded.
    n = (GRID + 1) // 2
    a = p[:, :n, :n]
    b = p[:, :n, ::-1][:, :, :n]
    c = p[:, ::-1, :n][:, :n, :]
    d = p[:, ::-1, ::-1][:, :n, :n]
    bands = np.stack((a+b+c+d, abs(a-b+c-d), abs(a+b-c-d), abs(a-b-c+d)), axis=1)
    return np.column_stack((bands.reshape(len(p), DIM-2) / 4, matrix[:, -2:]))


def _fit(x, y, group):
    # Each class contributes half the weight, split equally between its
    # groups, so repeated patches from one image do not dominate the fit.
    weights = np.zeros(len(y))
    for label in (-1, 1):
        mask = y == label
        unique, inv, counts = np.unique(group[mask], return_inverse=True, return_counts=True)
        weights[mask] = 0.5 / (len(unique) * counts[inv])
    center = weights @ x
    centered = x - center
    lhs = centered.T @ (centered * weights[:, None]) + 0.04 * np.eye(DIM)
    coef = np.linalg.solve(lhs, centered.T @ (weights * y))
    return coef, float(-center @ coef)


def _evaluate(x, y, groups):
    pos = set(groups[y > 0])
    neg = set(groups[y < 0])
    if min(len(pos), len(neg)) < 2:
        return dict(folds=0, tested=0, balanced_accuracy=None, confusion=None)
    # Place mixed groups first, then balance single-class groups. Every
    # training fold still contains both classes. No group spans folds.
    n = min(5, len(pos), len(neg))
    mixed = sorted(pos & neg)
    assignment = {g: i % n for i, g in enumerate(mixed)}
    for specific in (pos - neg, neg - pos):
        assignment.update({g: i % n for i, g in enumerate(sorted(specific), len(mixed))})
    fold = np.array([assignment[g] for g in groups])
    decisions = np.zeros(len(y), dtype=bool)
    for j in range(n):
        held = fold == j
        coef, bias = _fit(x[~held], y[~held], groups[~held])
        decisions[held] = (x[held] @ coef + bias) > 0
    tp = int(decisions[y > 0].sum())
    tn = int((~decisions[y < 0]).sum())
    np_, nn = int((y > 0).sum()), int((y < 0).sum())
    return dict(folds=n, tested=len(y), balanced_accuracy=round((tp / np_ + tn / nn) / 2, 6),
                confusion=dict(tp=tp, tn=tn, fp=nn-tn, fn=np_-tp))


def train(samples):
    """Fit a balanced ridge classifier using provisional labels on independent groups."""
    if not isinstance(samples, (list, tuple)) or not 4 <= len(samples) <= MAX_SAMPLES:
        raise ValueError(f"Use 4..{MAX_SAMPLES} labelled optical samples")
    for row in samples:
        if (not isinstance(row, dict) or type(row.get("label")) is not bool
                or not isinstance(row.get("group"), str) or not row["group"].strip()
                or len(row["group"]) > 256):
            raise ValueError("Each sample needs a boolean label and a nonempty source group")
        _numbers(row.get("features"), FEATURES, 1)
    ordered = sorted(samples, key=lambda s: (s["group"].strip(), s["label"], tuple(s["features"])))
    groups = np.array([s["group"].strip() for s in ordered], dtype=object)
    y = np.array([1 if s["label"] else -1 for s in ordered])
    positive = int((y > 0).sum())
    negative = len(y) - positive
    if min(positive, negative) < 2:
        raise ValueError("Supply at least two positive and two negative examples")
    m = _matrix(s["features"] for s in ordered)
    if not _normalized(m)[1].any():
        raise ValueError("Flat patches have no usable optical information")
    x = _invariant(m)
    coef, bias = _fit(x, y, groups)
    if np.linalg.norm(coef) < 1e-8:
        raise ValueError("No distinguishable class signal in the supplied examples")
    return dict(version=VERSION, weights=coef.round(10).tolist(), bias=round(bias, 10),
                counts=dict(positive=positive, negative=negative, groups=len(set(groups)), total=len(y)),
                validation=_evaluate(x, y, groups), guidance=GUIDANCE)


def validate(model):
    """Allow only this numerical JSON model, including internally consistent metrics."""
    fields = {"version", "weights", "bias", "counts", "validation", "guidance"}
    if (not isinstance(model, dict) or set(model) != fields
            or model["version"] != VERSION or model["guidance"] != GUIDANCE):
        raise ValueError("Unknown optical model format")
    _numbers(model["weights"], DIM, 5)
    _numbers([model["bias"]], 1, 100)
    if not any(model["weights"]):
        raise ValueError("Empty optical classifier")
    c, v = model["counts"], model["validation"]
    if (not isinstance(c, dict) or set(c) != {"positive", "negative", "groups", "total"}
            or any(type(t) is not int or not 1 <= t <= MAX_SAMPLES for t in c.values())
            or c["total"] != c["positive"] + c["negative"] or min(c["positive"], c["negative"]) < 2
            or c["groups"] > c["total"]):
        raise ValueError("Invalid training counts")
    if (not isinstance(v, dict) or set(v) != {"folds", "tested", "balanced_accuracy", "confusion"}
            or type(v["folds"]) is not int or type(v["tested"]) is not int):
        raise ValueError("Invalid validation summary")
    if v["folds"] == 0:
        if v["tested"] or v["balanced_accuracy"] is not None or v["confusion"] is not None:
            raise ValueError("Cannot supply accuracy without held-out groups")
        return
    cm = v["confusion"]
    if (not 2 <= v["folds"] <= min(5, c["groups"], c["positive"], c["negative"])
            or v["tested"] != c["total"]
            or not isinstance(cm, dict) or set(cm) != {"tp", "tn", "fp", "fn"}
            or any(type(n) is not int or not 0 <= n <= c["total"] for n in cm.values())
            or cm["tp"] + cm["fn"] != c["positive"] or cm["tn"] + cm["fp"] != c["negative"]
            or type(v["balanced_accuracy"]) not in (float, int)
            or v["balanced_accuracy"] != round((cm["tp"]/c["positive"] + cm["tn"]/c["negative"])/2, 6)):
        raise ValueError("Inconsistent grouped validation results")


def predict_many(model, vectors):
    """Return bounded support, with 0.5 indicating no preference."""
    validate(model)
    if len(vectors) > MAX_SAMPLES:
        raise ValueError("Too many predictions in one batch")
    scores = _invariant(_matrix(vectors)) @ np.asarray(model["weights"]) + model["bias"]
    return (0.5 + 0.5 * np.tanh(scores)).round(6).tolist()


def predict(model, vector):
    return predict_many(model, [vector])[0]
