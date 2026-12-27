"""Reversible layer registration. All coordinates refer to source pixel edges.

In common coordinates r a source samples inv(A) @ (r + field(r)).
Each field is bilinear, is extended constantly at image borders and has a
bounded Lipschitz constant, so the reverse operation is a contraction.
"""

from pathlib import Path
import numpy as np


def affine(matrix, x, y):
    a = np.asarray(matrix)
    return (a[0, 0] * x + a[0, 1] * y + a[0, 2], a[1, 0] * x + a[1, 1] * y + a[1, 2])


def basis(x, y, size, n):
    u = np.clip(x * ((n - 1) / size[0]), 0, n - 1)
    v = np.clip(y * ((n - 1) / size[1]), 0, n - 1)
    i = np.minimum(u.astype(np.int32), n - 2)
    j = np.minimum(v.astype(np.int32), n - 2)
    a, b = u - i, v - j
    k = j * n + i
    return ((k, (1 - a) * (1 - b)), (k + 1, a * (1 - b)), (k + n, (1 - a) * b), (k + n + 1, a * b))


def field(model, x, y):
    grid = np.asarray(model["grid"])
    dx, dy = 0.0, 0.0
    for index, w in basis(x, y, model["size"], len(grid)):
        dx = dx + grid[:, :, 0].ravel()[index] * w
        dy = dy + grid[:, :, 1].ravel()[index] * w
    return dx, dy


def to_common(model, x, y):
    if model is None:
        return x, y
    u, v = affine(model["matrix"], x, y)
    if not model.get("grid"):
        return u, v
    a, b = u, v
    for _ in range(13):
        dx, dy = field(model, a, b)
        old_a, old_b = a, b
        a, b = u - dx, v - dy
        if max(np.max(np.abs(a - old_a)), np.max(np.abs(b - old_b))) < 1.0e-6:
            break
    return a, b


def from_common(model, x, y):
    if model is None:
        return x, y
    if model.get("grid"):
        dx, dy = field(model, x, y)
        x, y = x + dx, y + dy
    return affine(np.linalg.inv(model["matrix"]), x, y)


def sample(frame, x, y, reverse=False):
    """Frame target to source by default. reverse=True maps source to target."""
    p = frame.get("precision")
    if p:
        src, dst = p["source"], p["target"]
        if reverse:
            src, dst = dst, src
        return from_common(src, *to_common(dst, x, y))
    m = frame["matrix"]
    return affine(m if reverse else np.linalg.inv(m), x, y)


def point(frame, xy, reverse=False):
    return np.array(sample(frame, *np.asarray(xy, dtype=float), reverse=reverse))


def signature(db, project, names):
    import stack_model as stack
    from image_regions import layer_path

    # A prior transform can use intermediate layers outside the run.
    paths = {n: layer_path(db, Path(project).resolve(), n).resolve() for n in names}
    stamps = {n: stack.stamp(p) for n, p in paths.items()}
    sides = [p.with_suffix(".sources.json") for p in paths.values()]
    pairs = (
        [tuple(row) for row in db.execute("SELECT * FROM alignments ORDER BY base,overlay")]
        if stack.exists(db, "alignments")
        else []
    )
    return stack.fingerprint(
        [
            stamps,
            [stack.stamp(p) for p in sides if p.is_file()],
            pairs,
            stack.settings(db)["model"],
            stack.records(db, "stack_anchors"),
        ]
    )


def state(db):
    import stack_model as stack

    return next(iter(stack.records(db, "precision_state")), dict(job_id="", revision=0, layers=[]))


def current(db, project, s):
    if s["signature"] != signature(db, project, s["layers"]):
        return False
    if not s.get("pair_qc"):
        from precision_jobs import load

        report, _ = load(db, s["job_id"])
        return report["summary"]["ready"]
    return True


def pair(db, project, base, layer, active=None):
    if layer == base:
        return None
    s = active if active is not None else state(db)
    if base not in s["layers"] or layer not in s["layers"]:
        return None
    if not current(db, project, s):
        raise ValueError("Precision stack is stale. Review or disable it and run again.")
    m = s["models"]
    src, dst = m[layer], m[base]
    a = np.asarray(src["matrix"]) if src else np.eye(3)
    b = np.asarray(dst["matrix"]) if dst else np.eye(3)
    registration = dict(
        source=src, target=dst, job_id=s["job_id"], reference=s["reference"], mode=s["mode"]
    )
    return dict(
        matrix=np.linalg.solve(b, a),
        precision=registration,
        checks=[],
        route=[
            dict(source=layer, target=base, model="precision", job_id=s["job_id"], mode=s["mode"])
        ],
    )


def apply(db, project, base, layers, frames):
    s = state(db)
    if not s["job_id"]:
        return
    for layer in layers:
        f = pair(db, project, base, layer, s)
        if f is not None:
            frames[layer] = f
