"""Resumable precision stack proposals. Only explicit selection changes the stack."""

import json
import numpy as np
import analysis_jobs as jobs
import stack_model as stack
from image_preview import image_size
from image_regions import layer_path
import precision_geometry as geo
from precision_match import coarse, row_points
from precision_fit import edge_quality, fit


def windows(rect, density, radius):
    x, y, w, h = rect
    side = min(256, max(radius * 2 + 32, min(w, h) // 4, min(158, min(w, h) * 2 // 3), 64), w, h)
    nx = min(density, max(2, round(w / max(24, side * 0.32))))
    ny = min(density, max(2, round(h / max(24, side * 0.32))))
    return [
        [[int(u), int(v), side, side] for u in np.linspace(x, x + w - side, nx)]
        for v in np.linspace(y, y + h - side, ny)
    ]


def prepare(
    db,
    project,
    reference,
    layers,
    density=10,
    radius=14,
    nodes=5,
    limit=5.0,
    tolerance=2.5,
    focus=None,
    refit_of="",
    excluded=None,
):
    if refit_of:
        prev, config = load(db, refit_of)
        validate(db, project, config)
        allowed = {
            p["id"] for p in prev["points"] if p["role"] == "fit" and p["method"] != "manual"
        }
        if not excluded or not set(excluded) <= allowed:
            raise ValueError(
                "Select automatic fit points from this run. Check points are protected."
            )
        return dict(
            config,
            refit_of=refit_of,
            excluded=sorted(set(config.get("excluded", [])) | set(excluded)),
        )
    names = [reference] + [n for n in layers if n != reference]
    if len(set(layers)) != len(layers) or not 2 <= len(names) <= 6:
        raise ValueError("Choose 2..6 distinct layers including the reference")
    if not (
        4 <= density <= 20
        and 4 <= radius <= 64
        and 3 <= nodes <= 7
        and 0 <= limit <= 24
        and 0.1 <= tolerance <= 12
    ):
        raise ValueError(
            "Use density 4..20, radius 4..64, nodes 3..7, limit 0..24 and tolerance 0.1..12"
        )
    paths = {n: layer_path(db, project, n) for n in names}
    size = list(image_size(paths[reference]))
    minimum = max(64, radius * 2 + 32)
    if min(size) < minimum:
        raise ValueError(f"Reference must have at least {minimum} pixels per side")
    initial = {}
    for n in names:
        try:
            frame = stack.resolve(db, project, reference, [n], use_precision=False)[1][n]
            initial[n] = frame["matrix"].tolist()
        except ValueError as exc:
            if "No fitted path" not in str(exc):
                raise
            initial[n] = np.eye(3).tolist()
    rows = windows([0, 0, *size], density, radius)
    if focus:
        if (
            len(focus) != 4
            or min(focus[:2]) < 0
            or min(focus[2:]) < minimum
            or any(focus[k] + focus[k + 2] > size[k] for k in (0, 1))
        ):
            raise ValueError(f"Focus must lie inside reference, at least {minimum} pixels per side")
        rows += windows(focus, min(density, 8), radius)
    return dict(
        reference=reference,
        layers=names,
        size=size,
        rows=rows,
        radius=radius,
        density=density,
        nodes=nodes,
        limit=limit,
        tolerance=tolerance,
        initial=initial,
        focus=focus,
        signature=geo.signature(db, project, names),
    )


def validate(db, project, opts):
    if geo.signature(db, project, opts["layers"]) != opts["signature"]:
        raise ValueError("Images or registration inputs changed. Start a new precision job.")
    return {n: layer_path(db, project, n) for n in opts["layers"]}


def manual(db, paths, seed):
    points = []
    for a in stack.records(db, "stack_anchors"):
        if a["role"] == "disabled" or not set(a["ends"]) <= paths.keys():
            continue
        i, j = sorted(a["ends"], key=list(paths).index)
        src, dst = [stack.locate(paths[n], a["ends"][n]) for n in (i, j)]
        points.append(
            dict(
                id=a["id"],
                pair=[i, j],
                a=src,
                b=dst,
                role=a["role"],
                method="manual",
                score=1.0,
                at=list(geo.affine(seed[i], *src)),
            )
        )
    return points


def data(db, key, i):
    return json.loads(jobs.part(db, key, i)["report"].tobytes())


def load(db, key):
    r = jobs.record(db, key)
    if r["kind"] != "precision" or r["status"] != "completed":
        raise ValueError("Select a completed precision stack")
    report = data(db, key, r["total"] - 1)
    # Older saved runs predate separate pair-level checks.
    edge_quality(report["summary"], report["points"])
    return report, json.loads(r["options"])


def step(project, row, opts):
    key, i = row["job_id"], row["done"]
    result = None
    with jobs.connection(project) as db:
        paths = validate(db, project, opts)
        if opts.get("refit_of"):
            old, _ = load(db, opts["refit_of"])
            # Preserve the original point set and the holdout partition.
            report = fit(
                dict(opts, repeated=old["coarse"]["repeated"]), old["coarse"]["seed"], old["points"]
            )
            report["coarse"] = old["coarse"]
            result = report["summary"]
        elif i == 0:
            report = coarse(paths, opts)
            message = "Coarse registration complete"
        else:
            c = data(db, key, 0)
            if i <= len(opts["rows"]):
                report = row_points(paths, opts, c["seed"], i - 1)
                message = f"Measured row {i} of {len(opts['rows'])}"
            else:
                points = [p for j in range(1, i) for p in data(db, key, j)]
                points += manual(db, paths, c["seed"])
                report = fit(dict(opts, repeated=c["repeated"]), c["seed"], points)
                report["coarse"] = c
                result = report["summary"]
    if result:
        message = "Ready for review" if result["ready"] else "QC failed. No activation."
    blob = jobs.pack(dict(report=np.frombuffer(stack.encode(report).encode(), dtype=np.uint8)))
    with jobs.connection(project, True) as db:
        current = jobs.record(db, key)
        if current["status"] != "running" or current["done"] != i:
            return
        validate(db, project, opts)
        db.execute("INSERT INTO analysis_parts VALUES(?,?,?)", (key, i, blob))
        jobs.checkpoint(db, key, i + 1, message, result)


def status(db, project):
    s = geo.state(db)
    stale = False
    if s["job_id"]:
        try:
            stale = not geo.current(db, project, s)
        except (ValueError, OSError):
            stale = True
    return dict(
        job_id=s["job_id"],
        layers=s["layers"],
        reference=s.get("reference"),
        revision=s["revision"],
        mode=s.get("mode"),
        stale=stale,
    )


def select(project, key, expected_revision):
    with jobs.connection(project, True) as db:
        return select_in_transaction(db, project, key, expected_revision)


def select_in_transaction(db, project, key, expected_revision):
    """The assistant checkpoints its decision and the selected model together."""
    if geo.state(db)["revision"] != expected_revision:
        raise ValueError("Precision selection changed. Reload first.")
    body = dict(job_id=key, layers=[])
    if key:
        report, config = load(db, key)
        validate(db, project, config)
        summary = report["summary"]
        if not summary["ready"]:
            raise ValueError("Quality checks failed. Cannot activate this proposal.")
        body.update(
            models=report["models"],
            pair_qc=True,
            reference=config["reference"],
            layers=config["layers"],
            signature=config["signature"],
            mode=summary["mode"],
        )
    stack.put(db, "precision_state", body, "active", expected_revision or None)
    return status(db, project)


def refit(project, key, excluded):
    return jobs.submit(
        project, "precision", reference="", layers=[], refit_of=key, excluded=excluded
    )
