"""Plan, run and review bounded OD scans. No writes to the electrical graph."""

import json
import math
from pathlib import Path

import numpy as np

import active_detection as detector
import active_models
import active_assessment
import analysis_jobs as jobs
import analysis_store as store
import family_scan as family
import intensity
from image_regions import render_region
import stack_model as stack


def family_plan(db, project, key, layer):
    row = jobs.record(db, key)
    if row["kind"] != "consensus" or row["status"] != "completed":
        raise ValueError("Select a completed cell comparison")
    opts = json.loads(row["options"])
    if (
        opts["layer"] != layer
        or opts["reference"] != layer
        or opts["members"][0]["orientation"] != "R0"
    ):
        raise ValueError("Use the Poly layer as both source and reference, with an R0 first cell")
    family.validate(db, project, opts)
    return opts


def geometry(db, project, layer, names, same_grid):
    if not same_grid:
        return stack.resolve(db, project, layer, names)[:3]
    paths, _, _, _ = stack.resolve(db, project, layer, [layer])
    if len(set(names)) != len(names) or not set(names).issubset(paths):
        raise ValueError("Use distinct existing layers")
    if (
        len({tuple(intensity.metadata(paths[n])[k] for k in ("width", "height")) for n in names})
        != 1
    ):
        raise ValueError("Identical grid requires images of the same dimensions")
    return (
        paths,
        {name: dict(matrix=np.eye(3)) for name in names},
        stack.fingerprint({name: stack.stamp(paths[name]) for name in names}),
    )


def prepare(
    db,
    project,
    layer,
    rois=None,
    active_layer="",
    contact_layer="",
    well_layer="",
    family_job_id="",
    same_grid=False,
    pitch=22,
    min_area=0,
    min_delta=2.0,
    poly_polarity="auto",
    active_polarity="auto",
    contact_polarity="bright",
    well_polarity="bright",
    poly_level=None,
    active_level=None,
    adaptive=False,
    use_model=False,
):
    # Match the worker's canonical root when the project uses relative layer paths.
    project = Path(project).resolve()
    if type(adaptive) is not bool or type(use_model) is not bool:
        raise ValueError("Adaptive mode and model selection must be booleans")
    snapshot = active_models.latest(db) if use_model else None
    if use_model and not snapshot:
        raise ValueError("Train an optical model in this project before enabling it")
    if family_job_id:
        if rois:
            raise ValueError("Choose either ROIs or a family, not both")
        rois = [family_plan(db, project, family_job_id, layer)["members"][0]["roi"]]
    if not rois or len(rois) > 256:
        raise ValueError("Supply 1..256 Poly ROIs or one finished cell comparison")
    if any(
        p not in ("bright", "dark", "auto")
        for p in (poly_polarity, active_polarity, contact_polarity, well_polarity)
    ):
        raise ValueError("Choose auto, bright or dark polarity")
    if not (
        4 <= pitch <= 128
        and 0 <= min_area <= 1536**2
        and math.isfinite(min_delta)
        and 0 < min_delta <= 65535
    ):
        raise ValueError("Use pitch 4..128 px, nonnegative area and a positive native contrast")
    sources = {
        k: v
        for k, v in dict(active=active_layer, contacts=contact_layer, wells=well_layer).items()
        if v
    }
    names = [layer, *sources.values()]
    paths, frames, rev = geometry(db, project, layer, names, same_grid)
    info = intensity.metadata(paths[layer])
    for n, level in [(layer, poly_level), (active_layer or layer, active_level)]:
        if level is not None and not 0 <= level < (1 << intensity.metadata(paths[n])["bits"]):
            raise ValueError("Cutoff outside native intensity range")
    total = 0
    for roi in rois:
        _, _, w, h = intensity._bounds(info, roi)
        if min(w, h) < 8 or max(w, h) > 1536:
            raise ValueError("Each Poly region must be 8..1536 px per side")
        total += w * h
    if total > 64_000_000:
        raise ValueError("Limit a batch to 64 million pixels")
    params = dict(
        pitch=pitch,
        min_area=min_area,
        min_delta=min_delta,
        poly_polarity=poly_polarity,
        active_polarity=active_polarity,
        contact_polarity=contact_polarity,
        well_polarity=well_polarity,
        poly_level=poly_level,
        active_level=active_level,
        adaptive=adaptive,
    )
    return dict(
        layer=layer,
        rois=rois,
        layers=names,
        sources=sources,
        stack_revision=rev,
        same_grid=same_grid,
        bits=info["bits"],
        family_job_id=family_job_id,
        params=params,
        optical_model=snapshot,
        algorithm=detector.VERSION,
    )


def validate(db, project, opts):
    project = Path(project).resolve()
    if opts["algorithm"] not in (detector.VERSION, "od-1.18"):
        raise ValueError("Detector changed. Start a new Active scan.")
    paths, frames, current = geometry(db, project, opts["layer"], opts["layers"], opts["same_grid"])
    if current != opts["stack_revision"]:
        raise ValueError("Source or alignment changed. Start a new Active scan.")
    if opts["family_job_id"]:
        family_plan(db, project, opts["family_job_id"], opts["layer"])
    return paths, frames


def measure(db, project, opts, index):
    paths, frames = validate(db, project, opts)
    layer, roi = opts["layer"], opts["rois"][index]
    raw, _ = intensity.read_native_roi(paths[layer], roi)
    aux = {}
    for role, name in opts["sources"].items():
        a, cover, meta = render_region(
            paths[name], roi, max(64, *roi[2:]), frames[name], native=True
        )
        if not cover.any() or meta.get("source_sampling_step") != 1:
            raise ValueError(f"No native coverage in {name} for ROI {index}")
        aux[role] = (a, cover)
    family_id = opts["family_job_id"]
    if family_id:
        maps = jobs.part(db, family_id, -1)
        raw = np.where(maps["valid"], maps["median"], raw)
    report, data = detector.analyze(raw, roi, aux=aux, **opts["params"])
    snapshot = opts.get("optical_model")
    if snapshot:
        report["model_summary"] = active_models.summary(snapshot)
    active_assessment.assess(raw, report, data, opts["params"]["pitch"],
                             snapshot["model"] if snapshot else None)
    report.update(
        layer=layer,
        index=index,
        bits=opts["bits"],
        parameters=opts["params"],
        family_job_id=family_id,
        stack_revision=opts["stack_revision"],
        sources=opts["sources"],
        same_grid=opts["same_grid"],
        precision={n:f["precision"] for n,f in frames.items() if f.get("precision")},
        source_to_poly={name: frame["matrix"].tolist() for name, frame in frames.items()},
    )
    if family_id:
        report["median_coverage"] = round(float(maps["valid"].mean()), 5)
        report["warnings"].append(
            "Family median in the first cell frame. Missing majority pixels use that original cell."
        )
        data["median_valid"] = maps["valid"]
    if opts["same_grid"] and aux:
        report["warnings"].append(
            "Identical pixel grids asserted by the operator. Stack transforms were ignored."
        )
    return report, data


def step(project, row, opts):
    if opts["algorithm"] != detector.VERSION:
        raise ValueError("Detector changed. Start a new Active scan to avoid mixing algorithms.")
    key, i = row["job_id"], row["done"]
    with jobs.connection(project) as db:
        report, maps = measure(db, project, opts, i)
    payload = jobs.pack(
        dict(maps, report=np.frombuffer(stack.encode(report).encode(), dtype=np.uint8))
    )
    with jobs.connection(project, True) as db:
        current = jobs.record(db, key)
        if current["status"] != "running" or current["done"] != i:
            return
        validate(db, project, opts)
        db.execute("INSERT INTO analysis_parts VALUES(?,?,?)", (key, i, payload))
        totals = json.loads(current["output"] or "{}")
        for field, n in report["counts"].items():
            totals[field] = totals.get(field, 0) + n
        if opts["params"].get("adaptive"):
            for field in ("finger_groups", "merged_regions"):
                totals[field] = totals.get(field, 0) + len(report[field])
            totals["rejected"] = totals.get("rejected", 0) + report["rejection_total"]
        totals.update(regions=i + 1, bits=opts["bits"])
        status = "completed" if i + 1 == row["total"] else "running"
        db.execute(
            """UPDATE analysis_jobs SET done=?,status=?,message=?,updated_at=?,output=?
                   WHERE job_id=?""",
            (
                i + 1,
                status,
                "Active and transistor candidates",
                jobs.now(),
                stack.encode(totals),
                key,
            ),
        )


def load(db, key, index):
    row = jobs.record(db, key)
    if row["kind"] != "active" or not 0 <= index < row["done"]:
        raise ValueError("Select a completed region of an Active scan")
    data = jobs.part(db, key, index)
    report = json.loads(data.pop("report").tobytes())
    report["job_id"] = key
    return report, data, row


def reviews(db, key, index, layer):
    out = {}
    for rec in store.list_records(db, "evidence", layer):
        src = rec.get("provenance", {})
        if src.get("active_job_id") == key and src.get("index") == index and "candidate_id" in src:
            out[src["candidate_id"]] = {k: rec[k] for k in ("id", "revision", "status", "note")}
    return out


def read(project, key, index=0):
    with jobs.connection(project) as db:
        report, data, row = load(db, key, index)
        existing = reviews(db, key, index, report["layer"])
        for c in report["candidates"]:
            c["review"] = existing.get(c["id"])
        try:
            validate(db, project, json.loads(row["options"]))
        except (ValueError, OSError) as exc:
            report["warnings"].append(str(exc))
            report["stale"] = True
        else:
            report["stale"] = False
        return report, data


def review(
    project,
    key,
    index,
    candidate_id,
    status="candidate",
    note="",
    expected_revision=None,
    actor="MCP",
):
    with jobs.connection(project, True) as db:
        report, _, row = load(db, key, index)
        validate(db, project, json.loads(row["options"]))
        item = next((c for c in report["candidates"] if c["id"] == candidate_id), None)
        if not item:
            raise ValueError("Unknown candidate in this region")
        layer = report["layer"]
        old = reviews(db, key, index, layer).get(candidate_id)
        if old is None and expected_revision is not None:
            raise ValueError("Review was removed. Reload the region.")
        provenance = dict(
            active_job_id=key,
            index=index,
            candidate_id=candidate_id,
            geometry=item,
            algorithm=report["algorithm"],
            stack_revision=report["stack_revision"],
            family_job_id=report["family_job_id"],
            active_method=report["active_method"],
        )
        return store.save_evidence(
            db,
            "region",
            [dict(layer=layer, points=item["outline"])],
            f"{item['kind'].capitalize()} {candidate_id} · {key[:8]} / {index + 1}",
            status,
            note,
            record_id=old["id"] if old else None,
            expected_revision=expected_revision,
            actor=actor,
            provenance=provenance,
        )
