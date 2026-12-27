"""Project-local multilayer scans. One recoverable step per layer and boundary."""

import json
from pathlib import Path
import re
import numpy as np
import active_scan
import analysis_jobs as jobs
import analysis_store
import intensity
import multilayer_extract as extract
import multilayer_graph as graph
import stack_model as stack

KIND = "multilayer"


def evidence(db, layers):
    contacts = [
        r
        for r in analysis_store.list_records(db, "evidence")
        if r["kind"] == "contact" and all(g["layer"] in layers for g in r["geometry"])
    ]
    vias = []
    if stack.exists(db, "via_candidates"):
        vias = [
            list(r)
            for r in db.execute("SELECT id,layer,x,y,radius,status FROM via_candidates ORDER BY id")
            if r[1] in layers
        ]
    ids = {v[0] for v in vias}
    links = []
    if stack.exists(db, "via_layer_links"):
        links = [
            list(r)
            for r in db.execute("SELECT via_a,via_b FROM via_layer_links ORDER BY id")
            if r[0] in ids and r[1] in ids
        ]
    return dict(contacts=contacts, vias=vias, links=links)


def active_data(db, project, key, index):
    report, maps, row = active_scan.load(db, key, index)
    active_scan.validate(db, project, json.loads(row["options"]))
    return report, maps, active_scan.reviews(db, key, index, report["layer"])


def geometry(db, project, opts):
    names = opts["layers"] + [m for m in opts["via_masks"] if m]
    return active_scan.geometry(db, Path(project).resolve(), names[0], names, opts["same_grid"])


def prepare(
    db,
    project,
    layers,
    roi=None,
    via_masks=None,
    levels=None,
    polarities=None,
    active_job_id="",
    active_index=0,
    min_area=12,
    tolerance=3.0,
    auto_spots=True,
    same_grid=False,
):
    n = len(layers)
    if not 2 <= n <= 6 or len(set(layers)) != n:
        raise ValueError("Select 2..6 distinct conducting layers in physical order")

    def rank(name):
        s = name.strip().lower()
        match = re.fullmatch(r"m(?:etal)?[ _-]*([0-9]+)", s)
        return int(match[1]) if match else 0 if s in ("poly", "polysilicon") else None

    ranks = list(map(rank, layers))
    if any(a is not None and b is not None and b != a + 1 for a, b in zip(ranks, ranks[1:])):
        raise ValueError("Use adjacent layers in order, e.g. Poly, M1, M2, M3")
    via_masks = via_masks if via_masks is not None else [""] * (n - 1)
    levels = levels if levels is not None else [None] * n
    polarities = polarities if polarities is not None else ["bright"] * n
    names = layers + [m for m in via_masks if m]
    if len(via_masks) != n - 1 or len(names) != len(set(names)):
        raise ValueError("Use one distinct via mask per transition or an empty entry")
    if (
        len(polarities) != n
        or len(levels) != n
        or not set(polarities) <= {"bright", "dark", "auto"}
    ):
        raise ValueError("Specify a polarity and an optional threshold per conductor")
    if any(v is not None and not 0 <= v <= 65535 for v in levels):
        raise ValueError("Native thresholds must be between 0 and 65535")
    if not 0.25 <= tolerance <= 24 or not 1 <= min_area <= 100000:
        raise ValueError("Tolerance must be 0.25..24 pixels and minimum area 1..100000")
    reviews = {}
    if active_job_id:
        r, _, reviews = active_data(db, project, active_job_id, active_index)
        if layers[0] != r["layer"] or (roi is not None and roi != r["roi"]):
            raise ValueError("An Active scan fixes the first layer and reference rectangle")
        roi = r["roi"]
    elif active_index or not roi:
        raise ValueError("Supply a reference rectangle or an Active job and region index")
    opts = dict(
        layers=layers,
        reference=layers[0],
        roi=roi,
        via_masks=via_masks,
        levels=levels,
        polarities=polarities,
        min_area=min_area,
        tolerance=tolerance,
        active_job_id=active_job_id,
        active_index=active_index,
        auto_spots=auto_spots,
        same_grid=same_grid,
        reviews=stack.fingerprint(reviews),
        evidence_revision=stack.fingerprint(evidence(db, layers)),
    )
    paths, frames, rev = geometry(db, project, opts)
    intensity._bounds(intensity.metadata(paths[layers[0]]), roi)
    if min(roi[2:]) < 8 or max(roi[2:]) > 1536:
        raise ValueError("Use a reference ROI with 8..1536 pixels per side")
    opts.update(
        stack_revision=rev,
        registration={
            k: dict(
                matrix=v["matrix"].tolist(), precision=v.get("precision"), route=v.get("route", [])
            )
            for k, v in frames.items()
        },
    )
    return opts


def validate(db, project, opts):
    paths, frames, rev = geometry(db, project, opts)
    if rev != opts["stack_revision"]:
        raise ValueError("Images or stack changed. Recalculate multilayer nets.")
    records = evidence(db, opts["layers"])
    if stack.fingerprint(records) != opts["evidence_revision"]:
        raise ValueError("Project contact or via evidence changed. Recalculate multilayer nets.")
    key = opts["active_job_id"]
    if key:
        row = jobs.record(db, key)
        active_scan.validate(db, project, json.loads(row["options"]))
        current = active_scan.reviews(db, key, opts["active_index"], opts["reference"])
        if stack.fingerprint(current) != opts["reviews"]:
            raise ValueError("Active reviews changed. Recalculate multilayer nets.")
    return paths, frames, records


def part(db, key, i):
    data = jobs.part(db, key, i)
    return json.loads(data.pop("report").tobytes()), data


def assemble(db, key, opts):
    n = len(opts["layers"])
    layers = []
    components = {}
    devices = []
    warnings = []
    if opts["same_grid"]:
        warnings.append("Matching pixel grids asserted. Saved transforms were bypassed.")
    for i in range(n):
        info, _ = part(db, key, i)
        components.update(info.pop("nodes"))
        devices += info.pop("devices")
        warnings += info.pop("warnings")
        info["features"] = len(info["features"])
        layers.append(info)
    links = [e for i in range(n, 2 * n - 1) for e in part(db, key, i)[0]]
    if len(components) > 20000 or len(links) > 12000:
        raise ValueError("Graph too large. Reduce the region or increase minimum area.")
    for i in range(n - 1):
        pair = opts["layers"][i : i + 2]
        if not any(e["pair"] == pair and e["initial"] == "proposed" for e in links):
            warnings.append("No automatic link between " + " and ".join(pair))
    return dict(
        job_id=key,
        reference=opts["reference"],
        layers=opts["layers"],
        roi=opts["roi"],
        stack_revision=opts["stack_revision"],
        settings=opts,
        layer_info=layers,
        components=components,
        devices=devices,
        links=links,
        warnings=warnings,
    )


def step(project, row, opts):
    key, i = row["job_id"], row["done"]
    n = len(opts["layers"])
    arrays = {}
    result = None
    with jobs.connection(project) as db:
        db.execute("BEGIN")
        paths, frames, records = validate(db, project, opts)
        if i < n:
            name = opts["layers"][i]
            active = (
                active_data(db, project, opts["active_job_id"], opts["active_index"])
                if i == 0 and opts["active_job_id"]
                else None
            )
            report, arrays = extract.measure(paths[name], frames[name], opts, i, active)
            message = f"{name} · {report['components']} conductor islands"
        elif i < 2 * n - 1:
            j = i - n
            via = opts["via_masks"][j]
            mask = extract.via_mask(paths[via], frames[via], opts["roi"]) if via else None
            report = extract.links(
                opts, j, frames, part(db, key, j), part(db, key, j + 1), mask, records
            )
            message = " / ".join(opts["layers"][j : j + 2]) + f" · {len(report)} contact sites"
        else:
            report = assemble(db, key, opts)
            result = graph.solve(report)["summary"]
            message = "Draft available for review"
    blob = jobs.pack(
        dict(arrays, report=np.frombuffer(stack.encode(report).encode(), dtype=np.uint8))
    )
    with jobs.connection(project, True) as db:
        current = jobs.record(db, key)
        if current["status"] != "running" or current["done"] != i:
            return
        validate(db, project, opts)
        db.execute("INSERT INTO analysis_parts VALUES(?,?,?)", (key, i, blob))
        jobs.checkpoint(db, key, i + 1, message, result)


def history(db, key):
    if not stack.exists(db, "multilayer_reviews"):
        return []
    return [
        json.loads(r[0])
        for r in db.execute(
            "SELECT body FROM multilayer_reviews WHERE job_id=? ORDER BY rev", (key,)
        )
    ]


def load(db, project, key, reviewed_only=False, strict=False):
    row = jobs.record(db, key)
    if row["kind"] != KIND or row["status"] != "completed":
        raise ValueError("Select a completed multilayer scan")
    base, _ = part(db, key, row["total"] - 1)
    stale = ""
    try:
        validate(db, project, base["settings"])
    except (ValueError, OSError) as exc:
        if strict:
            raise
        stale = str(exc)
    edits = history(db, key)
    base.update(graph.solve(base, edits, reviewed_only))
    return dict(base, stale=stale, history=edits, revision=len(edits))


def read(project, key, reviewed_only=False):
    with jobs.connection(project) as db:
        db.execute("BEGIN")
        return load(db, project, key, reviewed_only)


def review(project, key, link_id, decision, expected_revision, note="", actor="MCP"):
    if decision not in ("accepted", "rejected", "reset") or len(note) > 1000:
        raise ValueError("Choose accepted, rejected or reset and a note of at most 1000 characters")
    with jobs.connection(project, True) as db:
        run = load(db, project, key, strict=True)
        if expected_revision != run["revision"]:
            raise ValueError("Review revision changed. Reload this run.")
        edge = next((e for e in run["links"] if e["id"] == link_id), None)
        if not edge or edge["initial"] == "blocked":
            raise ValueError("Select a supported site. Blocked sites require new evidence.")
        event = dict(
            link_id=link_id,
            decision=decision,
            revision=expected_revision + 1,
            actor=actor,
            note=note,
            at=jobs.now(),
        )
        db.execute("""CREATE TABLE IF NOT EXISTS multilayer_reviews(
           job_id TEXT,rev INTEGER,body TEXT,PRIMARY KEY(job_id,rev))""")
        db.execute(
            "INSERT INTO multilayer_reviews VALUES(?,?,?)",
            (key, event["revision"], stack.encode(event)),
        )
        return event
