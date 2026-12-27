"""Immutable schematic sources and project-local, revisioned simulation settings."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

import cv2
import numpy as np
import analysis_jobs as jobs
import devices as manual_mos
import image_regions
import multilayer_jobs as ml
import net_history
import net_models
import net_variants
import reconstruction
import stack_model as stack
import switch_sim as sim

EXAMPLES = {
    "inverter": "CMOS inverter",
    "nand": "CMOS NAND",
    "latch": "SR latch (active low)",
    "pass": "Transmission gate",
}


def net(terminals=(), locations=(), **kw):
    return dict(terminals=list(terminals), locations=list(locations), **kw)


def example(name):
    if name not in EXAMPLES:
        raise ValueError("Choose inverter, nand, latch or pass")
    devices = {}

    def mos(key, kind, g, a, b):
        devices[key] = dict(kind=kind, pins=dict(G=g, A=a, B=b))

    def nand(prefix, a, b, y):
        mos(prefix + "P1", "pmos", a, "VDD", y)
        mos(prefix + "P2", "pmos", b, "VDD", y)
        mos(prefix + "N1", "nmos", a, y, prefix + "MID")
        mos(prefix + "N2", "nmos", b, prefix + "MID", "GND")

    drives = {"VDD": "1", "GND": "0"}
    if name == "inverter":
        mos("P1", "pmos", "IN", "VDD", "OUT")
        mos("N1", "nmos", "IN", "OUT", "GND")
        inputs = ["IN"]
        probes = inputs + ["OUT"]
        drives["IN"] = "0"
    elif name == "nand":
        nand("", "A", "B", "Y")
        inputs = ["A", "B"]
        probes = inputs + ["Y"]
        drives.update(A="0", B="1")
    elif name == "pass":
        mos("P1", "pmos", "EN_N", "D", "Q")
        mos("N1", "nmos", "EN", "D", "Q")
        drives = dict(D="1", EN="clock", EN_N="clock_n")
        inputs = ["D", "EN", "EN_N"]
        probes = ["D", "EN", "EN_N", "Q"]
    else:
        nand("S_", "SET_N", "QN", "Q")
        nand("R_", "RESET_N", "Q", "QN")
        inputs = ["SET_N", "RESET_N"]
        probes = inputs + ["Q", "QN"]
        drives.update(SET_N="0", RESET_N="1")
    nets = {k: net() for d in devices.values() for k in d["pins"].values()}
    return make(
        EXAMPLES[name],
        dict(kind="example", example=name),
        nets,
        devices,
        config=dict(drives=drives, inputs=inputs, probes=probes),
    )


def make(name, source, nets, devices, warnings=(), config=None):
    if not nets:
        raise ValueError("No nets available in this source")
    base = dict(nets=nets, devices=devices, source=source, warnings=list(warnings))
    if not devices:
        base["warnings"].append(
            "No transistors in this snapshot. Add test switches or use an Active-based reconstruction."
        )
    opts = sim.settings()
    if config is not None:
        opts.update(config)
    else:
        signals = list(dict.fromkeys(n for d in devices.values() for n in d["pins"].values()))
        opts["probes"] = (signals or list(nets))[:6]
    sim.prepare(base, opts)
    return dict(
        name=name,
        base=base,
        settings=opts,
        revision=0,
        circuit_id="",
        stale="",
        electrically_verified=False,
    )


def location(layer, xy, label):
    return dict(layer=layer, xy=list(xy), label=label)


def from_job(project, job_id, index=0, reviewed_only=False):
    row = jobs.get(project, job_id)
    if row["kind"] == "multilayer":
        if index:
            raise ValueError("A multilayer job has one region at index 0")
        r = ml.read(project, job_id, reviewed_only)
        if r["stale"]:
            raise ValueError(r["stale"])
        source = dict(
            kind="multilayer", job_id=job_id, revision=r["revision"], reviewed_only=reviewed_only
        )
        nets = {}
        devices = {}
        warnings = list(r["warnings"])
        proposals = sum(e["state"] == "proposed" and e["enabled"] for e in r["links"])
        if proposals:
            warnings.append(f"{proposals} unreviewed contacts conduct in this draft.")
        for n in r["nets"]:
            marks = []
            for key in n["components"]:
                c = r["components"][key]
                marks.append(location(c["layer"], c["source_xy"], key))
            nets[n["id"]] = net(
                n["components"] + n["pins"],
                marks,
                border=n["border"],
                links=n["links"],
                open_sites=n["open_sites"],
            )
        for d in r["devices"]:
            pins = dict(d["pins"])
            for p, k in pins.items():
                if not k:
                    ident = "open_" + d["id"] + "_" + p
                    pins[p] = ident
                    nets[ident] = net([d["id"] + "." + p], unassigned=True)
            devices[d["id"]] = dict(
                kind="unknown",
                pins=pins,
                location=location(r["reference"], d["terminals"]["G"]["xy"], d["id"]),
            )
        return make("Multilayer " + job_id[:8], source, nets, devices, warnings)
    if row["kind"] != "active" or reviewed_only:
        raise ValueError(
            "Choose an Active region or a multilayer scan. Reviewed only applies to multilayer scans."
        )
    with jobs.connection(project) as db:
        db.execute("BEGIN")
        report, maps, reviews = ml.active_data(db, project, job_id, index)
    base = net_models.from_scan(report, maps, reviews)
    answers, _ = net_models.summarize_answers(base)
    source = dict(kind="active", job_id=job_id, index=index, reviews=stack.fingerprint(reviews))
    return from_model(
        "Active " + job_id[:8],
        source,
        base,
        net_models.solve(base, answers),
        ["Active draft uses suggested links and first contact choices."],
    )


def from_model(name, source, base, model, warnings=()):
    notes = list(warnings) + list(base["warnings"]) + list(model["warnings"])
    if model["open_questions"]:
        notes.append(
            f"{len(model['open_questions'])} unresolved questions. Undecided links stay separate."
        )
    if model["polarity"]:
        notes.append(
            "Polarity labels describe observations. Only physical switch connections affect the levels."
        )
    for c in model["conflicts"]:
        notes.append("Conflict " + c["question"] + " · " + c["reason"])
    nodes = base["nodes"]

    def place(pin):
        v = nodes[pin]
        return location(v.get("physical_layer", v["layer"]), v.get("source_xy", v["xy"]), pin)

    nets = {n["id"]: net(n["terminals"], [place(p) for p in n["terminals"]]) for n in model["nets"]}
    devices = {
        d["id"]: dict(kind=d["kind"], pins=d["pins"], location=place(d["ports"]["G"]))
        for d in model["devices"]
    }
    return make(name, source, nets, devices, notes)


def from_variant(project, study_id, variant_id, revision=None):
    data = net_variants.export(project, study_id, variant_id, revision)
    if data["stale"]:
        raise ValueError(data["stale"])
    b, m = data["study"], data["variant"]
    source = dict(
        kind="variant",
        study_id=study_id,
        variant_id=variant_id,
        revision=m["revision"],
        study_revision=b["revision"],
        job_id=b.get("job_id", ""),
        historical=revision is not None,
    )
    return from_model((b["name"] + " / " + m["name"])[:120], source, b, data["netlist"])


def manual(project):
    # Resolve IDs on a private copy of just the connectivity tables. The legacy
    # resolver also journals net history, which a read-only preview must not do.
    with jobs.connection(project) as src, closing(sqlite3.connect(":memory:")) as db:
        src.execute("BEGIN")
        reconstruction.ensure_schema(db)
        net_history.ensure(db)
        manual_mos.ensure_device_schema(db)
        for t in (
            "trace_candidates",
            "via_candidates",
            "candidate_links",
            "via_trace_links",
            "via_layer_links",
            "net_members",
            "net_roots",
            "net_versions",
            "mos_devices",
        ):
            if not stack.exists(src, t):
                continue
            names = [r[1] for r in db.execute("PRAGMA table_info(" + t + ")")]
            if t == "net_versions":
                # History is append-only. Current revisions live in net_roots.
                continue
            cols = ",".join(names)
            db.executemany(
                f"INSERT INTO {t} ({cols}) VALUES (" + ",".join("?" for _ in names) + ")",
                src.execute(f"SELECT {cols} FROM {t}"),
            )
        devices = {}
        nets = {}
        warnings = ["Manual D/S are mapped to A/B. The ideal switch ignores bulk."]
        for m in manual_mos.resolve_devices(db):
            pins = {}
            for port, pin in zip("GAB", "gds"):
                name = m["pins"][pin]
                if not name:
                    name = "open_" + m["name"] + "_" + port
                    warnings.append(m["name"] + "." + port + " has no accepted trace")
                pins[port] = name
                nets.setdefault(name, net())["terminals"].append(m["name"] + "." + port)
            devices[m["name"]] = dict(
                kind=m["kind"],
                pins=pins,
                location=location(m["layer"], [m["x"], m["y"]], m["name"]),
            )
        if not devices:
            raise ValueError("No manual MOS transistors in this project")
        for n in reconstruction.reconstruct(db):
            if n["name"] not in nets:
                continue
            for m in n["members"]:
                table, query = (
                    ("trace_candidates", "x+width/2,y+height/2")
                    if m["kind"] == "trace"
                    else ("via_candidates", "x,y")
                )
                xy = db.execute(f"SELECT {query} FROM {table} WHERE id=?", (m["id"],)).fetchone()
                nets[n["name"]]["locations"].append(
                    location(m["layer"], xy, m["kind"] + " " + str(m["id"]))
                )
        digest = stack.fingerprint([nets, devices])
        return make("Manual MOS", dict(kind="manual", fingerprint=digest), nets, devices, warnings)


def custom(switches):
    if not isinstance(switches, list) or not 1 <= len(switches) <= sim.MAX_DEVICES:
        raise ValueError("Use 1..2048 switches")
    devices = {}
    for row in switches:
        if not isinstance(row, dict) or set(row) != {"id", "kind", "G", "A", "B"}:
            raise ValueError("Each switch requires id, kind, G, A and B")
        key = row["id"]
        if not isinstance(key, str) or not sim.ID.fullmatch(key) or key in devices:
            raise ValueError("Choose unique switch IDs")
        pins = {p: row[p] for p in "GAB"}
        sim.check_pins(pins)
        devices[key] = dict(kind=row["kind"], pins=pins)
    nets = {n: net() for d in devices.values() for n in d["pins"].values()}
    return make("Custom circuit", dict(kind="custom"), nets, devices)


def check(project, source):
    """Report differences without mutating saved topology or drive assignments."""
    kind = source["kind"]
    try:
        if kind == "variant":
            data = net_variants.export(project, source["study_id"], source["variant_id"])
            if data["stale"]:
                return data["stale"]
            if (
                source["revision"] != data["variant"]["revision"]
                or source["study_revision"] != data["study"]["revision"]
            ):
                return "Newer study or variant available."
        elif kind == "multilayer":
            r = ml.read(project, source["job_id"])
            if r["stale"]:
                return r["stale"]
            if r["revision"] != source["revision"]:
                return "Contact reviews changed."
        elif kind == "active":
            with jobs.connection(project) as db:
                db.execute("BEGIN")
                _, _, reviews = ml.active_data(db, project, source["job_id"], source["index"])
            if stack.fingerprint(reviews) != source["reviews"]:
                return "Active reviews changed."
        elif kind == "manual":
            if manual(project)["base"]["source"] != source:
                return "Manual devices or connections changed."
    except (ValueError, OSError, sqlite3.Error) as exc:
        return str(exc)
    return ""


def save(project, bench, actor="GUI", fork=False):
    name = net_variants.check_text(bench["name"])
    sim.prepare(bench["base"], bench["settings"])
    key = "" if fork else bench["circuit_id"]
    rev = 0 if fork else bench["revision"]
    at = jobs.now()
    with jobs.connection(project, True) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS circuit_sources(
            id TEXT PRIMARY KEY, body TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS circuit_revisions(
            id TEXT,rev INTEGER,name TEXT,at TEXT,actor TEXT,body TEXT NOT NULL, PRIMARY KEY(id,rev))""")
        if not key:
            key = uuid4().hex
            db.execute(
                "INSERT INTO circuit_sources VALUES(?,?)", (key, stack.encode(bench["base"]))
            )
        else:
            current = db.execute(
                "SELECT MAX(rev) FROM circuit_revisions WHERE id=?", (key,)
            ).fetchone()[0]
            if current != rev:
                raise ValueError("Circuit changed. Reload the latest revision or save a copy.")
            source = db.execute("SELECT body FROM circuit_sources WHERE id=?", (key,)).fetchone()
            if source is None or stack.encode(bench["base"]) != source[0]:
                raise ValueError("Circuit source changed. Save a copy.")
        db.execute(
            "INSERT INTO circuit_revisions VALUES(?,?,?,?,?,?)",
            (key, rev + 1, name, at, actor, stack.encode(bench["settings"])),
        )
    return dict(
        bench,
        circuit_id=key,
        revision=rev + 1,
        at=at,
        actor=actor,
        name=name,
        stale=check(project, bench["base"]["source"]),
    )


def read(project, key, revision=None):
    with jobs.connection(project) as db:
        if not stack.exists(db, "circuit_sources"):
            raise ValueError("No saved circuits in this project")
        row = db.execute(
            """SELECT r.*,s.body AS snapshot FROM circuit_revisions r
            JOIN circuit_sources s ON s.id=r.id WHERE r.id=? AND (rev=? OR ? IS NULL)
            ORDER BY rev DESC LIMIT 1""",
            (key, revision, revision),
        ).fetchone()
        if not row:
            raise ValueError("Unknown circuit or revision")
        base = json.loads(row["snapshot"])
        return dict(
            circuit_id=key,
            revision=row["rev"],
            name=row["name"],
            actor=row["actor"],
            at=row["at"],
            settings=json.loads(row["body"]),
            base=base,
            stale=check(project, base["source"]),
            electrically_verified=False,
        )


def recent(project, key="", offset=0, limit=50):
    if not 1 <= limit <= 100 or offset < 0:
        raise ValueError("Use 1..100 entries with a nonnegative offset")
    with jobs.connection(project) as db:
        if not stack.exists(db, "circuit_revisions"):
            return []
        rows = db.execute(
            """SELECT id AS circuit_id, rev AS revision, name, at, actor FROM circuit_revisions r
           WHERE (id=? OR (?='' AND rev=(SELECT max(rev) FROM circuit_revisions r2 WHERE r.id=r2.id)))
           ORDER BY rowid DESC LIMIT ? OFFSET ?""",
            (key, key, limit, offset),
        )
        return [dict(row) for row in rows]


def effective(bench, changes=None):
    options = bench["settings"]
    if changes:
        options = sim.update(bench["base"], options, changes)
    return sim.prepare(bench["base"], options)


def summary(bench):
    circuit = effective(bench)
    return dict(
        circuit_id=bench["circuit_id"],
        revision=bench["revision"],
        name=bench["name"],
        source=bench["base"]["source"],
        stale=bench["stale"],
        nets=len(circuit["nets"]),
        devices=len(circuit["devices"]),
        unknown_types=sum(d["kind"] == "unknown" for d in circuit["devices"].values()),
        warnings=bench["base"]["warnings"][:30],
        electrically_verified=False,
    )


def evidence(project, bench, net_id="", device_id="", index=0, window=160):
    if bool(net_id) == bool(device_id) or not 32 <= window <= 1024:
        raise ValueError("Select one net or switch and a window from 32..1024 px")
    stale = check(project, bench["base"]["source"])
    if stale:
        raise ValueError("Source changed. Open a new circuit. " + stale)
    if device_id:
        device = bench["base"]["devices"].get(device_id, {})
        points = [device["location"]] if device.get("location") else []
    else:
        points = bench["base"]["nets"].get(net_id, {}).get("locations", [])
    if not 0 <= index < len(points):
        raise ValueError("No source position at that index")
    pt = points[index]
    with jobs.connection(project) as db:
        path = image_regions.layer_path(db, Path(project).resolve(), pt["layer"])
    w, h = image_regions.image_size(path)
    u, v = pt["xy"]
    if not (0 <= u < w and 0 <= v < h):
        raise ValueError("Position outside source image")
    rw, rh = min(window, w), min(window, h)
    rect = [min(max(0, int(u) - rw // 2), w - rw), min(max(0, int(v) - rh // 2), h - rh), rw, rh]
    img, _, _ = image_regions.render_region(path, rect, max(64, window))
    gray = np.uint8(np.clip(img, 0, 255))
    marked = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    cv2.drawMarker(
        marked, (int(u) - rect[0], int(v) - rect[1]), (255, 66, 54), cv2.MARKER_CROSS, 12, 1
    )
    return (
        dict(point=pt, location_count=len(points), index=index, roi=rect, original_source=True),
        gray,
        marked,
    )
