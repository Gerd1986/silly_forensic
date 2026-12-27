"""Append-only structural model revisions over frozen project and scan inputs."""

import json
from uuid import uuid4

import cv2
import numpy as np

import active_detection
import active_scan
import analysis_jobs as jobs
from image_preview import image_size
from image_regions import layer_path, render_region
import net_models as logic
from reconstruction import reconstruct
import stack_model as stack


def manual_revision(db):
    result = []
    for table in (
        "trace_candidates",
        "via_candidates",
        "candidate_links",
        "via_trace_links",
        "via_layer_links",
        "net_members",
    ):
        cond = " WHERE status='accepted'" if table.endswith("_candidates") else ""
        result.append([tuple(r) for r in db.execute(f"SELECT * FROM {table}{cond} ORDER BY rowid")])
    return stack.fingerprint(result)


def manual_base(db):
    edges = []
    nets = reconstruct(db, edges)
    if not nets:
        raise ValueError("Accept traces or vias before creating a manual net study")
    if sum(len(n["members"]) for n in nets) > logic.MAX_NODES:
        raise ValueError("Choose a scan region. The accepted graph exceeds 8192 terminals.")
    nodes = {}
    base = dict(
        source="accepted",
        nodes=nodes,
        devices={},
        questions=[],
        observations=[],
        warnings=[],
        stack_revision=manual_revision(db),
    )
    anchors = {a: i for i, a in db.execute("SELECT serial,anchor FROM net_roots")}

    def tag(kind, i):
        return ("TR" if kind == "t" else "V") + str(i)

    for n in nets:
        for m in n["members"]:
            t = m["kind"] == "trace"
            sql = (
                "SELECT x+width/2,y+height/2 FROM trace_candidates WHERE id=?"
                if t
                else "SELECT x,y FROM via_candidates WHERE id=?"
            )
            xy = list(db.execute(sql, (m["id"],)).fetchone())
            pin = tag(m["kind"][0], m["id"])
            nodes[pin] = dict(
                kind=m["kind"],
                xy=xy,
                layer=m["layer"],
                source_id=m["id"],
                accepted_id=n["net_id"],
                accepted_revision=n["revision"],
            )
            if m["token"] in anchors:
                serial = anchors[m["token"]]
                nodes[pin].update(anchor=f"net_{serial:04d}", priority=serial)
    for a, b in sorted(edges):
        logic.question(
            base,
            "link",
            [tag(*a), tag(*b)],
            generated=True,
            note="Accepted link in the source snapshot",
        )
    return base


def validate(db, project, base):
    if base["source"] == "multilayer":
        import multilayer_jobs as ml
        current = ml.load(db, project, base["job_id"], strict=True)
        if current["revision"] != base["network_revision"]:
            raise ValueError("Multilayer link reviews changed. Start another study.")
    elif base["source"] == "accepted":
        if manual_revision(db) != base["stack_revision"]:
            raise ValueError("Accepted graph changed. Start another study.")
    else:
        row = jobs.record(db, base["job_id"])
        active_scan.validate(db, project, json.loads(row["options"]))
        current = active_scan.reviews(db, base["job_id"], base["index"], base["layer"])
        if current != base["reviews"]:
            raise ValueError("Candidate reviews changed. Start another study.")


def check_text(s, limit=120):
    if not isinstance(s, str) or not s.strip() or len(s) > limit:
        raise ValueError(f"Supply text of 1..{limit} characters")
    return s.strip()


def versions(db, study_id):
    sql = """SELECT v.body FROM variant_versions v JOIN
        (SELECT id,MAX(rev) AS last FROM variant_versions WHERE study=? GROUP BY id) h
        ON v.id=h.id AND v.rev=h.last WHERE study=? ORDER BY v.created,v.id"""
    # Order models by their original creation, independent of later edits.
    return [json.loads(row[0]) for row in db.execute(sql, (study_id, study_id))]


def revision(db, study_id, key, rev=None):
    rows = db.execute(
        """SELECT body FROM variant_versions WHERE study=? AND id=? AND
           (rev=? OR ? IS NULL) ORDER BY rev DESC LIMIT 1""",
        (study_id, key, rev, rev),
    ).fetchone()
    if not rows:
        raise ValueError("Unknown variant or revision in this study")
    return json.loads(rows[0])


def write(db, base, name, answers, note, actor, previous=None, fork=False):
    key, rev = (
        (previous["id"], previous["revision"] + 1) if previous and not fork else (uuid4().hex, 1)
    )
    item = dict(
        id=key,
        revision=rev,
        study_id=base["id"],
        study_revision=base["revision"],
        name=check_text(name),
        answers=answers,
        note=check_text(note, 2000),
        actor=actor,
        at=jobs.now(),
        parent=dict(id=previous["id"], revision=previous["revision"]) if previous else None,
    )
    if rev == 1:
        created = db.execute(
            "SELECT COALESCE(MAX(created),0)+1 FROM variant_versions WHERE study=?", (base["id"],)
        ).fetchone()[0]
        if created > 32:
            raise ValueError("Maximum 32 parallel variants per study")
        if any(m["name"].casefold() == item["name"].casefold() for m in versions(db, base["id"])):
            raise ValueError("Choose a unique variant name")
    else:
        created = db.execute(
            "SELECT created FROM variant_versions WHERE id=? AND rev=1", (key,)
        ).fetchone()[0]
    db.execute(
        "INSERT INTO variant_versions VALUES(?,?,?,?,?)",
        (base["id"], key, rev, created, stack.encode(item)),
    )
    return item


def create(project, name, job_id="", index=0, actor="MCP"):
    name = check_text(name)
    with jobs.connection(project, True) as db:
        if job_id and jobs.record(db, job_id)["kind"] == "multilayer":
            if index:
                raise ValueError("Multilayer jobs contain one region. Use index 0.")
            import multilayer_jobs as ml
            base = ml.graph.study(ml.load(db, project, job_id, strict=True))
        elif job_id:
            report, maps, row = active_scan.load(db, job_id, index)
            active_scan.validate(db, project, json.loads(row["options"]))
            reviews = active_scan.reviews(db, job_id, index, report["layer"])
            base = logic.from_scan(report, maps, reviews)
        else:
            if index:
                raise ValueError("An index requires a scan")
            base = manual_base(db)
        base.update(name=name, at=jobs.now(), actor=actor)
        base = stack.put(db, "net_studies", base)
        db.execute("""CREATE TABLE IF NOT EXISTS variant_versions(
            study TEXT,id TEXT,rev INTEGER,created INTEGER,body TEXT,PRIMARY KEY(id,rev))""")
        db.execute("CREATE INDEX IF NOT EXISTS variants_by_study ON variant_versions(study,id,rev)")
        a, b = logic.summarize_answers(base)
        first = write(
            db,
            base,
            "A · image links" if job_id else "A · accepted links",
            a,
            "Connected alternatives and first contact choices",
            actor,
        )
        second = write(
            db,
            base,
            "B · separated",
            b,
            "Open all proposed links and unassign contacts",
            actor,
            first,
            True,
        )
        return summary(base, [first, second])


def summary(base, models):
    return dict(
        study_id=base["id"],
        name=base["name"],
        revision=base["revision"],
        source=base["source"],
        job_id=base.get("job_id"),
        index=base.get("index"),
        at=base["at"],
        terminals=len(base["nodes"]),
        questions=len(base["questions"]),
        variants=[dict(id=m["id"], name=m["name"], revision=m["revision"]) for m in models],
    )


def recent(project, limit=50, offset=0):
    if not 1 <= limit <= 100 or offset < 0:
        raise ValueError("Choose 1..100 studies with a nonnegative offset")
    with jobs.connection(project) as db:
        if not stack.exists(db, "net_studies"):
            return []
        db.execute("BEGIN")
        return [
            summary(dict(json.loads(body), id=key, revision=rev), versions(db, key))
            for key, rev, body in db.execute(
                "SELECT id,rev,body FROM net_studies ORDER BY rowid DESC LIMIT ? OFFSET ?",
                (limit, offset),
            )
        ]


def read(project, study_id, selected=None):
    with jobs.connection(project) as db:
        db.execute("BEGIN")
        base = stack.get(db, "net_studies", study_id)
        models = versions(db, study_id)
        if selected is not None:
            lookup = {m["id"]: m for m in models}
            if len(set(selected)) != len(selected) or not set(selected).issubset(lookup):
                raise ValueError("Use distinct variant IDs from one study")
            models = [lookup[k] for k in selected]
        stale = ""
        try:
            validate(db, project, base)
        except (ValueError, OSError) as exc:
            stale = str(exc)
        return base, models, stale


def update(
    project,
    study_id,
    expected_revision,
    kind,
    ends=None,
    question_id="",
    answer="",
    note="",
    point=None,
    actor="MCP",
):
    """Observations and new questions are append-only and shared across models."""
    with jobs.connection(project, True) as db:
        base = stack.get(db, "net_studies", study_id)
        validate(db, project, base)
        if base["revision"] != expected_revision:
            raise ValueError("Study changed. Reload first.")
        note = check_text(note, 2000)
        if kind == "observation":
            q = next((x for x in base["questions"] if x["id"] == question_id), None)
            if q is None or (answer and answer not in q["choices"]):
                raise ValueError("Unknown question or invalid observation")
            if not answer and question_id not in logic.observations(base):
                raise ValueError("No current observation to withdraw")
            item = dict(question=question_id, answer=answer, note=note, at=jobs.now(), actor=actor)
            base["observations"].append(item)
        elif kind in ("link", "polarity"):
            if not ends or len(ends) > 10:
                raise ValueError("Provide 1..10 endpoints")
            item = logic.question(base, kind, ends, point, note=note)
            if base["source"] == "active":
                x, y, w, h = base["roi"]
                a, b = item["point"]
                if not x <= a < x + w or not y <= b < y + h:
                    raise ValueError("Inspection site outside this scan")
        else:
            raise ValueError("Choose link, polarity or observation")
        item["study_revision"] = expected_revision + 1
        del base["id"], base["revision"]
        result = stack.put(db, "net_studies", base, study_id, expected_revision)
        return dict(study_id=study_id, revision=result["revision"], item=item)


def edit(
    project,
    study_id,
    variant_id,
    expected_revision,
    changes,
    note,
    fork_name="",
    actor="MCP",
    expected_study_revision=None,
):
    with jobs.connection(project, True) as db:
        base = stack.get(db, "net_studies", study_id)
        validate(db, project, base)
        if expected_study_revision is not None and expected_study_revision != base["revision"]:
            raise ValueError("Study changed. Reload first.")
        prev = revision(db, study_id, variant_id)
        if prev["revision"] != expected_revision:
            raise ValueError("Variant changed. Reload first.")
        answers = prev["answers"].copy()
        questions = {q["id"]: q for q in base["questions"]}
        for k, v in changes.items():
            if k not in questions:
                raise ValueError("Unknown question " + k)
            if v == "":
                answers.pop(k, None)
            else:
                answers[k] = v
        solved = logic.solve(base, answers)
        if not fork_name and answers == prev["answers"]:
            raise ValueError("No change. Choose another answer or fork the variant.")
        model = write(
            db, base, fork_name or prev["name"], answers, note, actor, prev, bool(fork_name)
        )
        return dict(model, conflicts=solved["conflicts"])


def history(project, study_id, variant_id, limit=50, offset=0):
    if not 1 <= limit <= 100 or offset < 0:
        raise ValueError("Choose 1..100 revisions with a nonnegative offset")
    with jobs.connection(project) as db:
        stack.get(db, "net_studies", study_id)
        return [
            json.loads(a[0])
            for a in db.execute(
                "SELECT body FROM variant_versions WHERE study=? AND id=? ORDER BY rev DESC LIMIT ? OFFSET ?",
                (study_id, variant_id, limit, offset),
            )
        ]


def export(project, study_id, variant_id, rev=None):
    with jobs.connection(project) as db:
        db.execute("BEGIN")
        base = stack.get(db, "net_studies", study_id)
        model = revision(db, study_id, variant_id, rev)
        stale = ""
        try:
            validate(db, project, base)
        except (OSError, ValueError) as exc:
            stale = str(exc)
    if rev is not None:
        # Reconstruct the question and observation set at the requested revision.
        for key in ("questions", "observations"):
            base[key] = [
                x for x in base[key] if x.get("study_revision", 1) <= model["study_revision"]
            ]
        base["revision"] = model["study_revision"]
    return dict(study=base, variant=model, stale=stale, netlist=logic.solve(base, model["answers"]))


def preview(project, base, q, mode="overlay"):
    """Mark the physical inspection point. Lines are guides, not routed metal."""
    if mode not in ("overlay", "marked", "plain"):
        raise ValueError("Choose overlay, marked or plain")
    layer = q["layer"]
    if base["source"] == "multilayer":
        import multilayer_jobs as ml
        import multilayer_view as view
        run = ml.read(project, base["job_id"])
        if run["stale"] or run["revision"] != base["network_revision"]:
            raise ValueError("The multilayer study is stale")
        roi = run["roi"]
        _, im = view.draw(run, view.rasters(project, run), plain=mode!="overlay")
    elif base["source"] == "active":
        with jobs.connection(project) as db:
            _, maps, _ = active_scan.load(db, base["job_id"], base["index"])
        roi = base["roi"]
        im = (
            active_detection.overlay(maps)
            if mode == "overlay"
            else cv2.cvtColor(maps["gray"], cv2.COLOR_GRAY2RGB)
        )
    else:
        x, y = q["point"]
        with jobs.connection(project) as db:
            path = layer_path(db, project, layer)
        w, h = image_size(path)
        roi = [
            max(0, min(w - 512, int(x) - 256)),
            max(0, min(h - 512, int(y) - 256)),
            min(512, w),
            min(512, h),
        ]
        gray, _, _ = render_region(path, roi, 512)
        im = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    meta = dict(layer=layer, roi=roi, question=q, site=q["point"], mode=mode)
    if mode == "plain":
        return meta, im
    x, y, w, h = roi

    def pos(p):
        return round(p[0] - x - 0.5), round(p[1] - y - 0.5)

    site = pos(q["point"])
    for i, t in enumerate(q["ends"]):
        node = base["nodes"][t]
        if node["layer"] != layer:
            continue
        point = pos(node["xy"])
        if not (0 <= point[0] < w and 0 <= point[1] < h):
            continue
        cv2.line(im, point, site, (253, 198, 62), 1, cv2.LINE_AA)
        cv2.circle(im, point, 3, (25, 239, 254), -1)
        for color, size in [((5, 16, 30), 3), ((236, 251, 255), 1)]:
            dx = (
                -4 - cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0]
                if point[0] <= site[0]
                else 5
            )
            dy = -10 if i % 2 == 0 else 17
            cv2.putText(
                im,
                t,
                (max(1, min(point[0] + dx, w - 52)), min(h - 3, max(14, point[1] + dy))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                size,
                cv2.LINE_AA,
            )
    for color, size in [((15, 18, 30), 4), ((255, 211, 74), 2)]:
        cv2.circle(im, site, 11, color, size, cv2.LINE_AA)
    return meta, np.ascontiguousarray(im)
