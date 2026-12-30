"""One durable project job. Every scan/stack/mosaic is also an ordinary reviewable job."""

import json
import os
from pathlib import Path

import analysis_jobs as jobs
import assistant_plan
import assistant_report
from image_regions import layer_path
import precision_jobs
from project_session import ProjectSession
import stack_model as stack
import stitch_runs


def start(session, name, folder="", parent="", **options):
    plan = assistant_plan.plan(session, folder, **options)
    steps = []
    for n in range(len(plan["layers"])):
        steps.extend([["import", n], ["quality", n]])
    steps.extend([["precision", 0], ["active", 0], ["nets", 0], ["report", 0]])
    report = dict(layers={}, warnings=[], nets=[], electrically_verified=False)
    if plan["ignored_folders"]:
        report["warnings"].append("Other folders skipped. Check the source list.")
    # An MCP call can be pinned to the previous project until it returns.
    if session.desktop and os.pathsep in plan["folder"]:
        raise ValueError(f"Choose a source without {os.pathsep!r} in the path")
    project = Path(session.create(name, parent)["project"])
    if session.desktop:
        jobs.desktop_sources[project] = Path(plan["folder"])
    job = jobs.submit(project, "assistant", plan=plan, steps=steps, waiting=None, report=report)
    return dict(job, plan=plan, files=assistant_report.paths(project))


def related(db, key):
    """Apply controls from either job to the current pair in one transaction."""
    for parent, raw in db.execute(
        "SELECT job_id,options FROM analysis_jobs WHERE kind='assistant'"
    ):
        child = json.loads(raw)["waiting"]
        if key == parent or (key == child and jobs.record(db, key)["status"] != "completed"):
            return parent, child
    return None, None


def details(db, project, key):
    row = jobs.record(db, key)
    if row["kind"] != "assistant":
        raise ValueError("Select a project assistant job")
    data = jobs.snapshot(project, row)
    state = json.loads(row["options"])
    child = None
    if state["waiting"]:
        r = jobs.record(db, state["waiting"])
        child = {k: r[k] for k in ("job_id", "kind", "status", "message", "done", "total", "error")}
        if data["status"] != "completed":
            data["percent"] = round(100 * (row["done"] + r["done"] / r["total"]) / row["total"], 2)
    return dict(
        data,
        plan=state["plan"],
        report=state["report"],
        current_job=child,
        files=assistant_report.paths(project),
    )


def read(project, key="", include_samples=False):
    if not key:
        recent = jobs.recent(project, 1, kind="assistant")
        if not recent:
            raise ValueError("No project assistant run in the current project")
        key = recent[0]["job_id"]
    with jobs.connection(project) as db:
        data = details(db, project, key)
    if not include_samples:
        for item in data["report"]["layers"].values():
            if "quality" in item:
                item["quality"].pop("sample_windows", None)
    return data


def publish_status(db, project, key, required=False):
    # A missing/full destination must never prevent stopping a job or logging a failure.
    try:
        assistant_report.publish(project, details(db, project, key))
    except (OSError, ValueError) as exc:
        if required:
            raise
        db.execute(
            "UPDATE analysis_jobs SET message=message||? WHERE job_id=?",
            (f" · Report pending ({exc})", key),
        )


def source_files(item):
    folder, files = ProjectSession().source_files(item["folder"])
    if (
        str(folder) != item["folder"]
        or assistant_plan.source_revision(files) != item["source_revision"]
    ):
        raise ValueError(
            f"{item['layer']} inputs changed since preflight. Restore the originals or start a new project."
        )
    return files


def verify(db, project, report):
    for name, item in report["layers"].items():
        if stack.stamp(layer_path(db, project, name)) != item["stamp"]:
            raise ValueError(f"{name} changed after import. Start a new project.")


def compact_quality(result):
    fields = ("ready", "mode", "issues", "fit_points", "check_points", "tolerance")
    return dict(
        {k: result[k] for k in fields},
        before=result["quality"]["before"],
        after=result["quality"]["after"],
    )


def finish_child(db, project, state, phase, index, child):
    report = state["report"]
    plan = state["plan"]
    key = child["job_id"]
    if child["status"] != "completed":
        raise ValueError(child["error"] or f"Unexpected {phase} job state {child['status']}")
    out = json.loads(child["output"])
    if phase == "import":
        item = plan["layers"][index]
        path = layer_path(db, project, item["layer"])
        if str(path) != out["image"]:
            raise ValueError("Stitched image was replaced")
        report["layers"][item["layer"]] = dict(out, job_id=key, stamp=stack.stamp(path))
        edges = out["review_required_edges"]
        if edges:
            report["warnings"].append(f"{item['layer']} has {edges} seams flagged for review")
        if item["method"] == "matching":
            report["warnings"].append(
                f"{item['layer']} uses unordered image matching. Inspect seams manually."
            )
    elif phase == "precision":
        report["stack"] = dict(job_id=key, **compact_quality(out))
        current = precision_jobs.status(db, project)
        if out["ready"] and plan["auto_activate"] and current["revision"] == 0:
            precision_jobs.select_in_transaction(db, project, key, 0)
            report["stack"]["activated_automatically"] = True
        else:
            report["stack"]["activated_automatically"] = False
            if not out["ready"]:
                report["warnings"].append(
                    "Initial stack failed independent checks. Inspect the proposal and landmarks."
                )
    elif phase == "active":
        report["active"] = dict(out, job_id=key)
        if not out["transistors"]:
            report["warnings"].append(
                "No transistor candidates in the scan. Check pitch, polarity and coverage."
            )
    elif phase == "nets":
        report["nets"].append(dict(out, job_id=key, index=index, roi=report["scan"]["rois"][index]))
        if out["unassigned_pins"]:
            report["warnings"].append(
                f"Region {index + 1} has {out['unassigned_pins']} unassigned pins"
            )
    state["waiting"] = None


def check_stack(db, project, report, names):
    current = precision_jobs.status(db, project)
    if (
        not current["job_id"]
        or current["stale"]
        or current["reference"] != "Poly"
        or set(current["layers"]) != set(names)
    ):
        return False
    if report["nets"] and report["selected_stack"]["job_id"] != current["job_id"]:
        raise ValueError(
            "The stack changed between regions. Restore the selected model before resuming."
        )
    summary = json.loads(jobs.record(db, current["job_id"])["output"])
    if not summary["ready"]:
        return False
    report["selected_stack"] = dict(
        job_id=current["job_id"], revision=current["revision"], **compact_quality(summary)
    )
    return True


def step(project, row, state):
    """Advance exactly one parent checkpoint or submit one child, never both."""
    key, i = row["job_id"], row["done"]
    phase, index = state["steps"][i]
    plan, report = state["plan"], state["report"]
    names = [v["layer"] for v in plan["layers"]]
    subject = names[index] if phase in ("import", "quality") else ""
    if subject:
        item = plan["layers"][index]
    # Do native reads and directory walks outside the project write lock.
    if phase == "quality":
        path = Path(report["layers"][subject]["image"])
        quality, area = assistant_plan.inspect(
            path, dict(plan, rois=plan["rois"] if index == 0 else None)
        )
    if phase == "import" and not state["waiting"]:
        files = source_files(item)
    with jobs.connection(project, True) as db:
        current = jobs.record(db, key)
        if current["status"] != "running" or current["done"] != i:
            return
        verify(db, project, report)
        if state["waiting"]:
            finish_child(db, project, state, phase, index, jobs.record(db, state["waiting"]))
        elif phase == "import":
            if item["method"] == "single":
                stitch_runs.layer_name_available(db, subject)
                stamp = stack.stamp(files[0])
                if stack.fingerprint([stamp]) != item["source_revision"]:
                    raise ValueError("Source changed during import")
                db.execute("INSERT INTO layers(name,path) VALUES (?,?)", (subject, str(files[0])))
                report["layers"][subject] = dict(
                    image=str(files[0]), stamp=stamp, review_required_edges=0
                )
            else:
                state["waiting"] = jobs.enqueue(
                    db, project, "stitch", dict(item, overlap_percent=plan["overlap_percent"])
                )
        elif phase == "quality":
            report["layers"][subject]["quality"] = quality
            report["warnings"].extend(f"{subject} · {w}" for w in quality["warnings"])
            if index == 0:
                report["scan"] = area
                state["steps"][-2:-1] = [["nets", k] for k in range(len(area["rois"]))]
        elif phase == "precision":
            state["waiting"] = jobs.enqueue(
                db, project, "precision", dict(reference="Poly", layers=names[1:])
            )
        elif phase == "active":
            state["waiting"] = jobs.enqueue(
                db,
                project,
                "active",
                dict(layer="Poly", rois=report["scan"]["rois"], pitch=plan["pitch"], adaptive=True),
            )
        elif phase == "nets":
            if not check_stack(db, project, report, names):
                db.execute(
                    """UPDATE analysis_jobs SET status='paused',updated_at=?,message=?
                              WHERE job_id=?""",
                    (
                        jobs.now(),
                        "Review needed. Activate a passing precision stack with Poly as reference and all planned layers, then resume.",
                        key,
                    ),
                )
                publish_status(db, project, key)
                return
            state["waiting"] = jobs.enqueue(
                db,
                project,
                "multilayer",
                dict(
                    layers=names,
                    active_job_id=report["active"]["job_id"],
                    active_index=index,
                    polarities=["auto"] * len(names),
                ),
            )
        elif phase == "report":
            for entry in report["nets"]:
                from multilayer_jobs import validate

                validate(db, project, json.loads(jobs.record(db, entry["job_id"])["options"]))
        else:
            raise ValueError("Invalid assistant phase")
        total = len(state["steps"])
        db.execute(
            "UPDATE analysis_jobs SET options=?,total=? WHERE job_id=?",
            (stack.encode(state), total, key),
        )
        done = i + int(not state["waiting"])
        result = None
        if done == total:
            result = dict(
                files=assistant_report.paths(project),
                active=report["active"],
                stack_job_id=report["selected_stack"]["job_id"],
                net_job_ids=[n["job_id"] for n in report["nets"]],
                warnings=report["warnings"],
                coverage_pct=report["scan"]["coverage_pct"],
                electrically_verified=False,
            )
            message = "Review drafts and acquisition quality"
        else:
            upcoming, num = state["steps"][done]
            message = {
                "quality": "Sample image quality",
                "import": "Import",
                "precision": "Precision stacking",
                "active": "Scan Active and transistors",
                "nets": "Draft multilayer nets",
                "report": "Write report",
            }[upcoming]
            if upcoming in ("quality", "import"):
                message += f" · {names[num]}"
            if upcoming == "nets":
                message += f" · region {num + 1} of {len(report['scan']['rois'])}"
        jobs.checkpoint(db, key, done, message, result)
        publish_status(db, project, key, required=result is not None)
