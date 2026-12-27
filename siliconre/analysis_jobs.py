"""Durable project queue with one independent local worker per project.

The auxiliary SQLite write lock is held for the life of a worker. It is
automatically released by the OS after a crash. Never hold the project DB
transaction across process startup, image assembly, or family reductions.
"""

from contextlib import closing, contextmanager
from datetime import datetime, timezone
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time
from uuid import uuid4

import numpy as np

import cell_library as cells
import family_scan as family
from image_regions import layer_path
import intensity
from project_session import project_database
import stack_model as stack
import stitch_runs as runs


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connection(project, write=False):
    uri = project_database(project).as_uri() + ("?mode=rw" if write else "?mode=ro")
    with closing(sqlite3.connect(uri, uri=True, timeout=20)) as db, db:
        db.row_factory = sqlite3.Row
        if write:
            stack.lock(db)
        yield db


def ensure(db):
    db.execute("""CREATE TABLE IF NOT EXISTS analysis_jobs (
        job_id TEXT PRIMARY KEY, kind TEXT, status TEXT, done INTEGER, total INTEGER,
        message TEXT, options TEXT, created_at TEXT, updated_at TEXT, error TEXT, output TEXT)""")
    db.execute("""CREATE TABLE IF NOT EXISTS analysis_parts (
        job_id TEXT, idx INTEGER, payload BLOB, PRIMARY KEY(job_id,idx))""")


def record(db, key):
    if stack.exists(db, "analysis_jobs"):
        cursor = db.execute("SELECT * FROM analysis_jobs WHERE job_id=?", (key,))
        row = cursor.fetchone()
        if row:
            # GUI and MCP stack previews also use plain tuple connections.
            return dict(zip((column[0] for column in cursor.description), row))
    raise ValueError("Unknown job in the selected project")


def snapshot(project, row):
    data = dict(row)
    config = json.loads(data.pop("options"))
    result = data.pop("output")
    data.update(
        project=str(project),
        percent=round(100 * data["done"] / data["total"], 2),
        cancel_requested=data["status"] == "cancelled",
        result=json.loads(result) if result else None,
    )
    for k in (
        "layer",
        "search_id",
        "template_id",
        "reference",
        "folder",
        "source_count",
        "overlap_percent",
    ):
        if k in config:
            data[k] = config[k]
    return data


def get(project, key):
    with connection(project) as db:
        return snapshot(project, record(db, key))


def recent(project, limit=50, kind="", offset=0):
    if not 1 <= limit <= 100 or offset < 0:
        raise ValueError("Use a page of 1..100 jobs and a nonnegative offset")
    with connection(project) as db:
        if not stack.exists(db, "analysis_jobs"):
            return []
        rows = db.execute(
            """SELECT * FROM analysis_jobs WHERE kind=? OR ?=''
            ORDER BY rowid DESC LIMIT ? OFFSET ?""",
            (kind, kind, limit, offset),
        )
        page = [snapshot(project, r) for r in rows]
        for job in page:
            if job["kind"] == "consensus" and job["result"]:
                result = job["result"]
                job["result"] = dict(
                    members=len(result["cells"]),
                    coverage=result["coverage"],
                    review_count=result["review_count"],
                )
        return page


def pending(project):
    """Cheap polling from the desktop or independent monitor. Never migrate on read."""
    target = Path(project).resolve() / "project.sqlite3"
    if not target.is_file():
        return False
    with closing(sqlite3.connect(target.as_uri() + "?mode=ro", uri=True, timeout=0.05)) as db:
        return bool(
            stack.exists(db, "analysis_jobs")
            and db.execute(
                "SELECT 1 FROM analysis_jobs WHERE status IN ('queued','running') LIMIT 1"
            ).fetchone()
        )


def recover(project):
    """Re-wake a project only when work is waiting and no other worker owns it."""
    if project is None:
        return False
    try:
        if not pending(project):
            return False
        with closing(
            sqlite3.connect(Path(project) / ".siliconre-worker.sqlite3", timeout=0)
        ) as owner:
            owner.execute("BEGIN IMMEDIATE")
            owner.rollback()
        launch(project)
        return True
    except (OSError, sqlite3.Error):
        # A concurrent writer may be advancing another checkpoint. Retry on the next poll.
        return False


def watch(project):
    """Foreground mode for clients which end their entire Windows process tree."""
    project = Path(project).resolve()
    project_database(project)
    print(f"SiliconRE 2.1.0  |  {project}\nWatching project jobs. Stop with Ctrl+C.", flush=True)
    try:
        while True:
            try:
                if pending(project):
                    run_worker(project)
            except sqlite3.OperationalError as exc:
                if getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_BUSY:
                    raise
            time.sleep(1)
    except KeyboardInterrupt:
        return


# Only a folder explicitly selected in the desktop UI may extend this process's
# default source roots. Never derive such permissions from a stored project.
desktop_sources = {}


def launch(project):
    project = Path(project).resolve()
    cmd = [sys.executable]
    if getattr(sys, "frozen", False):
        cmd += ["--analysis-worker"]
    else:
        cmd += [str(Path(__file__).resolve())]
    cmd += [str(project)]
    extra = (
        dict(creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP)
        if os.name == "nt"
        else dict(start_new_session=True)
    )
    env = {**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"}
    if project in desktop_sources and not env.get("SILICONRE_SOURCE_ROOTS"):
        env["SILICONRE_SOURCE_ROOTS"] = str(desktop_sources[project])
    child = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        env=env,
        **extra,
    )
    # Reap a short-lived second worker when the original process stays open.
    threading.Thread(target=child.wait, daemon=True).start()


def wake(project, keys):
    try:
        launch(project)
    except OSError as exc:
        with connection(project, True) as db:
            for key in keys:
                db.execute(
                    """UPDATE analysis_jobs SET status='failed',error=?,updated_at=?
                    WHERE job_id=? AND status='queued'""",
                    (str(exc), now(), key),
                )
        raise


def enqueue(db, project, kind, opts):
    ensure(db)
    if (
        db.execute(
            "SELECT count(*) FROM analysis_jobs WHERE status IN ('queued','running')"
        ).fetchone()[0]
        >= 32
    ):
        raise ValueError("At most 32 queued/running jobs per project")
    if kind == "assistant":
        total = len(opts["steps"])
    elif kind == "scan":
        job = cells.start_search(db, project, **opts)
        total = job["total"]
        opts = dict(search_id=job["id"], template_id=job["template_id"])
    elif kind == "multilayer":
        from multilayer_jobs import prepare
        opts = prepare(db, project, **opts)
        total = 2 * len(opts["layers"])
    elif kind == "precision":
        from precision_jobs import prepare
        opts = prepare(db, project, **opts)
        total = 1 if opts.get("refit_of") else len(opts["rows"]) + 2
    elif kind == "active":
        from active_scan import prepare
        opts = prepare(db, project, **opts)
        total = len(opts["rois"])
    elif kind == "consensus":
        opts = family.prepare(db, project, **opts)
        total = len(opts["members"]) + 1
    elif kind == "histogram":
        path = layer_path(db, project, opts["layer"])
        info = intensity.metadata(path)
        if not 1 <= len(opts["rois"]) <= 4096:
            raise ValueError("Supply 1..4096 source rectangles")
        for roi in opts["rois"]:
            intensity._bounds(info, roi)
        bins = opts.get("bins", 256)
        if type(bins) != int or not 1 <= bins <= min(65536, 1 << info["bits"]) or bins & (bins - 1):
            raise ValueError("Use a power-of-two histogram size within the acquisition depth")
        if len(opts["rois"]) * bins > 4_194_304:
            raise ValueError("Reduce histogram bins or the number of regions")
        opts = dict(opts, bins=bins, stamp=stack.stamp(path), bits=info["bits"])
        total = len(opts["rois"])
    elif kind == "stitch":
        runs.layer_name_available(db, opts["layer"])
        for row in db.execute("""SELECT options FROM analysis_jobs WHERE kind='stitch'
                              AND status IN ('running','queued','paused')"""):
            if json.loads(row[0])["layer"].casefold() == opts["layer"].casefold():
                raise ValueError("A stitch job for this layer already exists")
        total = 1000
    else:
        raise ValueError("Unsupported analysis type")
    key = uuid4().hex
    stamp = now()
    db.execute(
        "INSERT INTO analysis_jobs VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (key, kind, "queued", 0, total, "Queued", stack.encode(opts), stamp, stamp, None, None),
    )
    return key


def submit_many(project, requests):
    project = Path(project).resolve()
    if not 1 <= len(requests) <= 32:
        raise ValueError("Submit 1..32 jobs")
    with connection(project, True) as db:
        keys = [enqueue(db, project, kind, opts) for kind, opts in requests]
        jobs = [snapshot(project, record(db, key)) for key in keys]
    wake(project, keys)
    return jobs


def submit(project, kind, **opts):
    return submit_many(project, [(kind, opts)])[0]


def _control_one(db, key, action):
    r = record(db, key)
    status = r["status"]
    if action == "resume" and status in ("paused", "failed", "queued", "running"):
        # Re-wake an interrupted process. A live worker keeps ownership.
        if status != "running":
            db.execute(
                """UPDATE analysis_jobs SET status='queued',updated_at=?,error=NULL,
                          message='Queued for resume' WHERE job_id=?""",
                (now(), key),
            )
    elif action == "pause" and status in ("running", "queued", "paused"):
        db.execute(
            "UPDATE analysis_jobs SET status='paused',updated_at=?,message='Paused at last checkpoint' WHERE job_id=?",
            (now(), key),
        )
    elif action == "cancel":
        if status not in ("completed", "cancelled"):
            db.execute(
                "UPDATE analysis_jobs SET status='cancelled',updated_at=?,message='Cancelled' WHERE job_id=?",
                (now(), key),
            )
    else:
        raise ValueError("Cannot " + action + " a " + status + " job")


def control(project, key, action):
    with connection(project, True) as db:
        from project_assistant import related, publish_status
        _control_one(db, key, action)
        parent, child = related(db, key)
        for other in (parent, child):
            if other and other != key and record(db, other)["status"] not in ("completed", "cancelled"):
                _control_one(db, other, action)
        if parent:
            publish_status(db, project, parent)
        response = snapshot(project, record(db, key))
    if action == "resume":
        wake(project, list({key, parent, child} - {None}))
    return response


def pack(data):
    buf = BytesIO()
    np.savez_compressed(buf, **data)
    return buf.getvalue()


def part(db, key, index):
    row = db.execute(
        "SELECT payload FROM analysis_parts WHERE job_id=? AND idx=?", (key, index)
    ).fetchone()
    if not row:
        raise ValueError("Checkpoint unavailable")
    with np.load(BytesIO(row[0]), allow_pickle=False) as arrays:
        return {k: arrays[k] for k in arrays.files}


def histogram_page(project, key, index=0, start_bin=0, limit=1024):
    with connection(project) as db:
        r = record(db, key)
        if r["kind"] != "histogram" or not 0 <= index < r["done"] or not 1 <= limit <= 4096:
            raise ValueError("Choose a finished histogram and a page size up to 4096")
        opts = json.loads(r["options"])
        values = part(db, key, index)
        if not 0 <= start_bin < opts["bins"]:
            raise ValueError("Histogram offset outside bin range")
        stop = min(opts["bins"], start_bin + limit)
        return dict(
            layer=opts["layer"],
            roi=opts["rois"][index],
            index=index,
            statistics=json.loads(str(values["stats"])),
            bits=opts["bits"],
            bin_width=(1 << opts["bits"]) // opts["bins"],
            start_bin=start_bin,
            next_bin=stop if stop < opts["bins"] else None,
            counts=values["counts"][start_bin:stop].tolist(),
        )


def family_data(project, key, index=0):
    with connection(project) as db:
        r = record(db, key)
        if (
            r["kind"] != "consensus"
            or r["status"] != "completed"
            or not 0 <= index < r["total"] - 1
        ):
            raise ValueError("Choose a finished family and valid member index")
        plan, result = json.loads(r["options"]), json.loads(r["output"])
        for m, cell in zip(plan["members"], result["cells"]):
            m.update(orientation=cell["orientation"], offset=cell["offset"])
        return (
            plan,
            result,
            part(db, key, -1),
            part(db, key, index),
            index,
        )


def preview(project, key, index=0, mode="linear", statistic="median"):
    return family.preview(*family_data(project, key, index), mode, statistic)


def checkpoint(db, key, done, message, result=None):
    status = "completed" if result is not None else "running"
    db.execute(
        """UPDATE analysis_jobs SET done=?,status=?,message=?,updated_at=?,output=?
               WHERE job_id=? AND status='running'""",
        (done, status, message, now(), stack.encode(result) if result is not None else None, key),
    )


def scan_step(project, key, opts):
    with connection(project, True) as db:
        if record(db, key)["status"] != "running":
            return
        s = stack.get(db, "cell_searches", opts["search_id"])
        if s["status"] == "paused":
            s = cells.advance(db, project, s["id"], s["revision"], "resume", owner=key)
        if s["status"] == "running":
            s = cells.advance(db, project, s["id"], s["revision"], owner=key)
        output = None
        if s["status"] == "complete":
            n = db.execute(
                "SELECT count(*) FROM cell_search_hits WHERE job=?", (s["id"],)
            ).fetchone()[0]
            output = dict(
                search_id=s["id"],
                hits=n,
                roi=s["roi"],
                threshold=s["threshold"],
                stack_revision=s["stack_revision"],
            )
        checkpoint(db, key, s["next_tile"], "Cell search tiles", output)


def measure_step(project, r, opts):
    key, i = r["job_id"], r["done"]
    result = None
    with connection(project) as db:
        if r["kind"] == "histogram":
            path = layer_path(db, project, opts["layer"])
            if stack.stamp(path) != opts["stamp"]:
                raise ValueError("Source changed during histogram batch")
            a, _ = intensity.read_native_roi(path, opts["rois"][i])
            counts, _ = intensity.histogram(a, opts["bins"])
            data = dict(counts=counts, stats=stack.encode(intensity.statistics(a)))
            message = "Native histograms"
            if i + 1 == r["total"]:
                result = dict(
                    regions=i + 1, bins=opts["bins"], bits=opts["bits"], stamp=opts["stamp"]
                )
        elif i < len(opts["members"]):
            anchor = (
                part(db, key, 0)
                if i and (opts["refine_px"] or opts["members"][i]["orientation"] == "auto")
                else None
            )
            data = family.sample(db, project, opts, i, anchor)
            message = "Registered cell windows"
        else:
            samples = [part(db, key, k) for k in range(i)]
            result, data = family.reduce_family(opts, samples)
            message = "Family maps and profile controls"
    payload = pack(data)
    with connection(project, True) as db:
        current = record(db, key)
        if current["status"] != "running" or current["done"] != i:
            return
        if r["kind"] == "histogram":
            if stack.stamp(layer_path(db, project, opts["layer"])) != opts["stamp"]:
                raise ValueError("Source changed during histogram batch")
        else:
            family.validate(db, project, opts)
        db.execute(
            "INSERT INTO analysis_parts VALUES(?,?,?)",
            (key, -1 if result and r["kind"] == "consensus" else i, payload),
        )
        checkpoint(db, key, i + 1, message, result)


def stitch_step(project, key, opts):
    from project_session import ProjectSession

    session = ProjectSession()
    source, files = session.source_files(opts["folder"])

    def check_inputs():
        if stack.fingerprint([stack.stamp(p) for p in session.source_files(source)[1]]) != opts["source_revision"]:
            raise ValueError("Source tiles changed. Reinspect the folder")

    check_inputs()

    def progress(done, total, message):
        with connection(project, True) as db:
            if record(db, key)["status"] != "running":
                raise InterruptedError("Stopped before publication")
            checkpoint(db, key, min(999, int(1000 * done / max(1, total))), str(message))

    progress(0, 1000, "Rebuilding staged mosaic")

    # Keep the new layer and completion marker in the same SQLite transaction.
    def publish(db, result):
        check_inputs()
        if record(db, key)["status"] != "running":
            raise InterruptedError("Stopped before publication")
        checkpoint(db, key, 1000, "Mosaic published", result)

    path = project_database(project)
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=20)) as db, db:
        db.row_factory = sqlite3.Row
        if opts.get("method") == "matching":
            from stitching import stitch_images
            runs.publish_files(db, project, opts["layer"],
                lambda output: stitch_images(files, output, native_output=True), on_publish=publish)
            return
        runs.import_folder(
            db,
            project,
            str(source),
            opts["layer"],
            opts["overlap_percent"],
            progress=progress,
            on_publish=publish,
        )


def run_worker(project):
    project = Path(project).resolve()
    project_database(project)
    # A separate, empty SQLite file acts as an OS-released interprocess mutex.
    # Release inside the final queue transaction so enqueue cannot lose a wakeup.
    with closing(sqlite3.connect(project / ".siliconre-worker.sqlite3", timeout=1)) as owner:
        try:
            owner.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_BUSY:
                return
            raise
        while True:
            with connection(project, True) as db:
                ensure(db)
                row = db.execute("""SELECT * FROM analysis_jobs WHERE status IN ('queued','running')
                    ORDER BY kind='assistant',status='running' DESC,rowid LIMIT 1""").fetchone()
                if not row:
                    owner.rollback()
                    return
                key = row["job_id"]
                if row["status"] == "queued":
                    db.execute(
                        "UPDATE analysis_jobs SET status='running',updated_at=? WHERE job_id=?",
                        (now(), key),
                    )
            try:
                opts = json.loads(row["options"])
                if row["kind"] == "assistant":
                    from project_assistant import step
                    step(project, row, opts)
                elif row["kind"] == "scan":
                    scan_step(project, key, opts)
                elif row["kind"] == "multilayer":
                    from multilayer_jobs import step
                    step(project, row, opts)
                elif row["kind"] == "precision":
                    from precision_jobs import step
                    step(project, row, opts)
                elif row["kind"] == "active":
                    from active_scan import step
                    step(project, row, opts)
                elif row["kind"] == "stitch":
                    stitch_step(project, key, opts)
                elif row["kind"] in ("consensus", "histogram"):
                    measure_step(project, row, opts)
                else:
                    raise ValueError("Unknown job type")
            except Exception as exc:
                with connection(project, True) as db:
                    db.execute(
                        """UPDATE analysis_jobs SET status='failed',updated_at=?,error=?,
                            message='Stopped at last committed checkpoint'
                            WHERE job_id=? AND status='running'""",
                        (now(), f"{type(exc).__name__}: {exc}"[:1000], key),
                    )
                    if row["kind"] == "assistant":
                        from project_assistant import publish_status
                        publish_status(db, project, key)


if __name__ == "__main__":
    run_worker(sys.argv[1])
