"""Portable offline review report. Project names and filenames are untrusted text."""

from html import escape
import json
from pathlib import Path
from uuid import uuid4


def paths(project):
    return {
        ext: str(Path(project) / "reports" / ("Project-Assistant." + ext))
        for ext in ("html", "json")
    }


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.5g}"
    return escape(str(value))


def table(headers, rows):
    return (
        "<table><thead><tr>"
        + "".join(f"<th>{fmt(v)}</th>" for v in headers)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{fmt(v)}</td>" for v in row) + "</tr>" for row in rows)
        + "</tbody></table>"
    )


def render(data):
    r, p = data["report"], data["plan"]
    scan, active = r.get("scan", {}), r.get("active", {})
    parts = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SiliconRE · Project assistant</title>
<style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui,sans-serif;background:#eff4f7;color:#152e43;margin:auto;max-width:1100px;padding:24px}
header,section{background:white;border-radius:12px;padding:18px 26px;margin:0 0 16px;overflow:auto;overflow-wrap:anywhere}
header{background:#102e43;color:#fff;border-top:5px solid #2eae96}
small{font-size:13px}header small{color:#86e0cf;letter-spacing:1px}h1,h2,p{margin:4px 0 12px}
h1{font-size:32px}h2{font-size:20px}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th{text-align:left;color:#326274;font-size:13px}td,th{padding:9px 10px 9px 0;border-bottom:1px solid #e1eaef;vertical-align:top}
aside{background:#fff4d8;border-left:4px solid #c68011;color:#643704;margin:8px 0;padding:10px 14px}
@media print{body{padding:0;background:white}header,section{break-inside:avoid;border:1px solid #b5c5ce}header,header small{color:#102e43}}
</style><header><small>SILICONRE &nbsp; / &nbsp; PROJECT ASSISTANT &nbsp; 2.2</small>""",
        f"<h1>{fmt(Path(data['project']).name)}</h1>",
        f"<p>{fmt(data['status'].upper())} · {data['done']}/{data['total']} steps · {fmt(data['message'])}</p>",
        f"<small>{fmt(data['updated_at'])} · {fmt(data['job_id'])}</small></header>",
    ]
    if data["error"]:
        parts.append(f"<aside>{fmt(data['error'])}</aside>")
    parts.append(
        "<section><h2>Review queue</h2><p>All detections and connections are image-derived hypotheses. Verify against original pixels before assigning electrical meaning.</p>"
    )
    parts.extend(f"<aside>{fmt(s)}</aside>" for s in r["warnings"])
    if "stack" in r:
        parts.extend(f"<aside>{fmt(s)}</aside>" for s in r["stack"]["issues"])
    if data["status"] == "completed":
        parts.append(
            "<p>Open Project → Project assistant… to inspect the stack, scan and individual net drafts. Check seams, unassigned pins and region boundaries before simulation.</p>"
        )
    parts.append(f"</section><section><h2>Acquisition and quality</h2><p>{fmt(p['folder'])}</p>")
    rows = []
    for src in p["layers"]:
        item = r["layers"].get(src["layer"], {})
        q = item.get("quality", {})
        rows.append(
            [
                src["layer"],
                Path(src["folder"]).name,
                src["source_count"],
                src["method"],
                src["bits"],
                " × ".join(map(str, q["size"])) if q else "—",
                item.get("review_required_edges"),
                q.get("samples"),
                q.get("median_range"),
                q.get("median_edge"),
                q.get("clipped_pct"),
            ]
        )
    parts.append(
        table(
            [
                "Layer",
                "Folder",
                "Files",
                "Method",
                "Bits",
                "Size",
                "Flagged seams",
                "Samples",
                "P99 − P1",
                "Edge",
                "Clipped %",
            ],
            rows,
        )
    )
    parts.append(
        "<p><small>Native sample windows only. Contrast and mean absolute neighbour differences use the median across windows. Clipping counts pixels at either acquisition limit. Single images remain linked to the source directory.</small></p>"
    )
    if p["ignored_folders"]:
        parts.append(f"<p>Skipped folders · {fmt(', '.join(p['ignored_folders']))}</p>")
    parts.append("</section>")
    if "stack" in r:
        rows = []
        for title, entry in (("Proposal", r["stack"]), ("Used for nets", r.get("selected_stack"))):
            if entry:
                rows.append(
                    [
                        title,
                        entry["mode"],
                        "Pass" if entry["ready"] else "Review",
                        entry["fit_points"],
                        entry["check_points"],
                        entry["before"]["rms"],
                        entry["after"]["rms"],
                        entry["after"]["p95"],
                        entry["job_id"],
                    ]
                )
        parts.append(
            "<section><h2>Registration against Poly</h2>"
            + table(
                [
                    "Model",
                    "Fit",
                    "Checks",
                    "Fit points",
                    "Checks (n)",
                    "RMS before (px)",
                    "RMS after (px)",
                    "P95 (px)",
                    "Job",
                ],
                rows,
            )
            + "</section>"
        )
    if scan:
        parts.append(f"<section><h2>Scan area · {fmt(scan['coverage_pct'])}% of Poly</h2>")
        parts.append(
            f"<p>{scan['pixels']:,} of {scan['total_pixels']:,} pixels · {len(scan['rois'])} disjoint regions · pitch {p['pitch']} px</p>"
        )
        if active:
            parts.append(
                f"<p><b>{active['active']} Active candidates · {active['transistors']} transistor candidates · {active['wells']} possible wells</b></p><small>Scan {fmt(active['job_id'])}</small>"
            )
        rows = []
        for i, roi in enumerate(scan["rois"]):
            n = next((v for v in r["nets"] if v["index"] == i), {})
            rows.append(
                [
                    i + 1,
                    ", ".join(map(str, roi)),
                    n.get("nets"),
                    n.get("multilayer"),
                    n.get("border_nets"),
                    n.get("unassigned_pins"),
                    n.get("job_id"),
                ]
            )
        parts.append(
            table(
                [
                    "Region",
                    "x, y, w, h",
                    "Draft nets",
                    "Cross-layer",
                    "At border",
                    "Open pins",
                    "Net job",
                ],
                rows,
            )
        )
        parts.append(
            "<p><small>Counts cover the selected regions. Boundary nets may continue elsewhere. Each draft is independent and preserves the original review state.</small></p></section>"
        )
    return "".join(parts) + "</html>"


def publish(project, data):
    directory = Path(project) / "reports"
    directory.mkdir(exist_ok=True)
    if directory.resolve() != Path(project).resolve() / "reports":
        raise ValueError("The reports directory must be local to this project")
    for ext, content in (
        ("json", json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)),
        ("html", render(data)),
    ):
        temp = directory / ("." + uuid4().hex + ".tmp")
        try:
            with temp.open("x", encoding="utf-8") as f:
                f.write(content)
            temp.replace(paths(project)[ext])
        finally:
            temp.unlink(missing_ok=True)
