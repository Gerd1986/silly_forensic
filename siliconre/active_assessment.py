"""Report-only image support, nearest visual matches and multi-finger groups."""
from collections import defaultdict

import cv2
import numpy as np

import active_learning as learning


def _coords(c):
    x, y, w, h = c["box"]
    return (y, x, h, w) if c["axis"] == "horizontal" else (x, y, w, h)


def _groups(devices, pitch, data, roi):
    """Connect neighbouring parallel strips on the same OD island.

    A shared OD component does not imply a shared gate. Report Poly continuity
    separately. Neither grouping nor correlation merges electrical devices.
    """
    partitions = defaultdict(list)
    for c in devices:
        partitions[c["active_id"], c["axis"]].append(c)
    out = []
    if not any(len(part) > 1 for part in partitions.values()):
        return out
    labels = cv2.connectedComponents(data["poly"].astype(np.uint8), connectivity=8)[1]
    for (region, axis), part in partitions.items():
        order = sorted(part, key=_coords)
        chains = []
        # Interleaved rows in one OD island stay separate.
        for c in order:
            x, y, w, h = _coords(c)
            best = None
            for chain in reversed(chains):
                px, py, pw, ph = _coords(chain[-1])
                gap = x - px - pw
                overlap = min(y+h, py+ph) - max(y, py)
                if (gap < 1 or gap > pitch * 5 or overlap < .65 * max(h, ph)
                        or max(w, pw) > 2.2 * min(w, pw)):
                    continue
                if best is None or gap < best[0]:
                    best = (gap, chain)
            if best is None:
                chains.append([c])
            else:
                best[1].append(c)
        for chain in chains:
            if len(chain) < 2:
                continue
            gid = "G" + str(len(out)+1)
            ids = set()
            boxes = []
            for c in chain:
                c["finger_group"] = gid
                x, y, w, h = c["box"]
                boxes.append((x, y, x+w, y+h))
                path = c.get("centerline") or [c["center"]]
                x, y = path[len(path)//2]
                ids.add(int(labels[int(y-roi[1]), int(x-roi[0])]))
            x0, y0 = np.min(boxes, axis=0)[:2].tolist()
            x1, y1 = np.max(boxes, axis=0)[2:].tolist()
            out.append(dict(id=gid, members=[c["id"] for c in chain],
                            axis=axis, active_id=region, box=[x0,y0,x1-x0,y1-y0],
                            common_poly_in_mask=(len(ids)==1 and 0 not in ids),
                            status="candidate", electrical_connection="unknown"))
    return out


def _confidence(item, merged, inferred):
    """Transparent heuristic ranking; no calibration or electrical assertion."""
    x, y, w, h = _coords(item)
    terms = dict(banks=min(item["bank_a"]["support"], item["bank_b"]["support"]),
                 extension=item["extension_support"],
                 occupancy=round(min(1., item["area_px"] / (w*h)), 4),
                 contact_evidence=item["contact_sides"]/2)
    raw = (.4*terms["banks"] + .3*terms["extension"] + .2*terms["occupancy"]
           + .1*terms["contact_evidence"])
    terms["od_factor"] = .85 if inferred else 1.
    terms["bridge_factor"] = .75 if item["active_id"] in merged else 1.
    item.update(confidence=round(raw*terms["od_factor"]*terms["bridge_factor"], 4),
                confidence_terms=terms)


def assess(raw, report, data, pitch, model=None):
    """Add diagnostics downstream of segmentation. Never change selection by score."""
    devices = [c for c in report["candidates"] if c["kind"] == "transistor"]
    rejected = [c for c in report.get("rejections", []) if c["kind"] == "transistor"]
    roi = report["roi"]
    merged = {c["id"] for c in report.get("merged_regions", [])}
    report["finger_groups"] = _groups(devices, pitch, data, roi)
    report["confidence_basis"] = "Optical ranking only. Review masks, geometry and contacts separately."
    for c in devices:
        _confidence(c, merged, report["active_method"] != "registered Active")
    items = devices + rejected
    if not items:
        return
    vectors = [learning.features(raw, c["box"], roi, c["axis"]) for c in items]
    templates = [dict(id=c["id"], features=v) for c,v in zip(devices, vectors)]
    matches = learning.match_many(vectors, templates, [c["id"] for c in items])
    for c, match in zip(items, matches):
        if match:
            c["similarity"] = match
    if model is not None:
        for c, score in zip(items, learning.predict_many(model, vectors)):
            c["ml_score"] = score

