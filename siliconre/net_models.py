"""Structural hypotheses. All links here belong to a model, never to the accepted graph."""

from collections import defaultdict, Counter
import math
import cv2
import numpy as np


LINKS = ("diffusion", "poly", "link")
MAX_NODES = 8192
MAX_QUESTIONS = 12000


def midpoint(a, b):
    return [round((x + y) / 2, 2) for x, y in zip(a, b)]


def question(base, kind, ends, point=None, layer="", note="", generated=False):
    """Register a competing choice with an inspection point in source pixel coordinates."""
    nodes = base["nodes"]
    if not ends or len(set(ends)) != len(ends) or any(t not in nodes for t in ends):
        raise ValueError("Select distinct terminals in this study")
    if len(base["questions"]) >= MAX_QUESTIONS:
        raise ValueError("Too many questions. Use a smaller region.")
    if kind in LINKS and len(ends) == 2:
        choices = ["join", "apart"]
    elif kind == "contact" and len(ends) >= 2 and nodes[ends[0]]["kind"] == "contact":
        choices = [*ends[1:], "none"]
    elif kind == "polarity" and len(ends) == 1:
        choices = ["direct", "inverted"]
    elif kind == "type" and len(ends) == 1 and nodes[ends[0]]["kind"] == "gate":
        choices = ["nmos", "pmos"]
    else:
        raise ValueError(
            "Choose a pair for link, a contact and one or more pins, or one output for polarity"
        )
    for q in () if generated else base["questions"]:
        if (kind in LINKS and q["kind"] in LINKS and set(ends) == set(q["ends"])) or (
            kind not in LINKS and q["kind"] == kind and ends[0] == q["ends"][0]
        ):
            raise ValueError("Already defined by " + q["id"])
    a, b = nodes[ends[0]], nodes[ends[-1]]
    point = point or (
        midpoint(a["xy"], b["xy"]) if kind in LINKS and a["layer"] == b["layer"] else a["xy"]
    )
    if len(point) != 2 or not all(math.isfinite(x) and 0 <= x < 1e9 for x in point):
        raise ValueError("Choose a finite position in source pixels")
    ident = "Q" + str(len(base["questions"]) + 1)
    item = dict(
        id=ident,
        kind=kind,
        ends=ends,
        choices=choices,
        point=point,
        layer=layer or a["layer"],
        note=note,
    )
    base["questions"].append(item)
    return item


def island_point(lab, stats, idx, a, b, origin):
    """Choose a point on the proposed material, even if a straight chord crosses a gap."""
    x, y, w, h, _ = map(int, stats[idx])
    u, v = midpoint(a, b)
    u, v = u - origin[0] - 0.5, v - origin[1] - 0.5
    if lab[round(v), round(u)] == idx:
        return [round(u) + origin[0] + 0.5, round(v) + origin[1] + 0.5]
    # Expand the search locally for L-shaped features.
    radius = 4
    while radius <= 4096:
        left, top = max(x, int(u) - radius), max(y, int(v) - radius)
        yy, xx = np.where(
            lab[top : min(y + h, int(v) + radius + 1), left : min(x + w, int(u) + radius + 1)]
            == idx
        )
        if len(xx):
            xx += left
            yy += top
            j = int(np.argmin((xx - u) ** 2 + (yy - v) ** 2))
            return [int(xx[j]) + origin[0] + 0.5, int(yy[j]) + origin[1] + 0.5]
        radius *= 2
    return midpoint(a, b)


def from_scan(report, maps, reviews):
    layer = report["layer"]
    roi = report["roi"]
    x0, y0 = roi[:2]
    base = dict(
        source="active",
        job_id=report["job_id"],
        index=report["index"],
        layer=layer,
        roi=roi,
        stack_revision=report["stack_revision"],
        nodes={},
        devices={},
        questions=[],
        active_method=report["active_method"],
        warnings=report["warnings"],
        observations=[],
        reviews=reviews,
    )
    nodes = base["nodes"]
    rejected = {key for key, rec in reviews.items() if rec["status"] == "rejected"}

    def add(key, kind, point, **extra):
        nodes[key] = dict(xy=point, kind=kind, layer=layer, **extra)

    gate_refs = {}
    contacts = defaultdict(list)
    _, spots, _, centers = cv2.connectedComponentsWithStats(
        maps["contacts"].astype(np.uint8), connectivity=4
    )
    for c in report["candidates"]:
        if c["kind"] != "transistor" or c["id"] in rejected or c["active_id"] in rejected:
            continue
        key = c["id"]
        ports = {pin: f"{key}.{pin}" for pin in "GAB"}
        base["devices"][key] = dict(
            ports=ports,
            active_id=c["active_id"],
            box=c["box"],
            axis=c["axis"],
            review=reviews.get(key),
            gate_width_px=c["gate_width_px"],
            gate_length_px=c["gate_length_px"],
        )
        x, y, w, h = c["box"]
        xx, yy = x - x0, y - y0
        mask = maps["transistors"][yy : yy + h, xx : xx + w]
        ys, xs = np.where(mask)
        if not len(xs):
            raise ValueError("Missing gate mask for " + key)
        j = int(
            np.argmin((xs + x + 0.5 - c["center"][0]) ** 2 + (ys + y + 0.5 - c["center"][1]) ** 2)
        )
        gate = [x + int(xs[j]) + 0.5, y + int(ys[j]) + 0.5]
        gate_refs[key] = ports["G"]
        add(ports["G"], "gate", gate)
        for pin in ("A", "B"):
            side = c["bank_" + pin.lower()]
            add(ports[pin], "bank", side["point"], support=side["support"])
            if side["contact"]:
                u, v = side["contact"]
                idx = int(spots[int(v - y0), int(u - x0)])
                if idx:
                    contacts[idx].append(ports[pin])
    if not nodes:
        raise ValueError("No eligible transistors. Choose another scan or region.")
    # Four-connectivity avoids merging diagonal touches. Remove ALL Poly from
    # Active, including tracks that did not individually pass the MOS filters.
    for role, kind, mask in (
        ("bank", "diffusion", maps["active"] & ~maps["poly"]),
        ("gate", "poly", maps["poly"]),
    ):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=4
        )
        islands = defaultdict(list)
        for pin, node in nodes.items():
            if node["kind"] != role:
                continue
            u, v = node["xy"]
            idx = int(labels[int(v - y0), int(u - x0)])
            if idx:
                islands[idx].append(pin)
        for idx, pins in islands.items():
            if len(pins) < 2:
                continue
            # A spanning tree represents shared pixels without quadratic edge counts.
            # Do not directly suggest bridging a device's two diffusion banks.
            pins.sort(key=lambda t: tuple(nodes[t]["xy"]))
            for a, b in zip(pins, pins[1:]):
                if a.split(".")[0] == b.split(".")[0]:
                    continue
                p = island_point(labels, stats, idx, nodes[a]["xy"], nodes[b]["xy"], roi)
                question(
                    base,
                    kind,
                    [a, b],
                    p,
                    generated=True,
                    note=f"One four-connected {kind} region, {int(stats[idx, 4])} px²",
                )
    pitch = report["parameters"]["pitch"]
    banks = {k: n["xy"] for k, n in nodes.items() if n["kind"] == "bank"}
    for i, idx in enumerate(sorted(contacts), 1):
        point = (centers[idx] + [x0 + 0.5, y0 + 0.5]).tolist()
        cid = "C" + str(i)
        add(cid, "contact", point)
        direct = set(contacts[idx])
        # Alternatives are deliberately limited to nearby terminals. Proximity
        # only suggests choices and never changes the accepted project graph.
        options = sorted(
            (t for t, xy in banks.items() if t in direct or math.dist(xy, point) <= 2 * pitch),
            key=lambda t: (t not in direct, math.dist(banks[t], point), t),
        )[:4]
        question(
            base,
            "contact",
            [cid, *options],
            point,
            generated=True,
            note=report["contact_source"] + " · check assignment on the adjacent layer",
        )
    for key, pin in gate_refs.items():
        # Type is a property of the device, located at the gate.
        item = question(
            base,
            "type",
            [pin],
            nodes[pin]["xy"],
            generated=True,
            note="Inspect the well and substrate independently",
        )
        item["device"] = key
    if len(nodes) > MAX_NODES:
        raise ValueError("Too many terminals. Use a smaller crop.")
    return base


def summarize_answers(base):
    a = {}
    b = {}
    for q in base["questions"]:
        kind, options = q["kind"], q["choices"]
        if kind in LINKS:
            a[q["id"]] = "join" if q.get("join_initial", True) else "apart"
            b[q["id"]] = "apart"
        elif kind == "contact":
            a[q["id"]] = options[0]
            b[q["id"]] = "none"
    return a, b


def solve(base, answers):
    """Return a terminal netlist, unresolved assumptions and checkable inconsistencies."""
    nodes = base["nodes"]
    order = {
        pin: (nodes[pin].get("priority", 10**12), nodes[pin]["kind"] == "contact", pin)
        for pin in nodes
    }
    parent = {pin: pin for pin in nodes}

    def root(pin):
        while parent[pin] != pin:
            parent[pin] = parent[parent[pin]]
            pin = parent[pin]
        return pin

    def merge(a, b):
        x, y = sorted((root(a), root(b)), key=order.get)
        parent[y] = x

    for a, b in base.get("fixed_links", []):
        merge(a, b)
    qmap = {q["id"]: q for q in base["questions"]}
    for key, choice in answers.items():
        q = qmap.get(key)
        if q is None or choice not in q["choices"]:
            raise ValueError("Invalid answer for " + str(key))
        if q["kind"] in LINKS and choice == "join":
            merge(*q["ends"])
        if q["kind"] == "contact" and choice != "none":
            merge(q["ends"][0], choice)

    # Terminal-based anchors survive changes to the ordering of unrelated nets.
    def net(t):
        return nodes[t].get("anchor", t.replace(".", "_"))

    groups = defaultdict(list)
    pins = {}
    for pin in nodes:
        name = net(root(pin))
        groups[name].append(pin)
        pins[pin] = name
    predictions = {}
    types = {}
    polarity = {}
    conflicts = []
    warnings = []
    for q in base["questions"]:
        key = q["id"]
        choice = answers.get(key)
        if q["kind"] in LINKS:
            a, b = q["ends"]
            if pins[a] == pins[b]:
                if choice == "apart":
                    conflicts.append(
                        dict(question=key, reason="A second path still connects these terminals")
                    )
                choice = "join"
        elif q["kind"] == "contact" and choice == "none" and len(groups[pins[q["ends"][0]]]) > 1:
            conflicts.append(
                dict(question=key, reason="This contact is still linked by another assumption")
            )
        elif q["kind"] == "type":
            types[q["device"]] = choice or "unknown"
        elif q["kind"] == "polarity" and choice:
            name = pins[q["ends"][0]]
            if name in polarity and polarity[name] != choice:
                conflicts.append(dict(question=key, reason=f"Opposite output labels on {name}"))
            polarity[name] = choice
        predictions[key] = choice
    devices = []
    for key, dev in base["devices"].items():
        ports = {p: pins[t] for p, t in dev["ports"].items()}
        if ports["A"] == ports["B"]:
            warnings.append(key + " has both banks on one net")
        devices.append(dict(id=key, kind=types.get(key, "unknown"), pins=ports, **dev))
    checks = []
    for obs in observations(base).values():
        key = obs["question"]
        got = predictions[key]
        state = "open" if got is None else "match" if got == obs["answer"] else "conflict"
        check = dict(
            question=key, expected=obs["answer"], predicted=got, state=state, note=obs["note"]
        )
        checks.append(check)
        if state == "conflict":
            conflicts.append(dict(question=key, reason="Contradicts the recorded observation"))
    return dict(
        nets=[
            dict(id=k, terminals=v, aliases=[net(t) for t in v if net(t) != k])
            for k, v in groups.items()
        ],
        pins=pins,
        devices=devices,
        polarity=polarity,
        predictions=predictions,
        open_questions=[k for k, v in predictions.items() if v is None],
        checks=checks,
        conflicts=conflicts,
        warnings=warnings,
        electrically_verified=False,
    )


def observations(base):
    current = {}
    for o in base["observations"]:
        if o["answer"]:
            current[o["question"]] = o
        else:
            current.pop(o["question"], None)
    return current


def partition_delta(left, right):
    """Show real connectivity changes independent of net naming."""

    def splits(src, dst):
        out = []
        for net in src["nets"]:
            targets = sorted({dst["pins"][t] for t in net["terminals"]})
            if len(targets) > 1:
                out.append(dict(net=net["id"], parts=targets))
        return out

    return dict(splits=splits(left, right), merges=splits(right, left))


def compare(base, models):
    if not 2 <= len(models) <= 32:
        raise ValueError("Compare 2..32 variants")
    solved = [solve(base, m["answers"]) for m in models]
    rows = []
    for m, s in zip(models, solved):
        rows.append(
            dict(
                id=m["id"],
                name=m["name"],
                revision=m["revision"],
                nets=len(s["nets"]),
                open=len(s["open_questions"]),
                matches=sum(c["state"] == "match" for c in s["checks"]),
                conflicts=s["conflicts"],
                warnings=s["warnings"],
                **partition_delta(solved[0], s),
            )
        )
    eligible = [i for i, s in enumerate(solved) if not s["conflicts"]]
    known = observations(base)
    changes = []
    for q in base["questions"]:
        key = q["id"]
        outcomes = [s["predictions"][key] for s in solved]
        choices = [m["answers"].get(key) for m in models]
        if len(set(outcomes)) == 1 and len(set(choices)) == 1:
            continue
        votes = Counter(outcomes[i] for i in eligible if outcomes[i] is not None)
        n = sum(votes.values())
        # Equal model weights. An unknown prediction supplies no information.
        gain = 0.0
        if key not in known and len(votes) > 1:
            gain = (
                sum(-count / n * math.log2(count / n) for count in votes.values())
                * n
                / len(eligible)
            )
        changes.append(
            dict(
                **q,
                answers=choices,
                predictions=outcomes,
                score=round(gain, 6),
                observed=known.get(key),
                votes=dict(votes),
            )
        )
    changes.sort(key=lambda q: (-q["score"], q["kind"] not in LINKS, int(q["id"][1:])))
    next_site = changes[0] if changes and changes[0]["score"] > 0 else None
    return dict(
        variants=rows,
        eligible=len(eligible),
        differences=changes,
        next_site=next_site,
        score_method="Equal-weight entropy of explicit predictions times coverage among non-conflicting models. No simulation.",
    )
